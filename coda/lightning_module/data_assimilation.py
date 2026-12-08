from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import hydra
import pytorch_lightning as pl
import torch
from adda.dataset import Series
from adda.probability.distributions import DiagonalGaussian
from adda.system.state import State
from adda.util.batch import slice_time
from omegaconf import DictConfig

from coda.data.feature_builder import FeatureBuilder
from coda.forward_operator.base import ForwardOperator


class PredictedIC(NamedTuple):
    """Initial condition passed to the rollout, plus the Gaussian it was drawn from."""

    state: State
    mean: State
    std: State | None


def gaussian_nll(endpoint, mean, std) -> dict[str, torch.Tensor]:
    """Negative log likelihood of ``endpoint`` under a diagonal Gaussian.

    ``DiagonalGaussian.log_prob`` is the weighted sum of squares and has no ``log(std)`` term. The added term is what
    keeps a learned width from drifting to zero or to infinity. The ``2π`` constant does not change the gradient.
    """
    logp = DiagonalGaussian(mean, std).log_prob(endpoint, reduce_fields=False)
    return {name: 0.5 * (-logp[name]).sum() + std[name].log().sum() for name in mean.keys()}


STOCHASTIC_LOSSES: dict[str, Callable] = {"gaussian_nll": gaussian_nll}


def _trainable(module: torch.nn.Module | None) -> list[torch.nn.Parameter]:
    if module is None:
        return []
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


class DataAssimilationModel(pl.LightningModule):
    def __init__(
        self,
        optimizer: DictConfig,
        feature_builder: FeatureBuilder,
        network: torch.nn.Module,
        forward_operator: ForwardOperator,
        alpha: float = 1.0,
        model_error_std: float = 0.1,
        field_scale: Mapping[str, float] | None = None,
        log_parameter_error: bool = False,
        sample_initial_conditions: bool = True,
        stochastic_loss: str | None = None,
    ):
        super().__init__()
        self.feature_builder = feature_builder
        self.network = network
        self.opt_cfg = optimizer
        self.forward_operator = forward_operator
        self.alpha = alpha
        self.model_error_std = model_error_std
        self.field_scale = field_scale
        self.log_parameter_error = log_parameter_error
        self.sample_initial_conditions = sample_initial_conditions
        if stochastic_loss is not None and stochastic_loss not in STOCHASTIC_LOSSES:
            known = ", ".join(STOCHASTIC_LOSSES)
            raise ValueError(f"Unknown stochastic loss {stochastic_loss!r}. Known losses: {known}.")
        self.stochastic_loss = None if stochastic_loss is None else STOCHASTIC_LOSSES[stochastic_loss]
        self.parametrization_network = getattr(forward_operator, "parametrization_network", None)
        self.free_parameters = getattr(forward_operator, "free_parameters", None)

    def configure_optimizers(self):
        params = _trainable(self.network)
        params += _trainable(self.parametrization_network)
        params += _trainable(self.free_parameters)
        return hydra.utils.instantiate(self.opt_cfg, params=params)

    def _anchor(self, series: Series, name: str) -> Series:
        start, _ = series.spec.slices[name]
        past, _ = self.feature_builder.extents(name)
        return slice_time(series, start + past, start + past + 1)

    def _distribution(self, raw, counts):
        if isinstance(raw, torch.Tensor):
            return raw.split(counts, dim=0), [None] * len(counts)
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise TypeError("Assimilation network must return a state tensor or (mean, log_std).")
        mean, log_std = raw
        return mean.split(counts, dim=0), log_std.exp().split(counts, dim=0)

    def _realize(self, mean: State, std: State | None) -> State:
        if std is None or not self.training or not self.sample_initial_conditions:
            return mean
        return State(DiagonalGaussian(mean.fields, std.fields).sample(), mean.time_axis)

    def predict_initial_conditions(self, series: Series) -> tuple[PredictedIC, ...]:
        names = self.feature_builder.condition_names(series.spec)
        features = self.feature_builder.build(series)
        raw = self.network(torch.cat(features, dim=0))
        counts = [feature.shape[0] for feature in features]
        means, stds = self._distribution(raw, counts)
        predicted = []
        for index, (name, mean, std) in enumerate(zip(names, means, stds)):
            anchor = self._anchor(series, name)
            time_axis = anchor.observation.state.time_axis
            mean_state = self.feature_builder.pack_predictions_into_state(mean, time_axis)
            std_state = None if std is None else self.feature_builder.pack_predictions_into_state(std, time_axis)
            state = self._realize(mean_state, std_state) if index == 0 else mean_state
            predicted.append(PredictedIC(state, mean_state, std_state))
        return tuple(predicted)

    def forward(self, series: Series) -> State:
        predicted = self.predict_initial_conditions(series)
        if len(predicted) != 1:
            raise ValueError("Inference expects a window with a single initial condition.")
        return predicted[0].mean

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Persist feature-builder settings so checkpoints reload without a data loader."""
        try:
            checkpoint["coda"] = {"feature_builder": self.feature_builder.to_config()}
        except NotImplementedError:
            pass

    def export_onnx(
        self,
        path: str | Path,
        *,
        sample_input: torch.Tensor | Series | None = None,
        spatial_size: int = 32,
        opset_version: int = 17,
        dtype: torch.dtype = torch.float32,
    ) -> Path:
        """Export the assimilation network and feature-builder metadata to ONNX."""
        from coda.assimilation import export_onnx

        return export_onnx(
            self.network,
            self.feature_builder,
            path,
            sample_input=sample_input,
            spatial_size=spatial_size,
            opset_version=opset_version,
            dtype=dtype,
        )

    def training_step(self, batch: Series, _batch_idx: int = 0) -> torch.Tensor:
        return self.assimilation_loss(batch, "training")

    def validation_step(self, batch: Series, _batch_idx: int = 0) -> torch.Tensor:
        return self.assimilation_loss(batch, "validation")

    def _rmse(self, reconstruction: State, truth: State) -> torch.Tensor:
        errors = [
            (reconstruction.fields[name] - truth.fields[name]).detach().square()
            for name in reconstruction.fields.keys()
        ]
        return torch.cat([error.flatten() for error in errors]).mean().sqrt()

    def _log_parameter_error(self, stage: str, batch_size: int) -> None:
        if not self.log_parameter_error or self.free_parameters is None:
            return
        for name, error in self.free_parameters.reference_error().items():
            self.log(f"{stage}/parameter_error/{name}", error.detach(), batch_size=batch_size)

    def _log_by_field(self, stage: str, label: str, values: dict[str, torch.Tensor], batch_size: int) -> None:
        for name, value in values.items():
            self.log(f"{stage}/{label}/{name}", value.detach(), batch_size=batch_size)

    def _log_metrics(
        self,
        batch: Series,
        window: Series,
        predicted: tuple[PredictedIC, ...],
        rollout: State,
        data: torch.Tensor,
        stage: str,
    ) -> None:
        with torch.no_grad():
            batch_size = batch.observation.state.fields.batch_size[0]
            self._log_parameter_error(stage, batch_size)
            n_obs = torch.stack([mask.sum() for mask in window.operator.mask.fields.values()]).sum().clamp(min=1)
            self.log(
                f"{stage}/data_misfit_per_obs",
                data.detach() / n_obs,
                batch_size=batch_size,
            )
            names = self.feature_builder.condition_names(batch.spec)
            for name, item in zip(names, predicted):
                if item.std is None:
                    continue
                self._log_by_field(
                    stage,
                    f"std_{name}",
                    {field: item.std.fields[field].mean() for field in item.std.fields.keys()},
                    batch_size,
                )
            if batch.ground_truth is None:
                return
            for name, item in zip(names, predicted):
                truth = self._anchor(batch, name).ground_truth
                self.log(
                    f"{stage}/rmse_{name}",
                    self._rmse(item.mean, truth),
                    batch_size=batch_size,
                )
                self._log_by_field(
                    stage,
                    f"rmse_{name}_by_field",
                    {
                        field: (item.mean.fields[field] - truth.fields[field]).detach().square().mean().sqrt()
                        for field in item.mean.fields.keys()
                    },
                    batch_size,
                )
            self.log(
                f"{stage}/rmse_rollout",
                self._rmse(rollout, window.ground_truth),
                batch_size=batch_size,
            )
            self._log_by_field(
                stage,
                "rmse_rollout_by_field",
                {
                    field: (rollout.fields[field] - window.ground_truth.fields[field]).detach().square().mean().sqrt()
                    for field in rollout.fields.keys()
                },
                batch_size,
            )

    def _data_misfit(self, window: Series, rollout_state: State, stage: str) -> torch.Tensor:
        logp = window.operator.log_prob(rollout_state, window.observation, reduce_fields=False)
        per_field = {name: (-value).sum() for name, value in logp.items()}
        per_obs = {
            name: value.detach() / window.operator.mask.fields[name].sum().clamp(min=1)
            for name, value in per_field.items()
        }
        batch_size = window.observation.state.fields.batch_size[0]
        self._log_by_field(stage, "data_misfit_by_field", per_field, batch_size)
        self._log_by_field(stage, "data_misfit_per_obs_by_field", per_obs, batch_size)
        return sum(per_field.values())

    def _model_error(self, batch: Series, rollout_state: State, second: PredictedIC, stage: str) -> torch.Tensor:
        anchor_time = self._anchor(batch, "ic2").observation.state.time_axis
        index = int((rollout_state.time_axis == anchor_time).nonzero()[0])
        endpoint = rollout_state.fields[:, index : index + 1]
        batch_size = batch.observation.state.fields.batch_size[0]
        if second.std is None:
            difference = endpoint - second.mean.fields
            scale = self.field_scale
            sigma = torch.zeros_like(difference)
            for name in difference.keys():
                width = self.model_error_std if scale is None else self.model_error_std * scale[name]
                sigma[name] = torch.full_like(difference[name], width)
            logp = DiagonalGaussian(torch.zeros_like(difference), sigma).log_prob(difference, reduce_fields=False)
            per_field = {name: (-value).sum() for name, value in logp.items()}
        else:
            if self.stochastic_loss is None:
                raise ValueError("A stochastic head requires lightning_module.stochastic_loss.")
            per_field = self.stochastic_loss(endpoint, second.mean.fields, second.std.fields)
        self._log_by_field(stage, "model_error_by_field", per_field, batch_size)
        return sum(per_field.values())

    def _rollout(self, batch: Series, window: Series, initial: State) -> State:
        return self.forward_operator.rollout(
            output_times=window.observation.state.time_axis,
            x0=initial,
            dynamic_inputs=window.dynamic_input,
            static_inputs=batch.static_input,
        )

    def assimilation_loss(self, batch: Series, stage: str) -> torch.Tensor:
        predicted = self.predict_initial_conditions(batch)
        window = slice_time(batch, *batch.spec.slices["rollout"])
        rollout = self._rollout(batch, window, predicted[0].state)
        batch_size = batch.observation.state.fields.batch_size[0]
        data = self._data_misfit(window, rollout, stage)
        self.log(f"{stage}/data_misfit", data, batch_size=batch_size)
        self._log_metrics(batch, window, predicted, rollout, data, stage)
        if len(predicted) == 1:
            loss = data
        else:
            model = self._model_error(batch, rollout, predicted[1], stage)
            self.log(f"{stage}/model_error", model, batch_size=batch_size)
            loss = data + self.alpha * model
        self.log(f"{stage}/loss", loss, batch_size=batch_size)
        return loss
