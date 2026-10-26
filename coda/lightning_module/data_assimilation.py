from collections.abc import Mapping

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
        self.parametrization_network = getattr(forward_operator, "parametrization_network", None)
        self.free_parameters = getattr(forward_operator, "free_parameters", None)

    def configure_optimizers(self):
        params = list(self.network.parameters())
        if self.parametrization_network is not None:
            params += list(self.parametrization_network.parameters())
        if self.free_parameters is not None:
            params += list(self.free_parameters.parameters())
        return hydra.utils.instantiate(self.opt_cfg, params=params)

    def _anchor(self, series: Series, name: str) -> Series:
        start, _ = series.spec.slices[name]
        past, _ = self.feature_builder.extents(name)
        return slice_time(series, start + past, start + past + 1)

    def predict_initial_conditions(self, series: Series) -> tuple[State, ...]:
        names = self.feature_builder.condition_names(series.spec)
        features = self.feature_builder.build(series)
        predicted = self.network(torch.cat(features, dim=0))
        counts = [f.shape[0] for f in features]
        states = []
        for name, piece in zip(names, predicted.split(counts, dim=0)):
            anchor = self._anchor(series, name)
            states.append(self.feature_builder.pack_predictions_into_state(piece, anchor.observation.state.time_axis))
        return tuple(states)

    def forward(self, series: Series) -> State:
        states = self.predict_initial_conditions(series)
        if len(states) != 1:
            raise ValueError("Inference expects a window with a single initial condition.")
        return states[0]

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
        states: tuple[State, ...],
        rollout: State,
        data: torch.Tensor,
        stage: str,
    ) -> None:
        batch_size = batch.observation.state.fields.batch_size[0]
        self._log_parameter_error(stage, batch_size)
        n_obs = torch.stack([mask.sum() for mask in window.operator.mask.fields.values()]).sum().clamp(min=1)
        self.log(f"{stage}/data_misfit_per_obs", data.detach() / n_obs, batch_size=batch_size)
        if batch.ground_truth is None:
            return
        names = self.feature_builder.condition_names(batch.spec)
        for name, state in zip(names, states):
            truth = self._anchor(batch, name).ground_truth
            self.log(f"{stage}/rmse_{name}", self._rmse(state, truth), batch_size=batch_size)
            self._log_by_field(
                stage,
                f"rmse_{name}_by_field",
                {
                    field: (state.fields[field] - truth.fields[field]).detach().square().mean().sqrt()
                    for field in state.fields.keys()
                },
                batch_size,
            )
        self.log(f"{stage}/rmse_rollout", self._rmse(rollout, window.ground_truth), batch_size=batch_size)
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

    def _model_error(self, batch: Series, rollout_state: State, second: State, stage) -> torch.Tensor:
        anchor_time = self._anchor(batch, "ic2").observation.state.time_axis
        index = int((rollout_state.time_axis == anchor_time).nonzero()[0])
        predicted = rollout_state.fields[:, index : index + 1]
        difference = predicted - second.fields
        scale = self.field_scale
        sigma = torch.zeros_like(difference)
        for name in difference.keys():
            width = self.model_error_std if scale is None else self.model_error_std * scale[name]
            sigma[name] = torch.full_like(difference[name], width)
        distribution = DiagonalGaussian(torch.zeros_like(difference), sigma)
        logp = distribution.log_prob(difference, reduce_fields=False)
        per_field = {name: (-value).sum() for name, value in logp.items()}
        batch_size = batch.observation.state.fields.batch_size[0]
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
        states = self.predict_initial_conditions(batch)
        window = slice_time(batch, *batch.spec.slices["rollout"])
        rollout = self._rollout(batch, window, states[0])
        batch_size = batch.observation.state.fields.batch_size[0]
        data = self._data_misfit(window, rollout, stage)
        self.log(f"{stage}/data_misfit", data, batch_size=batch_size)
        self._log_metrics(batch, window, states, rollout, data, stage)
        if len(states) == 1:
            loss = data
        else:
            model = self._model_error(batch, rollout, states[1], stage)
            self.log(f"{stage}/model_error", model, batch_size=batch_size)
            loss = data + self.alpha * model
        self.log(f"{stage}/loss", loss, batch_size=batch_size)
        return loss
