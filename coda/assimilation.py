"""ONNX export and post-training inference for data assimilation networks."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from adda.dataset import collate_series, FixedStepWindowDataset, inference_window, Series
from adda.observation.data import MaskedStateObservationSet
from adda.system.state import State
from adda.util.batch import slice_time
from adda.util.state_space import rollout as adda_rollout
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch import nn
from torch.utils.data import DataLoader

from coda.data.feature_builder import FeatureBuilder, GOTMNPZDFeatureBuilder
from coda.forward_operator.base import ForwardOperator
from coda.hydra_configs.config import register_configs


class _OnnxNetwork:
    """Thin callable wrapper around an ONNX Runtime inference session."""

    def __init__(self, path: str | Path, providers: Sequence[str] | None = None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(path), providers=list(providers) if providers else ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        meta = self.session.get_modelmeta().custom_metadata_map.get("coda")
        self.metadata: dict[str, Any] = json.loads(meta) if meta else {}

    def __call__(self, features: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        array = features.detach().cpu().numpy().astype(np.float32, copy=False)
        outputs = [torch.from_numpy(out) for out in self.session.run(None, {self.input_name: array})]
        return outputs[0] if len(outputs) == 1 else (outputs[0], outputs[1])


def export_onnx(
    network: nn.Module,
    feature_builder: FeatureBuilder,
    path: str | Path,
    *,
    sample_input: torch.Tensor | Series | None = None,
    spatial_size: int = 32,
    opset_version: int = 17,
    dtype: torch.dtype = torch.float32,
) -> Path:
    """Export a data assimilation network and its feature-builder metadata to ONNX."""
    import onnx

    export_net = copy.deepcopy(network).to(device="cpu", dtype=dtype).eval()
    if sample_input is None:
        in_channels = next((int(m.in_channels) for m in export_net.modules() if hasattr(m, "in_channels")), None)
        if in_channels is None:
            raise ValueError("Cannot infer input channels from network; pass sample_input.")
        past, future = feature_builder.extents("ic")
        dummy = torch.zeros(1, in_channels, past + future + 1, spatial_size, dtype=dtype)
    elif isinstance(sample_input, Series):
        dummy = feature_builder.build(sample_input)[0].detach().to(device="cpu", dtype=dtype)
    else:
        dummy = sample_input.detach().to(device="cpu", dtype=dtype)

    with torch.no_grad():
        out = export_net(dummy)
    if isinstance(out, torch.Tensor):
        stochastic, output_names = False, ["state"]
    elif isinstance(out, tuple) and len(out) == 2:
        stochastic, output_names = True, ["mean", "log_std"]
    else:
        raise TypeError("Assimilation network must return a tensor or (mean, log_std).")

    dynamic_axes = {
        "features": {0: "batch", 2: "time", 3: "space"},
        **{name: {0: "batch", 2: "space"} for name in output_names},
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_net,
        (dummy,),
        str(target),
        input_names=["features"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    model = onnx.load(str(target))
    entry = model.metadata_props.add()
    entry.key = "coda"
    entry.value = json.dumps(
        {
            "version": 1,
            "stochastic": stochastic,
            "dtype": str(dtype).removeprefix("torch."),
            "feature_builder": feature_builder.to_config(),
        }
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(target))
    return target


def _resolve_checkpoint_and_config(
    path: str | Path, config_path: str | Path | None
) -> tuple[Path, Any, dict[str, Any]]:
    target = Path(path)
    if target.is_dir():
        target = target / "checkpoints" / "last.ckpt"
    if not target.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {target}")

    cfg_path = Path(config_path) if config_path is not None else target.parent.parent / ".hydra" / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Hydra config not found: {cfg_path}. Pass config_path=...")

    register_configs()
    cfg = OmegaConf.load(cfg_path)
    OmegaConf.resolve(cfg)
    ckpt = torch.load(target, map_location="cpu", weights_only=False)
    return target, cfg, ckpt


def _operator_dtype(forward_operator: Any) -> torch.dtype | None:
    for attr in ("parametrization_network", "free_parameters"):
        module = getattr(forward_operator, attr, None)
        if isinstance(module, nn.Module):
            param = next((p for p in module.parameters() if p.is_floating_point()), None)
            if param is not None:
                return param.dtype
    return None


def _cast_state(state: State, dtype: torch.dtype) -> State:
    fields = TensorDict(
        {name: value.to(dtype=dtype) for name, value in state.fields.items()},
        batch_size=state.fields.batch_size,
    )
    return State(fields, time_axis=state.time_axis)


def _rollout_tail(
    forward_operator: Any,
    mean_state: State,
    series: Series,
    last_anchor_idx: int,
    shift: int,
) -> State:
    total_steps = int(series.observation.state.time_axis.numel())
    tail_times = series.observation.state.time_axis[last_anchor_idx::shift]
    if tail_times.numel() <= 1:
        return mean_state

    x0 = mean_state[:, -1:]
    if series.dynamic_input is None:
        tail_dyn = None
    elif shift == 1:
        tail_dyn = slice_time(series.dynamic_input, last_anchor_idx, total_steps)
    else:
        tail_dyn = series.dynamic_input[:, last_anchor_idx::shift]

    op_dtype = _operator_dtype(forward_operator)
    if op_dtype is not None:
        x0 = _cast_state(x0, op_dtype)
        if tail_dyn is not None:
            tail_dyn = _cast_state(tail_dyn, op_dtype)

    with torch.no_grad():
        if hasattr(forward_operator, "rollout"):
            rolled = forward_operator.rollout(
                output_times=tail_times,
                x0=x0,
                dynamic_inputs=tail_dyn,
                static_inputs=series.static_input,
            )
        elif callable(forward_operator):
            rolled = adda_rollout(
                forward_operator,
                output_times=tail_times,
                x0=x0,
                dynamic_inputs=tail_dyn,
                static_inputs=series.static_input,
            )
        else:
            raise TypeError("forward_operator must provide a .rollout(...) method or be a callable step function.")

    extended_times = torch.cat(
        [
            mean_state.time_axis,
            tail_times[1:].to(device=mean_state.time_axis.device, dtype=mean_state.time_axis.dtype),
        ]
    )
    merged_fields = {
        name: torch.cat(
            [mean_state.fields[name], rolled.fields[name][:, 1:].to(device="cpu", dtype=mean_state.fields[name].dtype)],
            dim=1,
        )
        for name in mean_state.fields.keys()
    }
    return State(
        TensorDict(merged_fields, batch_size=(mean_state.fields.batch_size[0], int(extended_times.numel()))),
        time_axis=extended_times,
    )


def load_forward_operator(
    path: str | Path,
    *,
    config_path: str | Path | None = None,
    field_scale: Mapping[str, float] | None = None,
    device: str | torch.device = "cpu",
    **operator_overrides: Any,
) -> ForwardOperator:
    """Instantiate a checkpoint's forward operator and load trained parametrization/free parameters."""
    _target, cfg, ckpt = _resolve_checkpoint_and_config(path, config_path)

    resolved_scale = field_scale
    if resolved_scale is None:
        resolved_scale = (ckpt.get("coda") or {}).get("feature_builder", {}).get("field_scale")
    if resolved_scale is None:
        resolved_scale = cfg.feature_builder.get("field_scale")

    operator_kwargs = dict(operator_overrides)
    if "device" in cfg.forward_operator:
        operator_kwargs.setdefault("device", str(device))

    if cfg.get("parametrization_network") is not None:
        preset = cfg.parametrization_network
        operator_kwargs["parametrization_network"] = hydra.utils.instantiate(preset.network)
        if preset.get("tracer_keys") is not None:
            if resolved_scale is None:
                raise ValueError("Loading a GOTM NPZD parametrization forward operator requires field_scale.")
            operator_kwargs["tracer_keys"] = list(preset.tracer_keys)
            operator_kwargs["inputs"] = preset.inputs
            operator_kwargs["field_scale"] = resolved_scale

    op = hydra.utils.instantiate(cfg.forward_operator, **operator_kwargs)
    state_dict = ckpt["state_dict"]
    for attr in ("parametrization_network", "free_parameters"):
        sub = getattr(op, attr, None)
        prefix = f"{attr}."
        sub_sd = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if sub is not None and sub_sd:
            sub_dtype = next((v.dtype for v in sub_sd.values() if v.is_floating_point()), torch.float32)
            sub.to(dtype=sub_dtype)
            sub.load_state_dict(sub_sd, strict=True)
            sub.to(device=device).eval()
        if attr == "free_parameters" and sub is not None:
            sub.apply()
    return op


class Assimilator:
    """Unified post-training inference wrapper for PyTorch and ONNX DA networks."""

    def __init__(self, network: nn.Module | _OnnxNetwork, feature_builder: FeatureBuilder):
        self.network = network
        self.feature_builder = feature_builder

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config_path: str | Path | None = None,
        field_scale: Mapping[str, float] | None = None,
        forcing_scale: Mapping[str, float] | None = None,
        field_order: Sequence[str] | None = None,
        feature_builder: FeatureBuilder | None = None,
        device: str | torch.device = "cpu",
        providers: Sequence[str] | None = None,
    ) -> Assimilator:
        """Load an Assimilator from an ``.onnx`` file, a Lightning ``.ckpt``, or a Hydra run directory."""
        target = Path(path)
        if target.suffix == ".onnx":
            if not target.is_file():
                raise FileNotFoundError(f"ONNX model not found: {target}")
            net = _OnnxNetwork(target, providers=providers)
            if feature_builder is None:
                fb_cfg = net.metadata.get("feature_builder")
                if fb_cfg is None:
                    raise ValueError(
                        f"ONNX model {target} has no embedded 'coda' feature_builder metadata; pass feature_builder."
                    )
                feature_builder = FeatureBuilder.from_config(fb_cfg)
            return cls(net, feature_builder)

        target, cfg, ckpt = _resolve_checkpoint_and_config(path, config_path)

        if feature_builder is None:
            feature_builder = cls._build_feature_builder(cfg, ckpt, field_scale, forcing_scale, field_order)

        net = hydra.utils.instantiate(cfg.assimilation_network)
        state_dict = {k[len("network.") :]: v for k, v in ckpt["state_dict"].items() if k.startswith("network.")}
        if not state_dict:
            raise ValueError(f"Checkpoint {target} contains no 'network.*' weights.")
        ckpt_dtype = next((v.dtype for v in state_dict.values() if v.is_floating_point()), torch.float32)
        net = net.to(dtype=ckpt_dtype)
        net.load_state_dict(state_dict, strict=True)
        net = net.to(device=device).eval()
        return cls(net, feature_builder)

    @staticmethod
    def _build_feature_builder(
        cfg: Any,
        ckpt: Mapping[str, Any],
        field_scale: Mapping[str, float] | None,
        forcing_scale: Mapping[str, float] | None,
        field_order: Sequence[str] | None,
    ) -> FeatureBuilder:
        fb_cfg = (ckpt.get("coda") or {}).get("feature_builder")
        if fb_cfg is not None:
            merged = dict(fb_cfg)
            if field_scale is not None:
                merged["field_scale"] = {str(k): float(v) for k, v in field_scale.items()}
            if forcing_scale is not None:
                merged["forcing_scale"] = {str(k): float(v) for k, v in forcing_scale.items()}
            if field_order is not None:
                merged["field_order"] = list(field_order)
            return FeatureBuilder.from_config(merged)

        builder_kwargs: dict[str, Any] = {}
        if field_scale is not None:
            builder_kwargs["field_scale"] = field_scale
        if forcing_scale is not None and "forcing_scale" in cfg.feature_builder:
            builder_kwargs["forcing_scale"] = forcing_scale
        if field_order is not None:
            builder_kwargs["field_order"] = tuple(field_order)
        feature_builder = hydra.utils.instantiate(cfg.feature_builder, **builder_kwargs)
        if isinstance(feature_builder, GOTMNPZDFeatureBuilder) and (
            feature_builder.field_scale is None or feature_builder.forcing_scale is None
        ):
            raise ValueError("Legacy GOTM NPZD checkpoint requires explicit field_scale and forcing_scale.")
        return feature_builder

    def _run_network(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(self.network, nn.Module):
            was_training = self.network.training
            self.network.eval()
            try:
                param = next(self.network.parameters(), None)
                inp = features if param is None else features.to(device=param.device, dtype=param.dtype)
                with torch.no_grad():
                    raw = self.network(inp)
            finally:
                self.network.train(was_training)
            raw = raw.detach().cpu() if isinstance(raw, torch.Tensor) else tuple(item.detach().cpu() for item in raw)
        else:
            raw = self.network(features)

        if isinstance(raw, torch.Tensor):
            return raw, None
        if isinstance(raw, tuple) and len(raw) == 2:
            return raw[0], raw[1].exp()
        raise TypeError("Assimilation network must return a tensor or (mean, log_std).")

    def _to_dataset(
        self,
        observations: Series | MaskedStateObservationSet | FixedStepWindowDataset,
        dynamic_input: State | None,
        shift: int,
    ) -> FixedStepWindowDataset:
        if isinstance(observations, FixedStepWindowDataset):
            return observations
        if isinstance(observations, MaskedStateObservationSet):
            series = Series(observation=observations, operator=None, dynamic_input=dynamic_input)
        elif isinstance(observations, Series):
            series = observations
            if dynamic_input is not None and series.dynamic_input is None:
                series = Series(
                    observation=series.observation,
                    operator=series.operator,
                    ground_truth=series.ground_truth,
                    dynamic_input=dynamic_input,
                    static_input=series.static_input,
                )
        else:
            raise TypeError(f"Unsupported observations type: {type(observations).__name__}")
        past, future = self.feature_builder.extents("ic")
        if series.observation.state.time_axis.numel() < past + future + 1:
            raise ValueError("Observation series is shorter than the inference window.")
        return FixedStepWindowDataset(inference_window(past, future, shift), series)

    def assimilate(
        self,
        observations: Series | MaskedStateObservationSet | FixedStepWindowDataset,
        *,
        dynamic_input: State | None = None,
        forward_operator: Any | None = None,
        batch_size: int = 64,
        shift: int = 1,
        return_std: bool = False,
    ) -> State | tuple[State, State | None]:
        """Run sliding-window (or single-window) data assimilation on ``observations``."""
        if isinstance(observations, Series) and observations.spec is not None:
            features = self.feature_builder.build(observations)
            if len(features) != 1:
                raise ValueError("Assimilator expects an inference window with a single initial condition.")
            mean_raw, std_raw = self._run_network(features[0])
            slice_name = self.feature_builder.condition_names(observations.spec)[0]
            start, _ = observations.spec.slices[slice_name]
            past, _ = self.feature_builder.extents(slice_name)
            time_axis = slice_time(observations, start + past, start + past + 1).observation.state.time_axis
            mean_state = self.feature_builder.pack_predictions_into_state(mean_raw, time_axis)
            std_state = (
                None if std_raw is None else self.feature_builder.pack_predictions_into_state(std_raw, time_axis)
            )
            return (mean_state, std_state) if return_std else mean_state

        dataset = self._to_dataset(observations, dynamic_input, shift)
        if len(dataset.series) != 1:
            raise ValueError("Assimilator supports FixedStepWindowDataset with a single Series.")
        if len(dataset) == 0:
            raise ValueError("Observation series is shorter than the inference window.")

        orig_batch = int(dataset.series[0].observation.state.fields.batch_size[0])
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_series)
        mean_chunks: dict[str, list[torch.Tensor]] = {}
        std_chunks: dict[str, list[torch.Tensor]] = {}
        dummy_time = torch.empty(1)

        for batch in loader:
            features = self.feature_builder.build(batch)
            if len(features) != 1:
                raise ValueError("Assimilator expects an inference window with a single initial condition.")
            mean_raw, std_raw = self._run_network(features[0])
            steps = mean_raw.shape[0] // orig_batch
            mean_step = self.feature_builder.pack_predictions_into_state(mean_raw, dummy_time)
            for name, val in mean_step.fields.items():
                mean_chunks.setdefault(name, []).append(val.reshape(steps, orig_batch, *val.shape[2:]).transpose(0, 1))
            if std_raw is not None:
                std_step = self.feature_builder.pack_predictions_into_state(std_raw, dummy_time)
                for name, val in std_step.fields.items():
                    std_chunks.setdefault(name, []).append(
                        val.reshape(steps, orig_batch, *val.shape[2:]).transpose(0, 1)
                    )

        anchor_index = dataset.index[1] + dataset.spec.left
        anchor_times = dataset.series[0].observation.state.time_axis[anchor_index]
        batch_shape = (orig_batch, int(anchor_times.numel()))
        mean_state = State(
            TensorDict({name: torch.cat(parts, dim=1) for name, parts in mean_chunks.items()}, batch_size=batch_shape),
            time_axis=anchor_times,
        )
        if forward_operator is not None:
            mean_state = _rollout_tail(
                forward_operator,
                mean_state,
                dataset.series[0],
                int(anchor_index[-1]),
                dataset.spec.shift,
            )
        if not return_std:
            return mean_state
        std_state = (
            State(
                TensorDict(
                    {name: torch.cat(parts, dim=1) for name, parts in std_chunks.items()},
                    batch_size=batch_shape,
                ),
                time_axis=anchor_times,
            )
            if std_chunks
            else None
        )
        return mean_state, std_state

    def __call__(
        self,
        observations: Series | MaskedStateObservationSet | FixedStepWindowDataset,
        *,
        dynamic_input: State | None = None,
        forward_operator: Any | None = None,
        batch_size: int = 64,
        shift: int = 1,
        return_std: bool = False,
    ) -> State | tuple[State, State | None]:
        """Alias for :meth:`assimilate`."""
        return self.assimilate(
            observations,
            dynamic_input=dynamic_input,
            forward_operator=forward_operator,
            batch_size=batch_size,
            shift=shift,
            return_std=return_std,
        )

    def export_onnx(
        self,
        path: str | Path,
        *,
        sample_input: torch.Tensor | Series | None = None,
        spatial_size: int = 32,
        opset_version: int = 17,
        dtype: torch.dtype = torch.float32,
    ) -> Path:
        """Export the underlying PyTorch network and feature-builder config to ONNX."""
        if not isinstance(self.network, nn.Module):
            raise TypeError("Cannot export an Assimilator that is already backed by ONNX.")
        return export_onnx(
            self.network,
            self.feature_builder,
            path,
            sample_input=sample_input,
            spatial_size=spatial_size,
            opset_version=opset_version,
            dtype=dtype,
        )
