"""Module contains abstract class for feature builders and implementaions for some common cases."""

import importlib
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from adda.dataset import Series
from adda.dataset.fixed_step import WindowSpec
from adda.observation.data import MaskedStateObservationSet
from adda.system.state import State
from adda.util.batch import slice_time
from tensordict import TensorDict  # type: ignore[import-untyped]


class FeatureBuilder(ABC):
    """Abstract class for feature builders.

    Inherit from this class to implement a new feature builder. Feature builder is responsible for building input
    features from sample object.
    """

    @abstractmethod
    def build(self, series: Series) -> tuple[torch.Tensor, ...]:
        """Build one feature tensor per initial condition, in anchor order.

        Args:
            series (Series): windowed series containing observation, operator, dynamic input, static input
                and ground truth.

        Returns:
            tuple[torch.Tensor, ...]: one feature tensor per initial condition
        """

    @abstractmethod
    def pack_predictions_into_state(self, predictions: torch.Tensor) -> State:
        """Pack prediction of neural network into state object.

        Implement this method in the child class. You can use fields order to parse tensor with predictions.

        Args:
            predictions (torch.Tensor): predictions of neural network

        Returns:
            State: state object containing predictions
        """

    def to_config(self) -> dict[str, Any]:
        """Return a JSON-serializable config dictionary for this feature builder."""
        raise NotImplementedError(f"{type(self).__name__} does not implement to_config().")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FeatureBuilder":
        """Reconstruct a feature builder from a serialized config dictionary."""
        target_path = config.get("class")
        if target_path and cls is FeatureBuilder:
            module_name, _, attr_name = str(target_path).rpartition(".")
            target_cls = getattr(importlib.import_module(module_name), attr_name)
            return target_cls.from_config(config)
        raise NotImplementedError(f"{cls.__name__} does not implement from_config().")


class MaskedObservationsFeatureBuilder(FeatureBuilder):
    """Feature builder for masked observation sets.

    Args:
        window: window config with the past and future extents of each initial condition.
        field_order (Sequence[str] | None): order of fields in the feature tensor. If None, use sorted order of
            fields in the observation.
        add_relative_time (bool): if True, add relative time to the feature tensor
        add_time_x_values (bool): if True, add time relative time multiplied by values to the feature tensor
        fill_nan (float): value to fill nan in the feature tensor
        flatten_spatial (bool): if True, flatten spatial dimensions in the feature tensor
        field_scale (Mapping[str, float] | None): scale factor for each field. If None, use 1.0 for all fields.
    """

    def __init__(
        self,
        window: Any,
        field_order: Sequence[str] | None = None,
        add_relative_time: bool = True,
        add_time_x_values: bool = True,
        fill_nan: float = 0.0,
        flatten_spatial: bool = False,
        field_scale: Mapping[str, float] | None = None,
    ):
        self.window = window
        self.field_order = field_order
        self.add_relative_time = add_relative_time
        self.add_time_x_values = add_time_x_values
        self.fill_nan = fill_nan
        self.flatten_spatial = flatten_spatial
        self.field_scale = field_scale

    def _sorted_fields(self, y: MaskedStateObservationSet) -> tuple[str, ...]:
        """Set field order to sorted key in observation fields.

        Args:
            y (MaskedStateObservationSet): observation to sort

        Returns:
            tuple[str, ...]: sorted fields
        """
        keys = list(y.state.fields.keys(sort=True))
        if self.field_order is None:
            self.field_order = tuple(keys)
        for k in self.field_order:
            if k not in keys:
                raise KeyError(f"Requested field '{k}' not present in observation fields {list(keys)}")
        return self.field_order

    @staticmethod
    def _relative_time(ab: tuple[int, int], device: torch.device, dtype: torch.dtype, time_len: int) -> torch.Tensor:
        """Build relative time tensor with given number of points from past and future
        Args:
            ab (tuple[int, int]): number of points from past and future (past, future)
            device (torch.device): device to build tensor on
            dtype (torch.dtype): dtype of the tensor
            time_len (int): length of the time axis

        Returns:
            torch.Tensor: relative time tensor
        """
        if sum(ab) + 1 > time_len:
            raise ValueError(
                f"Cannot build relative time: requested size={sum(ab) + 1}, " f"but observation has T={time_len}"
            )

        rel_1d = torch.arange(-ab[0], ab[1] + 1, device=device, dtype=dtype)
        return rel_1d.view(1, 1, time_len, 1)

    def _build_single_input(self, y: MaskedStateObservationSet, ab: tuple[int, int]) -> torch.Tensor:
        fields = self._sorted_fields(y)

        values: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []

        for k in fields:
            v = y.state.fields[k]
            if self.field_scale is not None:
                v = v / self.field_scale[k]
            m = y.mask.fields[k].to(dtype=v.dtype)

            v = torch.nan_to_num(v, nan=self.fill_nan)
            values.append(v.flatten(start_dim=2) if self.flatten_spatial else v)
            masks.append(m.flatten(start_dim=2) if self.flatten_spatial else m)

        # (B, C, T, S) if spatial is kept, or (B, C, T, S_flat) if flattened
        values = torch.stack(values, dim=1)
        masks = torch.stack(masks, dim=1)
        features = torch.cat([values, masks], dim=1)

        if self.add_relative_time:
            if features.ndim != 4:
                raise ValueError(f"Expected a 4D feature tensor, got shape={tuple(features.shape)}")

            btch, _, t, s = features.shape
            rel = self._relative_time(ab, device=features.device, dtype=features.dtype, time_len=t)
            rel = rel.expand(btch, 1, t, s)
            features = torch.cat([features, rel], dim=1)

            if self.add_time_x_values:
                features = torch.cat([features, values * rel], dim=1)

        return features

    def _window_has(self, key: str) -> bool:
        if isinstance(self.window, Mapping):
            return key in self.window
        return hasattr(self.window, key)

    def _window_value(self, key: str) -> int:
        if isinstance(self.window, Mapping):
            return int(self.window[key])
        return int(getattr(self.window, key))

    def extents(self, slice_name: str) -> tuple[int, int]:
        """Past and future steps around the initial condition of one slice.

        ic1 and ic2 are checked before a and b, because an inference window names its only slice ic.
        """
        if slice_name == "ic2":
            return self._window_value("a2"), self._window_value("b2")
        if slice_name == "ic1":
            return self._window_value("a1"), self._window_value("b1")
        if self._window_has("a") and self._window_has("b"):
            return self._window_value("a"), self._window_value("b")
        return self._window_value("a1"), self._window_value("b1")

    @staticmethod
    def condition_names(spec: WindowSpec) -> tuple[str, ...]:
        if "ic1" in spec.slices:
            names = ["ic1"]
        elif "ic" in spec.slices:
            names = ["ic"]
        else:
            raise KeyError(f"Window spec has no ic slice, found {list(spec.slices)}")
        if "ic2" in spec.slices:
            names.append("ic2")
        return tuple(names)

    def _features_for_slice(self, series: Series, slice_name: str) -> torch.Tensor:
        start, end = series.spec.slices[slice_name]
        past, future = self.extents(slice_name)
        if end - start != past + future + 1:
            raise ValueError(
                f"Slice '{slice_name}' has length {end - start}, window extents require {past + future + 1}."
            )
        window = slice_time(series, start, end)
        return self._build_single_input(y=window.observation, ab=(past, future))

    def build(self, series: Series) -> tuple[torch.Tensor, ...]:
        if series.spec is None:
            raise ValueError("Feature builder requires a window spec on the series.")
        return tuple(self._features_for_slice(series, name) for name in self.condition_names(series.spec))

    def pack_predictions_into_state(self, predictions: torch.Tensor, time_axis: torch.Tensor) -> State:
        """Pack predictions of neural network into state object.

        It uses field order to parse tensor with predictions. Batch size is inferred from tensordict shape.

        Args:
            predictions (torch.Tensor): predictions to pack
            time_axis (torch.Tensor): time axis to set for the state
        Returns:
            State: state object containing predictions
        """
        field_names = self.field_order
        state_dict = {}
        for i, name in enumerate(field_names):
            values = predictions[:, i, ...].unsqueeze(1)
            if self.field_scale is not None:
                values = values * self.field_scale[name]
            state_dict[name] = values
        batch_size = (predictions.shape[0], 1)
        return State(TensorDict(state_dict, batch_size=batch_size), time_axis=time_axis)

    def to_config(self) -> dict[str, Any]:
        """Return a JSON-serializable config dictionary for this feature builder."""
        past, future = self.extents("ic")
        return {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "window": {"a": past, "b": future},
            "field_order": None if self.field_order is None else list(self.field_order),
            "add_relative_time": bool(self.add_relative_time),
            "add_time_x_values": bool(self.add_time_x_values),
            "fill_nan": float(self.fill_nan),
            "flatten_spatial": bool(self.flatten_spatial),
            "field_scale": (
                None if self.field_scale is None else {str(k): float(v) for k, v in self.field_scale.items()}
            ),
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "MaskedObservationsFeatureBuilder":
        """Reconstruct a feature builder from a serialized config dictionary."""
        params = dict(config)
        target_path = params.pop("class", None)
        if target_path:
            module_name, _, attr_name = str(target_path).rpartition(".")
            target_cls = getattr(importlib.import_module(module_name), attr_name)
            if target_cls is not cls and issubclass(target_cls, cls):
                return target_cls.from_config(config)
        if params.get("field_order") is not None:
            params["field_order"] = tuple(params["field_order"])
        return cls(**params)


_DIFFUSIVITY_FLOOR = 1e-12


def _positive_std(value: torch.Tensor) -> float:
    std = value.detach().float().std()
    if not torch.isfinite(std) or float(std) == 0.0:
        raise ValueError(f"Forcing standard deviation must be positive, got {float(std)}.")
    return float(std)


def npzd_forcing_scale(dynamic_inputs: State) -> dict[str, float]:
    """Scales for the two forcing channels, taken over the whole simulation.

    Surface irradiance is divided by its standard deviation. Diffusivity is divided by the standard deviation of
    log10(nuh), because the raw values span several orders of magnitude.
    """
    irradiance = dynamic_inputs.fields["I_0"]
    diffusivity = dynamic_inputs.fields["nuh"].clamp_min(_DIFFUSIVITY_FLOOR).log10()
    return {"I_0": _positive_std(irradiance), "nuh": _positive_std(diffusivity)}


def _surface(value: torch.Tensor) -> torch.Tensor:
    """Collapse a surface series to (batch, time)."""
    return value.reshape(value.shape[0], value.shape[1], -1).mean(dim=-1)


def _on_layers(value: torch.Tensor, nlev: int) -> torch.Tensor:
    """Return a column on the tracer levels.

    GOTM stores diffusivity on the interfaces, one point longer than the layers. Neighboring interfaces are averaged
    onto the layer between them.
    """
    column = value.reshape(value.shape[0], value.shape[1], -1)
    if column.shape[-1] == nlev + 1:
        column = 0.5 * (column[..., :-1] + column[..., 1:])
    if column.shape[-1] != nlev:
        raise ValueError(f"Forcing depth {column.shape[-1]} does not match {nlev} tracer levels.")
    return column


class GOTMNPZDFeatureBuilder(MaskedObservationsFeatureBuilder):
    """Masked observation features plus surface irradiance and diffusivity.

    The extra channels are I_0, broadcast over depth, and log10(nuh) on the tracer levels. Both are divided by the
    scales from npzd_forcing_scale.
    """

    def __init__(self, forcing_scale: Mapping[str, float] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.forcing_scale = forcing_scale

    def to_config(self) -> dict[str, Any]:
        """Return a JSON-serializable config dictionary for this feature builder."""
        config = super().to_config()
        config["forcing_scale"] = (
            None if self.forcing_scale is None else {str(k): float(v) for k, v in self.forcing_scale.items()}
        )
        return config

    def _forcing_channels(self, forcing: State, nlev: int) -> torch.Tensor:
        if not self.forcing_scale:
            raise ValueError("NPZD feature builder requires forcing scales from the training simulation.")
        irradiance = _surface(forcing.fields["I_0"]) / self.forcing_scale["I_0"]
        diffusivity = _on_layers(forcing.fields["nuh"], nlev).clamp_min(_DIFFUSIVITY_FLOOR).log10()
        diffusivity = diffusivity / self.forcing_scale["nuh"]
        batch, time = irradiance.shape
        irradiance = irradiance.view(batch, 1, time, 1).expand(batch, 1, time, nlev)
        return torch.cat((irradiance, diffusivity[:, None]), dim=1)

    def _features_for_slice(self, series: Series, slice_name: str) -> torch.Tensor:
        features = super()._features_for_slice(series, slice_name)
        if series.dynamic_input is None:
            raise ValueError("NPZD feature builder requires dynamic input on the series.")
        start, end = series.spec.slices[slice_name]
        forcing = slice_time(series.dynamic_input, start, end)
        extra = self._forcing_channels(forcing, features.shape[-1])
        if extra.shape[-2] != features.shape[-2]:
            raise ValueError(
                f"Forcing time length {extra.shape[-2]} does not match the observation window {features.shape[-2]}."
            )
        return torch.cat((features, extra.to(dtype=features.dtype)), dim=1)
