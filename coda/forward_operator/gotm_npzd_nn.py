"""GOTM forward operators whose NPZD tendencies involve a neural network."""

from collections.abc import Mapping, Sequence

import torch
from diffops.fabm.gotm_light_model import GOTMLightModel
from diffops.fabm.gotm_npzd_model import GOTMNPZDModel
from tensordict import TensorDict
from torch import nn

from coda.forward_operator.base import channel_widths
from coda.forward_operator.gotm_npzd import (
    GOTMNPZDForwardOperator,
    NPZDFreeParameters,
    PER_DAY_PARAMETERS,
    POSITIVE_PARAMETERS,
    SECONDS_PER_DAY,
    SINKING_PARAMETERS,
)

LIGHT_INPUTS = ("light_par", "light_par0")
NN_POSITIVE_PARAMETERS = ("p0", "kc")
NN_SINKING_PARAMETERS = ("w_p", "w_d")


def _input_specs(inputs: Sequence[Mapping]) -> tuple[dict, ...]:
    specs = []
    for item in inputs:
        specs.append(
            {
                "name": str(item["name"]),
                "scale": float(item.get("scale", 1.0)),
                "broadcast": bool(item.get("broadcast", False)),
            }
        )
    return tuple(specs)


def _as_channel(value: torch.Tensor, batch: int, nlev: int, broadcast: bool) -> torch.Tensor:
    if broadcast or value.numel() == batch:
        return value.reshape(batch).view(batch, 1, 1).expand(batch, 1, nlev)
    return value.reshape(batch, nlev).unsqueeze(1)


class GOTMNPZDNNModel(GOTMNPZDModel):
    """NPZD transport model whose reaction tendencies are predicted by a network.

    Sinking, light attenuation, and the non-negativity repair stay on GOTMNPZDModel. do replaces the analytical reaction
    with parametrization_network. BioModel integrates that tendency with the ODE scheme loaded from the GOTM
    configuration.
    """

    parametrization_network: torch.nn.Module = None
    input_specs: tuple[dict, ...] = ()
    field_scale: Mapping[str, float] = None
    tracer_keys: tuple[str, ...] = ()

    def _depth(self, dynamic_inputs: TensorDict, batch: int, nlev: int) -> torch.Tensor:
        depth = dynamic_inputs["z"].reshape(batch, nlev)
        surface = dynamic_inputs["zeta"].reshape(batch).unsqueeze(-1)
        layer_height = dynamic_inputs["h"].reshape(batch, -1, nlev)[:, 0, :]
        thickness = layer_height.sum(dim=-1).clamp_min(torch.finfo(depth.dtype).tiny)
        return (depth - surface) / thickness.unsqueeze(-1)

    def _channel(
        self,
        name: str,
        concentration: TensorDict,
        dynamic_inputs: TensorDict,
        *,
        batch: int,
        nlev: int,
        broadcast: bool,
    ) -> torch.Tensor:
        if name == "depth":
            return self._depth(dynamic_inputs, batch, nlev).unsqueeze(1)
        if name in concentration.keys():
            value = concentration[name]
        elif name in dynamic_inputs.keys():
            value = dynamic_inputs[name]
        else:
            raise KeyError(f"Parametrization input '{name}' is not on the state or the forcing.")
        return _as_channel(value, batch, nlev, broadcast)

    def _tracer_scale(self, pelagic: torch.Tensor) -> torch.Tensor:
        if self.field_scale is None:
            values = [1.0] * len(self.tracer_keys)
        else:
            values = [float(self.field_scale[name]) for name in self.tracer_keys]
        return torch.tensor(values, device=pelagic.device, dtype=pelagic.dtype).view(1, -1, 1)

    def _correction(self, concentration: torch.Tensor | TensorDict, dynamic_inputs) -> torch.Tensor:
        pelagic = concentration["pelagic"] if isinstance(concentration, TensorDict) else concentration
        batch, _, nlev = pelagic.shape
        scale = self._tracer_scale(pelagic)
        channels = [pelagic / scale]
        for spec in self.input_specs:
            channel = self._channel(
                spec["name"], concentration, dynamic_inputs, batch=batch, nlev=nlev, broadcast=spec["broadcast"]
            )
            channels.append(channel.to(dtype=pelagic.dtype) / spec["scale"])
        features = torch.cat(channels, dim=1)

        network = self.parametrization_network
        parameter = next(network.parameters())
        raw = network(features.to(device=parameter.device, dtype=parameter.dtype))
        return raw.to(device=pelagic.device, dtype=pelagic.dtype) * scale / SECONDS_PER_DAY

    def do(self, concentration: torch.Tensor | TensorDict, dynamic_inputs, *args, **kwargs):
        tendency = self._correction(concentration, dynamic_inputs)
        if isinstance(concentration, TensorDict):
            return TensorDict({"pelagic": tendency}, batch_size=concentration.batch_size)
        return tendency


class GOTMNPZDResidualModel(GOTMNPZDNNModel):
    """Analytical NPZD reaction plus a network correction.

    The correction is a concentration per second, the same units as ``GOTMNPZDModel.do``. A zero correction leaves the
    original reaction unchanged.
    """

    def do(self, concentration: torch.Tensor | TensorDict, dynamic_inputs, *args, **kwargs):
        analytical = GOTMNPZDModel.do(self, concentration, dynamic_inputs, *args, **kwargs)
        correction = self._correction(concentration, dynamic_inputs)
        if isinstance(analytical, TensorDict):
            return TensorDict(
                {"pelagic": analytical["pelagic"] + correction},
                batch_size=analytical.batch_size,
            )
        return analytical + correction


def _zero_last_convolution(network: nn.Module) -> None:
    convolutions = [module for module in network.modules() if hasattr(module, "in_channels")]
    if not convolutions:
        raise ValueError("parametrization_network must contain at least one convolution.")
    last = convolutions[-1]
    nn.init.zeros_(last.weight)
    if last.bias is not None:
        nn.init.zeros_(last.bias)


class GOTMNPZDNNForwardOperator(GOTMNPZDForwardOperator):
    """GOTM transport with biogeochemical tendencies from parametrization_network.

    Args:
        parametrization_network (torch.nn.Module): maps one column to one tendency per tracer
        tracer_keys (Sequence[str]): pelagic tracers, in the order of the network output
        inputs (Sequence[Mapping]): extra channels after the tracers. Each mapping has a name and may set scale and
            broadcast.
        field_scale (Mapping[str, float]): per-tracer scale used to normalize inputs and restore tendency units
    """

    def __init__(
        self,
        parametrization_network: torch.nn.Module,
        tracer_keys: Sequence[str],
        inputs: Sequence[Mapping],
        field_scale: Mapping[str, float],
        **kwargs,
    ):
        self.parametrization_network = parametrization_network
        self._input_specs = _input_specs(inputs)
        self._field_scale = field_scale
        tracer_keys = tuple(tracer_keys)
        in_channels, out_channels = channel_widths(parametrization_network)
        n_inputs = len(tracer_keys) + len(self._input_specs)
        if in_channels != n_inputs or out_channels != len(tracer_keys):
            raise ValueError(
                "parametrization_network widths do not match the preset: "
                f"layers {[in_channels, out_channels]}, tracers {len(tracer_keys)}, "
                f"extra inputs {len(self._input_specs)}."
            )
        super().__init__(tracer_keys=tracer_keys, **kwargs)

    def _build_model(self):
        model = GOTMNPZDNNModel.create_model_from_yaml_file(
            path_fabm=self._path_fabm_file,
            path_gotm=self._path_gotm_file,
            device=self._device,
        )
        model.repair_state = self._repair_state
        model.parametrization_network = self.parametrization_network
        model.input_specs = self._input_specs
        model.field_scale = self._field_scale
        model.tracer_keys = self._tracer_keys
        light_model = None
        coupled = model
        if any(spec["name"] in LIGHT_INPUTS for spec in self._input_specs):
            light_model = GOTMLightModel.create_model_from_yaml_file(
                path_fabm=self._path_fabm_file,
                path_gotm=self._path_gotm_file,
                device=self._device,
            )
            light_model.repair_state = self._repair_state
            coupled = light_model.couple(model)
        if self._learn_parameters:
            self.free_parameters = NPZDFreeParameters(
                model,
                light_model,
                NN_POSITIVE_PARAMETERS,
                (),
                NN_SINKING_PARAMETERS,
            )
        return coupled


class GOTMNPZDResidualForwardOperator(GOTMNPZDNNForwardOperator):
    """GOTM transport with the analytical NPZD reaction plus a network correction.

    ``learn_parameters`` registers the same coefficients as the analytical operator, so a parameter-tuning checkpoint
    can be copied onto ``free_parameters``. ``freeze_parameters`` keeps those tensors in the model and out of the
    optimizer. The correction's last layer starts at zero, so the first rollout is the analytical reaction.

    Args:
        freeze_parameters (bool): when True, NPZD coefficients require ``learn_parameters`` and do not receive
            gradients. Load their values from a parameter-tuning checkpoint before training.
    """

    def __init__(self, freeze_parameters: bool = False, **kwargs):
        self._freeze_parameters = freeze_parameters
        super().__init__(**kwargs)

    def _build_model(self):
        model = GOTMNPZDResidualModel.create_model_from_yaml_file(
            path_fabm=self._path_fabm_file,
            path_gotm=self._path_gotm_file,
            device=self._device,
        )
        model.repair_state = self._repair_state
        model.parametrization_network = self.parametrization_network
        model.input_specs = self._input_specs
        model.field_scale = self._field_scale
        model.tracer_keys = self._tracer_keys
        _zero_last_convolution(self.parametrization_network)
        light_model = GOTMLightModel.create_model_from_yaml_file(
            path_fabm=self._path_fabm_file,
            path_gotm=self._path_gotm_file,
            device=self._device,
        )
        light_model.repair_state = self._repair_state
        coupled = light_model.couple(model)
        if self._freeze_parameters and not self._learn_parameters:
            raise ValueError("freeze_parameters requires learn_parameters so the tuned coefficients exist.")
        if self._learn_parameters:
            self.free_parameters = NPZDFreeParameters(
                model,
                light_model,
                POSITIVE_PARAMETERS,
                PER_DAY_PARAMETERS,
                SINKING_PARAMETERS,
            )
            if self._freeze_parameters:
                for parameter in self.free_parameters.parameters():
                    parameter.requires_grad = False
        return coupled
