from collections.abc import Sequence

import torch
from adda.system.state import State
from diffops.fabm.gotm_light_model import GOTMLightModel
from diffops.fabm.gotm_npzd_model import GOTMNPZDModel
from diffops.gotm.gotm import TracerSimulationOperator
from tensordict import TensorDict

from coda.forward_operator.base import ForwardOperator, FreeParameters

# Axis-1 order expected by GOTMNPZDModel. Each field is (batch, time=1, nlev);
# concatenating on dim 1 turns that singleton time axis into the tracer axis.
NPZD_TRACERS = ("npzd_nut", "npzd_phy", "npzd_zoo", "npzd_det")
# These forcings are (batch, time=1, ...). h and nuh keep the axis they were loaded with.
SURFACE_FORCING = ("I_0", "z", "zeta")
SECONDS_PER_DAY = 86400.0
POSITIVE_PARAMETERS = ("p0", "z0", "kc", "i_min", "iv", "alpha")
PER_DAY_PARAMETERS = ("rmax", "gmax", "rpn", "rzn", "rdn", "rpdu", "rpdl", "rzd")
SINKING_PARAMETERS = ("w_p", "w_d")


def _reference(npzd_model: GOTMNPZDModel, name: str, positive: tuple[str, ...]) -> torch.Tensor:
    value = npzd_model.parameters[name].detach().reshape(())
    if name in positive:
        return value.abs()
    return value * SECONDS_PER_DAY


class NPZDFreeParameters(FreeParameters):
    """Trainable NPZD parameters, drawn within a decade of the loaded values.

    Positive names stay in file units. Per-day and sinking names are stored per day and written per second. Sinking
    values stay negative. Light attenuation is written when a light model is given.
    """

    def __init__(
        self,
        npzd_model: GOTMNPZDModel,
        light_model: GOTMLightModel | None,
        positive: tuple[str, ...],
        per_day: tuple[str, ...],
        sinking: tuple[str, ...],
    ):
        super().__init__()
        self._npzd_model = npzd_model
        self._light_model = light_model
        self._positive = tuple(positive)
        self._per_day = tuple(per_day)
        self._sinking = tuple(sinking)
        self.raw = torch.nn.ParameterDict()
        for name in (*self._positive, *self._per_day, *self._sinking):
            reference = _reference(npzd_model, name, self._positive)
            self.register_buffer(f"reference_{name}", reference)
            self.raw[name] = torch.nn.Parameter(self.inv_softplus(self.log_uniform(reference)))

    def current(self) -> dict[str, torch.Tensor]:
        values = {name: torch.nn.functional.softplus(self.raw[name]) for name in (*self._positive, *self._per_day)}
        for name in self._sinking:
            values[name] = -torch.nn.functional.softplus(self.raw[name])
        return values

    def apply(self) -> None:
        current = self.current()
        for name in self._positive:
            self._npzd_model.parameters[name] = current[name]
        per_second = {name: current[name] / SECONDS_PER_DAY for name in (*self._per_day, *self._sinking)}
        for name, value in per_second.items():
            self._npzd_model.parameters[name] = value
        zero = per_second["w_p"].new_zeros(())
        self._npzd_model.ws = torch.stack([zero, per_second["w_p"], zero, per_second["w_d"]]).view(1, 4, 1)
        if self._light_model is None:
            return
        background = current["p0"] * current["kc"]
        for model in (self._npzd_model, self._light_model):
            model.light_attenuation_scale_factor = current["kc"]
            model.light_attenuation_background = background


def _tracer_operator(model, device: str) -> TracerSimulationOperator:
    return TracerSimulationOperator(
        bc_up_type_dif="neumann",
        bc_down_type_dif="neumann",
        bc_up_value_dif=0.0,
        bc_down_value_dif=0.0,
        bc_up_type_adv="flux",
        bc_down_type_adv="flux",
        bc_up_value_adv=0.0,
        bc_down_value_adv=0.0,
        scheme_adv="p2_pdm",
        conserve=False,
        implicitness=1.0,
        allow_negative=False,
        model=model,
        device=device,
    )


class GOTMNPZDForwardOperator(ForwardOperator):
    """Forward operator for the GOTM-NPZD model.

    This class implements the forward operator for the GOTM-NPZD model.
    It is a wrapper of the GOTMNPZDModel and GOTMLightModel classes from the diffops package.

    Args:
        path_fabm_file (str): path to the FABM file
        path_gotm_file (str): path to the GOTM file
        tracer_keys (Sequence[str]): keys of the tracers in the correct order
        repair_state (bool): whether to repair the state of the model
        device (str): device to use for the model
        learn_parameters (bool): when True, expose the NPZD parameters as free_parameters
    """

    def __init__(
        self,
        *args,
        path_fabm_file: str,
        path_gotm_file: str,
        tracer_keys: Sequence[str] = NPZD_TRACERS,
        repair_state: bool = True,
        device: str = "cpu",
        learn_parameters: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._path_fabm_file = path_fabm_file
        self._path_gotm_file = path_gotm_file
        self._repair_state = repair_state
        self._device = device
        self._tracer_keys = tuple(tracer_keys)
        self._learn_parameters = learn_parameters
        self.free_parameters = None
        self._forward_operator = _tracer_operator(self._build_model(), self._device)

    def _build_model(self):
        npzd_model = GOTMNPZDModel.create_model_from_yaml_file(
            path_fabm=self._path_fabm_file,
            path_gotm=self._path_gotm_file,
            device=self._device,
        )
        light_model = GOTMLightModel.create_model_from_yaml_file(
            path_fabm=self._path_fabm_file,
            path_gotm=self._path_gotm_file,
            device=self._device,
        )
        npzd_model.repair_state = self._repair_state
        light_model.repair_state = self._repair_state
        coupled = light_model.couple(npzd_model)
        if self._learn_parameters:
            self.free_parameters = NPZDFreeParameters(
                npzd_model,
                light_model,
                POSITIVE_PARAMETERS,
                PER_DAY_PARAMETERS,
                SINKING_PARAMETERS,
            )
        return coupled

    def _stack_tracers(self, state: State) -> TensorDict:
        tracers = torch.concat([state.fields[key] for key in self._tracer_keys], dim=1)
        return TensorDict({"pelagic": tracers}, batch_size=tracers.shape[:1])

    @staticmethod
    def _forcing(dynamic_inputs: State, batch_size: int) -> TensorDict:
        forcing = TensorDict(dynamic_inputs.fields, batch_size=batch_size)
        for name in SURFACE_FORCING:
            forcing[name] = forcing[name].squeeze(1)
        return forcing

    def _unstack_tracers(self, integrated: TensorDict, time_axis: torch.Tensor, batch_size) -> State:
        fields = {key: integrated["pelagic"][:, index, :].unsqueeze(1) for index, key in enumerate(self._tracer_keys)}
        return State(TensorDict(fields, batch_size=batch_size), time_axis=time_axis)

    def step(
        self,
        x: State,
        dt: torch.Tensor | float,
        dynamic_inputs: State,
        static_inputs: State = None,
    ) -> State:
        if self.free_parameters is not None:
            self.free_parameters.apply()
        tracers = self._stack_tracers(x)
        forcing = self._forcing(dynamic_inputs, batch_size=tracers.batch_size[0])
        integrated = self._forward_operator(
            concentration=tracers,
            dt=dt,
            h=forcing["h"],
            nu=forcing["nuh"],
            dynamic_inputs=forcing,
        )
        return self._unstack_tracers(integrated, x.time_axis + dt, x.fields.batch_size)
