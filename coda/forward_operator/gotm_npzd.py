from collections.abc import Sequence
from typing import Union

import torch
from adda.system.state import State
from diffops.fabm.gotm_light_model import GOTMLightModel
from diffops.fabm.gotm_npzd_model import GOTMNPZDModel
from diffops.gotm.gotm import TracerSimulationOperator
from tensordict import TensorDict

from coda.forward_operator.base import ForwardOperator

# Axis-1 order expected by GOTMNPZDModel. Each field is (batch, time=1, nlev);
# concatenating on dim 1 turns that singleton time axis into the tracer axis.
NPZD_TRACERS = ("npzd_nut", "npzd_phy", "npzd_zoo", "npzd_det")
# These forcings are (batch, time=1, ...). h and nuh keep the axis they were loaded with.
SURFACE_FORCING = ("I_0", "z", "zeta")


def _tracer_operator(model) -> TracerSimulationOperator:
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
    """

    def __init__(
        self,
        *args,
        path_fabm_file: str,
        path_gotm_file: str,
        tracer_keys: Sequence[str] = NPZD_TRACERS,
        repair_state: bool = True,
        device: str = "cpu",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        npzd_model = GOTMNPZDModel.create_model_from_yaml_file(
            path_fabm=path_fabm_file,
            path_gotm=path_gotm_file,
            device=device,
        )
        light_model = GOTMLightModel.create_model_from_yaml_file(
            path_fabm=path_fabm_file,
            path_gotm=path_gotm_file,
            device=device,
        )
        npzd_model.repair_state = repair_state
        light_model.repair_state = repair_state
        self._tracer_keys = tuple(tracer_keys)
        self._forward_operator = _tracer_operator(light_model.couple(npzd_model))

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
        dt: Union[torch.Tensor, float],
        dynamic_inputs: State,
        static_inputs: State = None,
    ) -> State:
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
