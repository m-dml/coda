from typing import Union

import torch
from adda.system.state import State
from diffops.fabm.gotm_light_model import GOTMLightModel
from diffops.fabm.gotm_npzd_model import GOTMNPZDModel
from diffops.gotm.gotm import TracerSimulationOperator
from tensordict import TensorDict

from coda.forward_operator.base import ForwardOperator


class GOTMNPZDForwardOperator(ForwardOperator):
    __default_tracer_keys_npzd: list[str] = ["npzd_nut", "npzd_phy", "npzd_zoo", "npzd_det"]

    def __init__(
        self,
        *args,
        path_fabm_file: str,
        path_gotm_file: str,
        device: str = "cpu",
        tracer_keys_npzd: list[str] = __default_tracer_keys_npzd,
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
        light_model.repair_state = npzd_model.repair_state = True
        coupled_model = light_model.couple(npzd_model)

        self._tracer_keys_npzd = tracer_keys_npzd if tracer_keys_npzd else self._tracer_keys_npzd
        self._forward_operator = TracerSimulationOperator(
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
            model=coupled_model,
        )

    def step(
        self,
        x: State,
        dt: Union[torch.Tensor, float],
        dynamic_inputs: State,
        static_inputs: State = None,
    ) -> State:
        # TracerSimulationOperator expects (batch, tracer, nlev)
        # no changes are needed because singelton time dimension works as tracer dimension (batch, time=1, nlev)
        # however we need to stack fields together over tracer dimension
        x_tensors = [x.fields[key] for key in self._tracer_keys_npzd]
        x_tensor = torch.concat(x_tensors, dim=1)
        x_dict = TensorDict({"pelagic": x_tensor}, batch_size=x_tensor.shape[:1])
        batch_size = x_tensor.shape[0]
        dynamic_inputs_dict = TensorDict(dynamic_inputs.fields, batch_size=batch_size)
        # remove time dimension because TracerSimulationOperator expects (batch, nlev)
        dynamic_inputs_dict["I_0"] = dynamic_inputs_dict["I_0"].squeeze(1)
        dynamic_inputs_dict["z"] = dynamic_inputs_dict["z"].squeeze(1)
        dynamic_inputs_dict["zeta"] = dynamic_inputs_dict["zeta"].squeeze(1)

        integrated = self._forward_operator(
            concentration=x_dict,
            dt=dt,
            h=dynamic_inputs_dict["h"],
            nu=dynamic_inputs_dict["nuh"],
            dynamic_inputs=dynamic_inputs_dict,
        )
        # unstack fields back to (batch, time, tracer, nlev) and pack into state object
        integrated_dict = {
            key: integrated["pelagic"][:, i, :].unsqueeze(1) for i, key in enumerate(self._tracer_keys_npzd)
        }
        integrated_dict = TensorDict(integrated_dict, batch_size=x.fields.batch_size)
        return State(integrated_dict, time_axis=x.time_axis + dt)
