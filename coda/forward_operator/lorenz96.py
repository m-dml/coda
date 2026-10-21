"""This module contains implementation of Lorenz 96 dynamics forward operator."""
from typing import Optional, Union

import torch
from adda.system.state import State
from mdml_sim.lorenz96 import L96Simulator

from coda.forward_operator.base import ForwardOperator


class L96ForwardOperator(ForwardOperator):
    """Lorenz 96 dynamics forward operator.

    This class implements the Lorenz 96 dynamics forward operator.
    It is a wrapper of Lorenz 96 simulator from mdml_sim package.

    Args:
        forcing (float): forcing parameter for the Lorenz 96 dynamics
    """

    __x_field: str = "x"

    def __init__(self, forcing: float = 8.0):
        self.forcing = forcing
        self._sim = L96Simulator(forcing=self.forcing)

    def step(
        self,
        x: State,
        dt: Union[torch.Tensor, float],
        dynamic_inputs: Optional[State] = None,
        static_inputs: Optional[State] = None,
    ) -> State:
        """Compute the next state from the current state.

        Args:
            x (State): current system state
            dt (Union[torch.Tensor, float]): time step
            dynamic_inputs (Optional[State]): dynamic inputs. Used to pass forcing data nessessary for the step method
            static_inputs (Optional[State]): static inputs. Used to pass static data nessessary for the step method

        Returns:
            State: system state at the next time step
        """
        if self.__x_field not in x.fields.keys():
            raise KeyError(
                f"L96ForwardOperator expects field '{self.__x_field}' in State, got keys={list(x.fields.keys())}"
            )

        x_tensor = x.fields[self.__x_field]  # (B, T, X) with T=1 in rollout usage
        if x_tensor.shape[1] != 1:
            raise ValueError("L96ForwardOperator.step expects singleton time dimension (B,1,X)")

        x0 = x_tensor[:, 0, :]  # (B, X)

        dt_val = float(dt) if not torch.is_tensor(dt) else float(dt.detach().cpu().item())
        t = torch.tensor([0.0, dt_val], device=x0.device, dtype=x0.dtype)

        x1 = self._sim.integrate(t, x0)[:, 1, :]  # (B, X)

        new_fields = x.fields.clone()
        new_fields[self.__x_field] = x1.unsqueeze(1)  # (B,1,X)

        # advance time axis by dt
        new_time = x.time_axis + (
            dt if torch.is_tensor(dt) else torch.tensor(dt_val, device=x.time_axis.device, dtype=x.time_axis.dtype)
        )
        return State(new_fields, time_axis=new_time)
