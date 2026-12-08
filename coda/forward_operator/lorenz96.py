"""This module contains implementation of Lorenz 96 dynamics forward operator."""

import torch
from adda.system.state import State
from mdml_sim.lorenz96 import l96_tendencies_x, L96Simulator, L96SimulatorOneLevel

from coda.forward_operator.base import channel_widths, ForwardOperator, FreeParameters


class L96FreeParameters(FreeParameters):
    """Trainable Lorenz 96 forcing, drawn within a factor of two of the configured value."""

    def __init__(self, simulator, initial: float):
        super().__init__()
        self._simulator = simulator
        reference = torch.tensor(float(initial))
        self.register_buffer("reference_forcing", reference)
        self.forcing = torch.nn.Parameter(self.log_uniform(reference, decades=0.3))

    def current(self) -> dict[str, torch.Tensor]:
        return {"forcing": self.forcing}

    def apply(self) -> None:
        self._simulator.forcing = self.forcing


class L96ParametrizedSimulator(L96SimulatorOneLevel):
    """One-level Lorenz 96 with a learned tendency correction.

    The correction is a map of the local slow state. ``integrate`` evaluates this right-hand side at every solver stage.
    """

    def __init__(self, forcing, parametrization: torch.nn.Module, method: str = "rk4"):
        super().__init__(forcing=forcing, method=method)
        self.parametrization = parametrization

    def forward(self, time, state: torch.Tensor) -> torch.Tensor:
        del time
        tendency = l96_tendencies_x(state, self.forcing)
        correction = self.parametrization(state.unsqueeze(1)).squeeze(1)
        return tendency + correction


def _zero_last_layer(network: torch.nn.Module) -> None:
    convolutions = [module for module in network.modules() if hasattr(module, "in_channels")]
    if not convolutions:
        raise ValueError("parametrization_network must contain at least one convolution.")
    last = convolutions[-1]
    torch.nn.init.zeros_(last.weight)
    if last.bias is not None:
        torch.nn.init.zeros_(last.bias)


class L96ForwardOperator(ForwardOperator):
    """Lorenz 96 dynamics forward operator.

    This class implements the Lorenz 96 dynamics forward operator.
    It is a wrapper of Lorenz 96 simulator from mdml_sim package.

    Args:
        forcing (float): forcing parameter for the Lorenz 96 dynamics
        learn_parameters (bool): when True, expose the forcing as free_parameters
        parametrization_network (torch.nn.Module | None): pointwise map from x to a tendency correction. When set, the
            one-level tendency is integrated as tendencies(x) + parametrization_network(x).
    """

    __x_field: str = "x"

    def __init__(
        self,
        forcing: float = 8.0,
        learn_parameters: bool = False,
        parametrization_network: torch.nn.Module | None = None,
    ):
        self.forcing = forcing
        self.parametrization_network = parametrization_network
        if parametrization_network is None:
            self._sim = L96Simulator(forcing=self.forcing)
        else:
            in_channels, out_channels = channel_widths(parametrization_network)
            if in_channels != 1 or out_channels != 1:
                raise ValueError(
                    "Lorenz 96 parametrization maps one x channel to one tendency channel, "
                    f"got layers {[in_channels, out_channels]}."
                )
            _zero_last_layer(parametrization_network)
            self._sim = L96ParametrizedSimulator(self.forcing, parametrization_network)
        self.free_parameters = L96FreeParameters(self._sim, forcing) if learn_parameters else None

    def step(
        self,
        x: State,
        dt: torch.Tensor | float,
        dynamic_inputs: State | None = None,
        static_inputs: State | None = None,
    ) -> State:
        """Compute the next state from the current state.

        Args:
            x (State): current system state
            dt (torch.Tensor | float): time step
            dynamic_inputs (State | None): dynamic inputs. Used to pass forcing data nessessary for the step method
            static_inputs (State | None): static inputs. Used to pass static data nessessary for the step method

        Returns:
            State: system state at the next time step
        """
        if self.free_parameters is not None:
            self.free_parameters.apply()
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
