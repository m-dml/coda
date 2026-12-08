"""Base class for forward operators.

This level of abstraction is used to define the forward operator interface Operator can combine numerical solvers and
neural networks.
"""

from abc import ABC, abstractmethod

import torch
from adda.system.state import State
from adda.util.state_space import rollout
from torch import nn


class ForwardOperator(ABC):
    """Base class for forward operators.

    Inherit from this class to implement a new forward operator. Forward operator is responsible for computing the next
    state from the current state. We follow adda package signature for step method.
    """

    @abstractmethod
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

    def rollout(
        self,
        output_times: torch.Tensor,
        x0: State,
        dynamic_inputs: State | None = None,
        static_inputs: State | None = None,
    ) -> State:
        """Wraper of rollout function from adda package.

        This method is used to compute the rollout from the initial state.

        Args:
            output_times (torch.Tensor): times at which to compute the rollout
            x0 (State): initial system state
            dynamic_inputs (State | None): dynamic inputs. Used to pass forcing data nessessary for the step method
            static_inputs (State | None): static inputs. Used to pass static data nessessary for the step method

        Returns:
            State: state object containing all systems states computed at the output times
        """
        return rollout(self.step, output_times, x0, dynamic_inputs, static_inputs)


def channel_widths(network: nn.Module) -> tuple[int, int]:
    """First and last channel counts of a parametrization network."""
    convolutions = [module for module in network.modules() if hasattr(module, "in_channels")]
    if not convolutions:
        raise ValueError("parametrization_network must contain at least one convolution.")
    return int(convolutions[0].in_channels), int(convolutions[-1].out_channels)


class FreeParameters(nn.Module, ABC):
    """Trainable model parameters owned by a forward operator.

    Subclasses store one operator's free values and write them into that operator's model at the start of each step.
    ``current`` returns those values in the same units as the ``reference_*`` buffers.
    """

    @staticmethod
    def log_uniform(center: torch.Tensor, decades: float = 1.0) -> torch.Tensor:
        """Draw a positive value within ``decades`` orders of magnitude of ``center``."""
        center = center.detach().reshape(()).abs().clamp_min(1e-12)
        offset = torch.empty((), dtype=center.dtype, device=center.device).uniform_(-decades, decades)
        return center * 10**offset

    @staticmethod
    def inv_softplus(value: torch.Tensor) -> torch.Tensor:
        """Map a positive magnitude to the raw value whose softplus recovers it."""
        return value + torch.log(-torch.expm1(-value))

    @abstractmethod
    def current(self) -> dict[str, torch.Tensor]:
        """Constrained values, in the same units as the reference buffers."""

    def reference_error(self) -> dict[str, torch.Tensor]:
        """Relative error of each free value against its configured truth."""
        errors = {}
        for name, value in self.current().items():
            truth = getattr(self, f"reference_{name}")
            errors[name] = (value - truth).abs() / truth.abs().clamp_min(1e-12)
        return errors

    @abstractmethod
    def apply(self) -> None:
        """Write the current parameter values into the forward model."""
