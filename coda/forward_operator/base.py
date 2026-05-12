"""Base class for forward operators.

This level of abstraction is used to define the forward operator interface Operator can combine numerical solvers and
neural networks.
"""
from abc import ABC, abstractmethod
from typing import Optional, Union

import torch
from adda.system.state import State
from adda.util.state_space import rollout


class ForwardOperator(ABC):
    """Base class for forward operators.

    Inherit from this class to implement a new forward operator. Forward operator is responsible for computing the next
    state from the current state. We follow adda package signature for step method.
    """

    @abstractmethod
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

    def rollout(
        self,
        output_times: torch.Tensor,
        x0: State,
        dynamic_inputs: Union[State, None] = None,
        static_inputs: Union[State, None] = None,
    ) -> State:
        """Wraper of rollout function from adda package.

        This method is used to compute the rollout from the initial state.

        Args:
            output_times (torch.Tensor): times at which to compute the rollout
            x0 (State): initial system state
            dynamic_inputs (Optional[State]): dynamic inputs. Used to pass forcing data nessessary for the step method
            static_inputs (Optional[State]): static inputs. Used to pass static data nessessary for the step method

        Returns:
            State: state object containing all systems states computed at the output times
        """
        return rollout(self.step, output_times, x0, dynamic_inputs, static_inputs)
