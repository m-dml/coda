"""Nodule contains sampling strategies abstraction layer.

Sampling strategies should be used to define sampling indexes map, local indexes to parse sample data, and other usefull
info/objects that dependes on sampling strategy.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

import torch
from adda.observation.data import ObservationSet
from adda.observation.operators import ObservationOperator
from adda.probability.distributions import DiagonalGaussian
from adda.system.state import State
from tensordict import TensorDict


@dataclass
class SamplingStrategy(ABC):
    """Abstract class for sampling strategies.

    Inherit from this class to implement a new sampling strategy.
    """

    @abstractmethod
    def inference_strategy(self) -> "InferenceStrategy":
        """Return inference strategy for this sampling strategy."""

    @abstractmethod
    def sampling_indexes_map(self, number_of_observations: int) -> torch.Tensor:
        """Define sampling indexes map for given number of observations.

        Args:
            number_of_observations (int): number of observations

        Returns:
            torch.Tensor: sampling indexes map (2, T_valid) where first row is local start indexes and second row is
                local end indexes.
        """

    def prepare_sampling_map(self, number_of_observations: Union[int, list[int]]) -> torch.Tensor:
        """Prepare sampling map for a several sequences of observations.

        This method stacks sampling indexes maps for each sequence in a single tensor adding sequence index as a
            first dimension.

        Args:
            number_of_observations (Union[int, list[int]]): number of observations

        Returns:
            torch.Tensor: sampling map [N, 2, T_valid] where N is number of sequences, 2 is number of rows in sampling
            indexes map and T_valid is total valid number of time steps from all sequences.
        """
        if isinstance(number_of_observations, int):
            number_of_observations: list[int] = [number_of_observations]

        list_of_maps = [self.sampling_indexes_map(n) for n in number_of_observations]
        sampling_map = torch.cat(
            [torch.cat([torch.full((1, t.shape[1]), i, dtype=t.dtype), t], dim=0) for i, t in enumerate(list_of_maps)],
            dim=1,
        )
        return sampling_map


@dataclass
class InferenceStrategy(SamplingStrategy):
    """Inference sampling strategy.

    This strategy is used to sample data for inference.
    Use this strategy to compute analirys using trained data assimilation model.

     Args:
        a (int): number of time steps from the past in relation to the initial state
        b (int): number of time steps from the future in relation to the initial state
        s (int): shift between sampled windows (-a, a+b)
    """

    a: int
    b: int
    s: int

    def __post_init__(self):
        self.first_ic_bound = (0, self.a + self.b + 1)

    def sampling_indexes_map(self, number_of_observations: int) -> torch.Tensor:
        """Define sampling indexes map for given number of observations.

        Indexes computed considering following constrains:
        - left from the initial state should be availabe 'a' observed time steps
        - right from the initial state should be availabe 'b' observed time steps
        - shift between sampled windows is 's' (between left bounds of samples)
        """
        i_start = self.a
        i_end = number_of_observations - self.b
        i_pos = torch.arange(i_start, i_end, self.s)
        return torch.stack([i_pos - self.a, i_pos + self.b + 1])

    def inference_strategy(self) -> "InferenceStrategy":
        return self


@dataclass
class StrongConstraintStrategy(SamplingStrategy):
    """Strong constraint sampling strategy.

    See implementations of 'sampling_indexes_map' method for more details.

    Args:
        a (int): number of time steps from the past in relation to the initial state
        b (int): number of time steps from the future in relation to the initial state
        r (int): number of time steps to rollout from the initial state
        s (int): shift between sampled windows (-a, a+ b + r)
    """

    a: int
    b: int
    r: int
    s: int

    def __post_init__(self):
        """Compute slicing indexes to parse sample data."""
        self.first_ic = self.a
        self.first_ic_bound = (0, self.a + self.b + 1)
        self.rollout_bound = (self.first_ic, self.first_ic + self.r + 1)

    @property
    def first_ic_ab(self) -> tuple[int, int]:
        """Get parameters for initial state packed in a tuple."""
        return self.a, self.b

    def sampling_indexes_map(self, number_of_observations: int) -> torch.Tensor:
        """Define sampling indexes map for given number of observations.

        Indexes computed considering following constrains:
        - left from the first state should be availabe 'a' observed time steps
        - right from the first state should be availabe 'b' observed time steps
        - rollout should be availabe 'r' observed time steps
        - shift between sampled windows is 's' (between left bounds of samples)

        Args:
            number_of_observations (int): number of observations

        Returns:
            torch.Tensor: sampling indexes map (2, T_valid) where first row is local start indexes and second row is
                local end indexes.
        """
        # calculate the offsets relative to the state
        left_offset = self.a
        right_offset = max(self.b, self.r)

        # define available first state positions
        i_start = left_offset
        i_end = number_of_observations - right_offset
        i_pos = torch.arange(i_start, i_end, self.s)
        return torch.stack([i_pos - left_offset, i_pos + right_offset + 1])

    def inference_strategy(self) -> InferenceStrategy:
        return InferenceStrategy(a=self.a, b=self.b, s=self.s)


@dataclass
class WeakConstraintStrategy(SamplingStrategy):
    """Weak constraint sampling strategy.

    See implementations of 'sampling_indexes_map' method for more details.

    Args:
        a1 (int): number of time steps from the past in relation to the first state
        a2 (int): number of time steps from the past in relation to the second state
        b1 (int): number of time steps from the future in relation to the first state
        b2 (int): number of time steps from the future in relation to the second state
        w (int): number of time steps between first and second state
        r (int): number of time steps to rollout from the first state
        s (int): shift between sampled windows (between left bounds of samples)
        alpha (float): weight of the model error temp in objective function
    """

    a1: int
    a2: int
    b1: int
    b2: int
    w: int
    r: int
    s: int
    alpha: float = 1.0

    def __post_init__(self):
        """Compute slicing indexes to parse sample data."""
        self.first_ic = self.a1
        self.second_ic = self.a1 + self.w
        self.first_ic_bound = (0, self.a1 + self.b1 + 1)
        self.second_ic_bound = (self.second_ic - self.a2, self.second_ic + self.b2 + 1)
        self.rollout_bound = (self.first_ic, self.first_ic + self.r + 1)
        self.window_bound = (self.first_ic, self.second_ic)

    @property
    def first_ic_ab(self) -> tuple[int, int]:
        """Get parameters for first initial state packed in a tuple."""
        return self.a1, self.b1

    @property
    def second_ic_ab(self) -> tuple[int, int]:
        """Get parameters for second initial state packed in a tuple."""
        return self.a2, self.b2

    @property
    def equal_ic_bounds(self) -> bool:
        """Check if sampling parameters for first and second initial states are the same."""
        if self.a1 == self.a2 and self.b1 == self.b2:
            return True
        return False

    @property
    def rollout_shorter_than_window(self) -> bool:
        """Check if rollout is shorter than window between first and second state."""
        if self.r < self.w:
            return True
        return False

    @property
    def rollout_local_bound(self) -> tuple[int, int]:
        """Get local bounds for rollout (considering that rollout data starts from the first index)"""
        return 0, self.r + 1

    def sampling_indexes_map(self, number_of_observations: int) -> torch.Tensor:
        """Define sampling indexes map for given number of observations.

        Indexes computed considering following constrains:
        - left from the first state should be availabe 'a1' observed time steps
        - right from the first state should be availabe 'b1' observed time steps
        - left from the second state should be availabe 'a2' observed time steps
        - right from the second state should be availabe 'b2' observed time steps
        - rollout from the first state should have 'r' observed time steps
        - between first and second state should be availabe 'w' observed time steps
        - shift between sampled windows is 's' (between left bounds of samples)
        """
        # calculate the offsets relative to the first state
        left_offset = max(self.a1, self.a2 - self.w)
        right_offset = max(self.b1, self.r, self.w + self.b2)

        # define available first state positions
        i_start = left_offset
        i_end = number_of_observations - right_offset
        i_pos = torch.arange(i_start, i_end, self.s)
        return torch.stack([i_pos - left_offset, i_pos + right_offset + 2])

    def model_error_distribution(self, state_example: State) -> DiagonalGaussian:
        """Define model error distribution for given state example.

        Assumes that all state variables has the same spacial dimension.

        Args:
            state_example (State): state example

        Returns:
            DiagonalGaussian: model error distribution
        """

        batch_size, _, n_variables = tuple(list(state_example.fields.values())[0].shape)
        mean = {}
        sigma = {}
        for key in state_example.fields.keys():
            mean[key] = torch.zeros(batch_size, 1, n_variables)
            sigma[key] = torch.ones(batch_size, 1, n_variables)
        mean = TensorDict(mean, batch_size=state_example.fields.batch_size)
        sigma = TensorDict(sigma, batch_size=state_example.fields.batch_size)

        return DiagonalGaussian(mean, sigma)

    def inference_strategy(self) -> InferenceStrategy:
        return InferenceStrategy(a=self.a1, b=self.b1, s=self.s)


@dataclass
class Sample:
    """Sample object containing all data for a single sample.

    Args:
        strategy (SamplingStrategy): sampling strategy used to create this sample
        observation (ObservationSet): observation set restricted to the sample time domain
        operator (ObservationOperator): observation operator restricted to the sample time domain
        ground_truth (Optional[State]): ground truth restricted to the sample time domain. Used to compute
            validation metrics if provided.
        dynamic_input (Optional[State]): dynamic input restricted to the sample time domain
        static_input (Optional[State]): static input
    """

    strategy: SamplingStrategy
    observation: ObservationSet
    operator: ObservationOperator
    ground_truth: Optional[State] = None
    dynamic_input: Optional[State] = None
    static_input: Optional[State] = None

    @property
    def has_ground_truth(self) -> bool:
        """Check if sample has ground truth data attached."""
        if self.ground_truth is None:
            return False
        return True
