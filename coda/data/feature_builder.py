"""Module contains abstract class for feature builders and implementaions for some common cases."""
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Optional

import torch
from adda.observation.data import MaskedStateObservationSet
from adda.system.state import State
from tensordict import TensorDict  # type: ignore[import-untyped]

from coda.data.helpers import restrict_time_domain_by_index
from coda.data.sampling import InferenceStrategy, Sample, StrongConstraintStrategy, WeakConstraintStrategy


class FeatureBuilder(ABC):
    """Abstract class for feature builders.

    Inherit from this class to implement a new feature builder.
    Feature builder is responsible for building input features from sample object.

    Properties:
        field_order (Optional[Sequence[str]]): order of fields in the feature tensor
    """

    field_order: Optional[Sequence[str]]

    @abstractmethod
    def build(self, sample: Sample) -> torch.Tensor:
        """Build input features from sample object.

        Implement this method in the child class.

        Args:
            sample (Sample): sample object containing observation, operator, dynamic input, static input
                and ground truth.

        Returns:
            torch.Tensor: input features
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

    @staticmethod
    def _flatten_spatial(v: torch.Tensor) -> torch.Tensor:
        """Flatten spatial dimensions of the tensor.

        v: (B, T, *spatial) -> (B, T, S)
        This is a helper method for building features if spatial dimensions are greater than one.
        Use this method to flatten spatial dimensions rather than using torch.flatten directly.
        This improves readability of the code and reduces the risk of mistakes.

        Args:
            v (torch.Tensor): tensor to flatten

        Returns:
            torch.Tensor: flattened tensor
        """
        return v.flatten(start_dim=2)

    def restrict_time_domain_by_bound(
        self,
        y: MaskedStateObservationSet,
        bound: tuple[int, int],
    ) -> MaskedStateObservationSet:
        """Wrapper for restrict_time_domain_by_index method.

        Args:
            y (MaskedStateObservationSet): masked observation to restrict
            bound (tuple[int, int]): bound to restrict (right index treated as inclusive)

        Returns:
            MaskedStateObservationSet: restricted observation
        """
        return restrict_time_domain_by_index(y, bound[0], bound[1])


class MaskedObservationsFeatureBuilder(FeatureBuilder):
    """Feature builder for masked observation sets.

    Args:
        field_order (Optional[Sequence[str]]): order of fields in the feature tensor. If None, use sorted order of
            fields in the observation.
        add_relative_time (bool): if True, add relative time to the feature tensor
        add_time_x_values (bool): if True, add time relative time multiplied by values to the feature tensor
        fill_nan (float): value to fill nan in the feature tensor
        flatten_spatial (bool): if True, flatten spatial dimensions in the feature tensor
    """

    def __init__(
        self,
        field_order: Optional[Sequence[str]] = None,
        add_relative_time: bool = True,
        add_time_x_values: bool = True,
        fill_nan: float = 0.0,
        flatten_spatial: bool = False,
    ):
        self.field_order = field_order
        self.add_relative_time = add_relative_time
        self.add_time_x_values = add_time_x_values
        self.fill_nan = fill_nan
        self.flatten_spatial = flatten_spatial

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
            m = y.mask.fields[k].to(dtype=v.dtype)

            v = torch.nan_to_num(v, nan=self.fill_nan)
            values.append(self._flatten_spatial(v) if self.flatten_spatial else v)
            masks.append(self._flatten_spatial(m) if self.flatten_spatial else m)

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

    def build(self, sample: Sample) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(sample.strategy, InferenceStrategy):
            return self._build_single_input(
                y=self.restrict_time_domain_by_bound(y=sample.observation, bound=sample.strategy.first_ic_bound),
                ab=sample.strategy.first_ic_ab,
            )
        elif isinstance(sample.strategy, StrongConstraintStrategy):
            return self._build_single_input(
                y=self.restrict_time_domain_by_bound(y=sample.observation, bound=sample.strategy.first_ic_bound),
                ab=sample.strategy.first_ic_ab,
            )
        elif isinstance(sample.strategy, WeakConstraintStrategy):
            first = self._build_single_input(
                y=self.restrict_time_domain_by_bound(y=sample.observation, bound=sample.strategy.first_ic_bound),
                ab=sample.strategy.first_ic_ab,
            )
            second = self._build_single_input(
                y=self.restrict_time_domain_by_bound(y=sample.observation, bound=sample.strategy.second_ic_bound),
                ab=sample.strategy.second_ic_ab,
            )
            return (first, second)

    def pack_predictions_into_state(self, predictions: torch.Tensor) -> State:
        """Pack predictions of neural network into state object. It uses field order to parse tensor with predictions.
        Batch size is inferred from tensordict shape. Time axis is set to a dummy value.

        Args:
            predictions (torch.Tensor): predictions to pack

        Returns:
            State: state object containing predictions
        """
        field_names = self.field_order
        state_dict = {name: predictions[:, i, ...].unsqueeze(1) for i, name in enumerate(field_names)}
        batch_size = (predictions.shape[0], 1)
        dummy_time_axis = torch.tensor([0.0])
        return State(TensorDict(state_dict, batch_size=batch_size), time_axis=dummy_time_axis)
