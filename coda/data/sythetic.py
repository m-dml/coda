from typing import Any, Optional, Union

import torch
from adda.observation.data import MaskedStateObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp
from adda.system.state import State
from torch.utils.data import Dataset

from coda.data.helpers import restrict_time_domain_by_index, stack_adda_objects
from coda.data.sampling import Sample, SamplingStrategy


class MaskedObservationsDataset(Dataset):
    def __init__(
        self,
        strategy: SamplingStrategy,
        observation: Union[MaskedStateObservationSet, list[MaskedStateObservationSet]],
        operators: Union[MaskedIidGaussianObsOp, list[MaskedIidGaussianObsOp]],
        dynamic_input: Optional[Union[State, list[State]]] = None,
        static_input: Optional[Union[State, list[State]]] = None,
        ground_truth: Optional[Union[State, list[State]]] = None,
    ):
        super().__init__()
        self.strategy: SamplingStrategy = strategy
        self.observation: list[MaskedStateObservationSet] = self.__wrap_into_list(observation)
        self.operators: list[MaskedIidGaussianObsOp] = self.__wrap_into_list(operators)
        self.dynamic_input: Optional[list[State]] = self.__wrap_into_list(dynamic_input)
        self.static_input: Optional[list[State]] = self.__wrap_into_list(static_input)
        self.ground_truth: Optional[list[State]] = self.__wrap_into_list(ground_truth)
        self.__check_input_data_objects()
        self.__setup_sampling_map()

    def __check_input_data_objects(self):
        """Check that every list has nessesery number of objects and that objects have the same length."""

    @staticmethod
    def __wrap_into_list(item: Any) -> list[Any]:
        if item is None:
            return None
        if not isinstance(item, list):
            item = [item]
        return item

    @staticmethod
    def length_of_observation(observation: MaskedStateObservationSet) -> int:
        return observation.state.fields.size(1)

    def __setup_sampling_map(self):
        n_time_steps = [self.length_of_observation(obj) for obj in self.observation]
        self._sampling_map: torch.Tensor = self.strategy.prepare_sampling_map(n_time_steps)

    @staticmethod
    def _restrict_time_domain(obj, i_set: int, i_start: int, i_end: int):
        if obj is None:
            return None
        return restrict_time_domain_by_index(obj[i_set], i_start, i_end)

    def __len__(self):
        return self._sampling_map.size(1)

    def __getitem__(self, i: int):
        i_set, i_start, i_end = self._sampling_map[:, i]
        sample = Sample(
            strategy=self.strategy,
            observation=self._restrict_time_domain(self.observation, i_set, i_start, i_end),
            operator=self._restrict_time_domain(self.operators, i_set, i_start, i_end),
            ground_truth=self._restrict_time_domain(self.ground_truth, i_set, i_start, i_end),
            dynamic_input=self._restrict_time_domain(self.dynamic_input, i_set, i_start, i_end),
            static_input=self.static_input[i_set] if self.static_input else None,
        )
        return sample


def collate_samples(batch: list[Sample]):
    item = batch[0]
    return Sample(
        strategy=item.strategy,
        observation=stack_adda_objects([obj.observation for obj in batch]),
        operator=stack_adda_objects([obj.operator for obj in batch]),
        ground_truth=stack_adda_objects([obj.ground_truth for obj in batch]) if batch[0].ground_truth else None,
        dynamic_input=stack_adda_objects([obj.dynamic_input for obj in batch]) if batch[0].dynamic_input else None,
        static_input=stack_adda_objects([obj.static_input for obj in batch]) if batch[0].static_input else None,
    )


if __name__ == "__main__":
    pass
