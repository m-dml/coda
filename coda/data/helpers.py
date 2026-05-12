"""Module contains functions that improve workflow with adda package objects.

NOTE: This complete module might be moved to adda package in the future as part of abstraction layer for data handling.
"""
from collections.abc import Sequence
from typing import Union

import tensordict
import torch
from adda.observation.data import MaskedStateObservationSet, ObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp, ObservationOperator
from adda.system.state import State

AddaObjects = type(Union[State, ObservationSet, ObservationOperator, MaskedStateObservationSet, MaskedIidGaussianObsOp])


def get_time_axis(obj: AddaObjects) -> torch.Tensor:
    """Extract time axis from object.

    Args:
        obj (AddaObjects): adda package objects

    Return (torch.Tensor):
        tensor containing time-axis data
    """
    if isinstance(obj, State):
        return obj.time_axis
    if isinstance(obj, MaskedStateObservationSet):
        return obj.state.time_axis
    if isinstance(obj, MaskedIidGaussianObsOp):
        return obj.mask.time_axis
    try:
        _time_axis = obj.time_axis
        if not isinstance(_time_axis, torch.Tensor):
            _time_axis = torch.tensor(_time_axis)
        return _time_axis
    except AttributeError as exc:
        raise TypeError(f"object of type {type(obj)} doesn't have time_axis property") from exc


def has_same_time_axis(seuqnce_of_obj: Sequence[AddaObjects]) -> bool:
    """Check if all objects in sequence have the same time-axis.

    Args:
        sequence_of_obj (Sequence[AddaObjects]): sequence of adda package objects

    Return (bool):
        True if time-axis are the same for each object in sequence else False
    """
    ref_time_axis = get_time_axis(seuqnce_of_obj[0])
    for obj in seuqnce_of_obj:
        time_axis = get_time_axis(obj)
        if not torch.allclose(ref_time_axis, time_axis):
            return False
    return True


def all_pairs_share_time_axis(first: Sequence[AddaObjects], second: Sequence[AddaObjects]) -> bool:
    """Check if all pairs of objects from two sequences share time-axis.

    Args:
        first (Sequence[AddaObjects]): one sequence of adda package objects
        second (Sequence[AddaObjects]): another sequence of adda package objects

    Return (bool):
        True if pairs share time-axis else False
    """
    if len(first) != len(second):
        raise ValueError("Sequances must have the same length")

    for a, b in zip(first, second):
        if not has_same_time_axis((a, b)):
            return False
    return True


def restrict_time_domain_by_index(obj: AddaObjects, i0: int, i1_inclusive: int) -> AddaObjects:
    """Wrapper for restrict time_domain methods to work by index.

    Args:
        obj (AddaObjects): adda package object
        i0 (int): start index for the slice
        i1_inclusive (int): ende index for the slice

    Return (AddaObjects):
        new instance of object containing data sliced on time-axis
    """
    time_axis = get_time_axis(obj)
    tmin = time_axis[i0]
    if i1_inclusive < 0:
        raise IndexError("'i1_inclusive' index must be >= 0")
    if i1_inclusive >= time_axis.numel():
        raise IndexError("'i1_inclusive' index is out of bounds")
    tmax = time_axis[i1_inclusive]
    return obj.restrict_time_domain(tmin, tmax)


def wrap_into_list(obj: Union[AddaObjects, list[AddaObjects]]):
    """Pack object into list.

    Args:
        obj (AddaObjects): adda package objects

    Return (List[AddaObject])
    """
    if isinstance(obj, State):
        return [object]
    return obj


def split_state_object(state: State) -> list[State]:
    """Split state object over batch dimenstion.

    Args:
        state (State): state object from adda package

    Return (List[State]):
        list of state objects with batch dimension of one
    """
    batch_size = state.fields.shape[0]
    if batch_size == 1:
        return wrap_into_list(split_state_object)
    list_of_states = [State(x=state.fields[None, i, ...], time_axis=state.time_axis) for i in range(batch_size)]
    return list_of_states


def stack_state_objects_with_dummy_time_axis(states: Sequence[State]) -> State:
    """Stack state objects in batch dimension.

    Creates a new State object by concatenating tensor_dicts tensors
    Takes time-axis from the first state in provided sequence

    Args:
        states (List[State]): list of State objects

    Returns (State):
        State object with concatenated items in batch dimension
    """
    if len(states) == 1:
        return states[0]

    batch_of_values = tensordict.cat([el.fields for el in states], dim=0)
    dummy_time_axis = states[0].time_axis
    return State(x=batch_of_values, time_axis=dummy_time_axis)


def stack_adda_objects(sequence_of_objects: Sequence[AddaObjects]):
    """Stack adda objects in batch dimension.

    Args:
        sequence_of_objects (Sequence[AddaObjects]): sequence of adda package objects

    Returns (AddaObjects):
        new instance of object containing data stacked in batch dimension
    """
    _example = sequence_of_objects[0]
    if isinstance(_example, State):
        return stack_state_objects_with_dummy_time_axis(sequence_of_objects)
    if isinstance(_example, MaskedStateObservationSet):
        return MaskedStateObservationSet(
            state=stack_state_objects_with_dummy_time_axis([o.state for o in sequence_of_objects]),
            mask=stack_state_objects_with_dummy_time_axis([o.mask for o in sequence_of_objects]),
        )
    if isinstance(_example, MaskedIidGaussianObsOp):
        return MaskedIidGaussianObsOp(
            mask=stack_state_objects_with_dummy_time_axis([o.mask for o in sequence_of_objects]),
            sigma=stack_state_objects_with_dummy_time_axis([o.sigma for o in sequence_of_objects]),
        )
    if len(sequence_of_objects) == 1:
        return _example
    raise NotImplementedError


def split_adda_object_over_batch(adda_object: Sequence[AddaObjects]) -> list[AddaObjects]:
    """Split adda objects over batch dimension.

    Args:
        objects (Sequence[AddaObjects]): sequence of adda package objects

    Return (List[AddaObjects]):
        list of adda objects with batch dimension of one
    """
    if isinstance(adda_object, State):
        return split_state_object(adda_object)
    if isinstance(adda_object, MaskedStateObservationSet):
        return [
            MaskedStateObservationSet(state, mask)
            for state, mask in zip(split_state_object(adda_object.state), split_state_object(adda_object.mask))
        ]
    if isinstance(adda_object, MaskedIidGaussianObsOp):
        return [
            MaskedIidGaussianObsOp(mask, sigma)
            for mask, sigma in zip(split_state_object(adda_object.mask), split_state_object(adda_object.sigma))
        ]
    raise NotImplementedError
