"""This module contains helper functions for using factory pattern in network implementations."""
from typing import Any, Callable, Union

import hydra
from omegaconf import DictConfig


def get_factory(factory_input: Union[Callable, DictConfig]) -> Callable:
    """Safety check that provided factory is callable.

        In case factory input is DictConfig, factory callable is instantiated
        from hydra config

    Args:
        factory_input (Union[Callable, DictConfig]): user factory input

    Returns (Callable):
        callable factory that can be used to create objects
    """
    if isinstance(factory_input, DictConfig):
        return hydra.utils.instantiate(factory_input, _partial_=True)
    elif isinstance(factory_input, Callable):
        return factory_input
    else:
        raise TypeError("factory_input must be either a callable or a DictConfig")


def safe_call_factory(factory_input: Union[Callable, DictConfig]) -> Any:
    """Safety check that provided factory is callable.

    In case factory input is DictConfig, factory callable is instantiated
    from hydra config

    Args:
        factory_input (Union[Callable, DictConfig]): user factory input

    Returns (Any):
        result of the factory call
    """
    if isinstance(factory_input, DictConfig):
        return hydra.utils.call(factory_input)
    if isinstance(factory_input, Callable):
        return factory_input()
    raise TypeError("factory_input must be either a callable or a DictConfig")
