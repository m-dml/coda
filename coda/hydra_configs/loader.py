"""Hydra configs for data loaders.

Follow naming covention by keeping the same name for the config class as the class itself.
"""
from dataclasses import dataclass
from typing import Any

from hydra.conf import MISSING


@dataclass
class StrongConstraintStrategy:
    """Hydra config for strong constraint sampling strategy."""

    _target_: str = "adda.data.dataset.StrongConstraintStrategy"
    a: int = MISSING
    b: int = MISSING
    r: int = MISSING
    s: int = MISSING


@dataclass
class WeakConstraintStrategy:
    """Hydra config for weak constraint sampling strategy."""

    _target_: str = "adda.data.dataset.WeakConstraintStrategy"
    a1: int = MISSING
    a2: int = MISSING
    b1: int = MISSING
    b2: int = MISSING
    w: int = MISSING
    r: int = MISSING
    s: int = MISSING
    alpha: float = 1.0


@dataclass
class Lorenz96DataLoader:
    """Data loader for Lorenz 96 dynamics."""

    _target_: str = "coda.data.loader.Lorenz96DataLoader"
    _recursive_: bool = False
    path: str = MISSING
    noise_amplitude: float = 1.0
    observation_probability: float = 0.5
    train_valid_split: float = 0.8
    shuffle_train: bool = True
    shuffle_valid: bool = False
    batch_size: int = 1
    drop_last_batch: bool = False
    num_workers: int = 0
    pin_memory: bool = False


@dataclass
class GOTMNPZDDataLoader:
    """Data loader for GOTM 4 tracers NPZD model."""

    _target_: str = "coda.data.loader.GOTMNPZDDataLoader"
    _recursive_: bool = False
    path_output_file: str = MISSING
    observed_var_names: Any = MISSING
    obervation_time: Any = MISSING
    obs_scale_factor: Any = MISSING
    dynamic_input_names: Any = MISSING
    train_start_date: str = MISSING
    train_end_date: str = MISSING
    test_start_date: str = MISSING
    test_end_date: str = MISSING
    train_valid_split: float = 0.8
    shuffle_train: bool = True
    shuffle_valid: bool = False
    shuffle_test: bool = False
    batch_size: int = 1
    batch_size_test: Any = "same"
    drop_last_batch: bool = False
    num_workers: int = 0
    pin_memory: bool = False
