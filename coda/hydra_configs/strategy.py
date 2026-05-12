"""Hydra configs for sampling strategies.

Follow naming covention by keeping the same name for the config class as the class itself.
"""
from dataclasses import dataclass

from hydra.conf import MISSING


@dataclass
class StrongConstraintStrategy:
    """Hydra config for strong constraint sampling strategy."""

    _target_: str = "coda.data.sampling.StrongConstraintStrategy"
    a: int = MISSING
    b: int = MISSING
    r: int = MISSING
    s: int = MISSING


@dataclass
class WeakConstraintStrategy:
    """Hydra config for weak constraint sampling strategy."""

    _target_: str = "coda.data.sampling.WeakConstraintStrategy"
    a1: int = MISSING
    a2: int = MISSING
    b1: int = MISSING
    b2: int = MISSING
    w: int = MISSING
    r: int = MISSING
    s: int = MISSING
    alpha: float = 1.0
