"""Hydra configs for lightning modules.

Follow naming covention by keeping the same name for the config class as the class itself.
"""
from dataclasses import dataclass
from typing import Any

from hydra.conf import MISSING


@dataclass
class MaskedObservationsDAModel:
    """Lightning module for CODA."""

    _target_: str = "coda.modules.lightning.MaskedObservationsDAModel"
    _recursive_: bool = False
    optimizer: Any = MISSING
    feature_builder: Any = MISSING
    network: Any = MISSING
