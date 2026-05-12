"""Hydra configs for feature builders.

Follow naming covention by keeping the same name for the config class as the class itself.
"""
from dataclasses import dataclass
from typing import Any


@dataclass
class FeatureBuilder:
    """Base config class for feature builders."""

    _target_: str = "coda.data.feature_builder.FeatureBuilder"


@dataclass
class MaskedObservationsFeatureBuilder:
    """Feature builder for masked observation sets."""

    _target_: str = "coda.data.feature_builder.MaskedObservationsFeatureBuilder"
    field_order: Any = None
    add_relative_time: bool = True
    add_time_x_values: bool = True
    fill_nan: float = 0.0
    flatten_spatial: bool = False
