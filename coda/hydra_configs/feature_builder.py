"""Hydra configs for feature builders.

Follow naming covention by keeping the same name for the config class as the class itself.
"""

from dataclasses import dataclass
from typing import Any

from hydra.conf import MISSING


@dataclass
class MaskedObservationsFeatureBuilder:
    """Feature builder for masked observation sets."""

    _target_: str = "coda.data.feature_builder.MaskedObservationsFeatureBuilder"
    _recursive_: bool = False
    window: Any = MISSING
    field_order: Any = None
    add_relative_time: bool = True
    add_time_x_values: bool = True
    fill_nan: float = 0.0
    flatten_spatial: bool = False
    field_scale: Any = None


@dataclass
class GOTMNPZDFeatureBuilder(MaskedObservationsFeatureBuilder):
    """Observation features plus surface irradiance and diffusivity for the NPZD column."""

    _target_: str = "coda.data.feature_builder.GOTMNPZDFeatureBuilder"
    forcing_scale: Any = None
