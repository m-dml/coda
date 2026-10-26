"""Hydra configs for lightning modules.

Follow naming covention by keeping the same name for the config class as the class itself.
"""

from dataclasses import dataclass
from typing import Any

from hydra.conf import MISSING


@dataclass
class MaskedObservationsDAModel:
    """Lightning module for CODA."""

    _target_: str = "coda.lightning_module.data_assimilation.DataAssimilationModel"
    _recursive_: bool = False
    optimizer: Any = MISSING
    feature_builder: Any = MISSING
    network: Any = MISSING
    alpha: float = 1.0
    model_error_std: float = 0.1
    field_scale: Any = None
    log_parameter_error: bool = False
    sample_initial_conditions: bool = True
    stochastic_loss: str | None = None
