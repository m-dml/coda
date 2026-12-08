"""Hydra configs for networks.

Follow naming covention by keeping the same name for the config class as the class itself.
"""

from dataclasses import dataclass
from typing import Any

from hydra.conf import MISSING


@dataclass
class ParametrizationNetwork:
    """Architecture for a tendency correction, plus the fields a column model reads."""

    tracer_keys: Any = None
    inputs: Any = None
    network: Any = MISSING


@dataclass
class ConvStack:
    """Hydra config for a convolution sequence."""

    _target_: str = "coda.network.unet.ConvStack"
    channels: Any = MISSING
    conv: Any = MISSING
    norm: Any = None
    activation: Any = MISSING
    dropout: Any = None


@dataclass
class GlobalPool:
    """Hydra config for dropping one axis by a max, a mean, or the center index."""

    _target_: str = "coda.network.unet.GlobalPool"
    reduction: str = "max"
    dim: int = -2


@dataclass
class DeterministicHead:
    """Hydra config for the deterministic UNet head."""

    _target_: str = "coda.network.unet.DeterministicHead"
    convolution: Any = MISSING


@dataclass
class StochasticHead:
    """Hydra config for a head that returns a mean and a log standard deviation."""

    _target_: str = "coda.network.unet.StochasticHead"
    mean: Any = MISSING
    log_std: Any = MISSING


@dataclass
class Unet:
    """Hydra config for UNet."""

    _target_: str = "coda.network.unet.Unet"
    encoder_channels: Any = MISSING
    decoder_channels: Any = MISSING
    conv_encoder: Any = MISSING
    norm_encoder: Any = None
    activation_encoder: Any = MISSING
    dropout_encoder: Any = None
    pooling: Any = None
    conv_decoder: Any = MISSING
    norm_decoder: Any = None
    activation_decoder: Any = MISSING
    dropout_decoder: Any = None
    upscale: Any = None
    head: Any = MISSING
    skip_connection: Any = None
