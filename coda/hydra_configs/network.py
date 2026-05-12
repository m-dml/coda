"""Hydra configs for networks.

Follow naming covention by keeping the same name for the config class as the class itself.
"""
from dataclasses import dataclass
from typing import Any

from hydra.conf import MISSING


@dataclass
class FullyConvolutionalNetwork:
    """Hydra config for Fully Convolutional Network."""

    _target_: str = "coda.network.fully_convolutional.FullyConvolutionalNetwork"
    _recursive_: bool = False
    layers: Any = MISSING
    convolution: Any = MISSING
    activation: Any = MISSING
    batch_norm: Any = None
    dropout: Any = None


@dataclass
class GlobalMaxPool:
    """Hydra config for global max pooling layer."""

    _target_: str = "coda.network.unet.GlobalMaxPool"
    dim: Any = -1


@dataclass
class GlobalAvgPool:
    """Hydra config for global avg pooling layer."""

    _target_: str = "coda.network.unet.GlobalAvgPool"
    dim: Any = -1


@dataclass
class ConvolutionalEncodingBlock:
    """Hydra config for convolutional encoding block of UNet."""

    _target_: str = "coda.network.unet.ConvolutionalEncodingBlock"
    _recursive_: bool = False
    convolution: Any = None
    activation: Any = None
    layers: Any = None
    pooling: Any = None
    batch_norm: Any = None
    dropout: Any = None


@dataclass
class ConvolutionalDecodingBlock:
    """Hydra config for convolutional decoding block of UNet."""

    _target_: str = "coda.network.unet.ConvolutionalDecodingBlock"
    _recursive_: bool = False
    convolution: Any = None
    activation: Any = None
    layers: Any = None
    upscale: Any = None
    batch_norm: Any = None
    dropout: Any = None


@dataclass
class ConvolutionalEncoder:
    """Hydra config for convolutional encoder of UNet."""

    _target_: str = "coda.network.unet.encoder_builder"
    _recursive_: bool = False
    levels: Any = None
    block: Any = None


@dataclass
class ConvolutionalDecoder:
    """Hydra config for convolutional decoder of UNet."""

    _target_: str = "coda.network.unet.decoder_builder"
    _recursive_: bool = False
    levels: Any = None
    block: Any = None


@dataclass
class Unet:
    """Hydra config for UNet."""

    _target_: str = "coda.network.unet.Unet"
    _recursive_: bool = False
    encoder: Any = None
    decoder: Any = None
    output_convolution: Any = None
    global_pool: Any = None
