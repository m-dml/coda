"""This module contains implementation of UNet network that supports assimetric encoder and decoder.

We use factory pattern to instantiate different part of the network. Implementation is made to be best used with
hydra structured configs. Howrvery you can use it outside of hydra.

Example how to instantiate UNet without hydra configs:
```python
    import torch
    from functools import partial
    from coda.network.unet import ConvolutionalEncodingBlock, ConvolutionalDecodingBlock, GlobalMaxPool, Unet

    # define factories for convolutions, pooling, upscale and output convolution layers
    conv_2d_factory = partial(torch.nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="circular")
    conv_1d_factory = partial(torch.nn.Conv1d, kernel_size=3, stride=1, padding=1, padding_mode="circular")
    pooling_factory = partial(torch.nn.MaxPool2d, kernel_size=2, stride=2, padding=0)
    conv_transpose_factory = partial(torch.nn.ConvTranspose1d, kernel_size=2, stride=2, padding=0)
    conv_output_factory = partial(
        torch.nn.Conv1d,
        kernel_size=3,
        stride=1,
        padding=1,
        padding_mode="circular",
        in_channels=32,
        out_channels=1,
    )
    global_pool_factory = partial(GlobalMaxPool, dim=-2)
    # define factories for encoder and decoder blocks by providing your factories
    encoder_block_factory = partial(
        ConvolutionalEncodingBlock,
        convolution=conv_2d_factory,
        activation=torch.nn.ReLU,
        pooling=pooling_factory,
    )
    decoder_block_factory = partial(
        ConvolutionalDecodingBlock,
        convolution=conv_1d_factory,
        activation=torch.nn.ReLU,
        upscale=conv_transpose_factory,
    )
    # define factories for encoder and decoder builders
    encoder_factory = partial(
        encoder_builder,
        levels=[
            [4, 32, 32],
            [32, 64, 64],
            [64, 128, 128],
        ],
        block=encoder_block_factory,
    )
    decoder_factory = partial(
        decoder_builder,
        levels=[
            [128, 128, 64],
            [128, 64, 32],
            [64, 32, 32],
        ],
        block=decoder_block_factory,
    )
    # instantiate UNet
    net = Unet(
        encoder=encoder_factory,
        decoder=decoder_factory,
        output_convolution=conv_output_factory,
        global_pool=global_pool_factory,
    )
```
"""
import inspect
from functools import partial
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig

from coda.network.base import get_factory, safe_call_factory
from coda.network.fully_convolutional import FullyConvolutionalNetwork


class ConvolutionalEncodingBlock(FullyConvolutionalNetwork):
    """Convolutional encoding block of UNet Block is a fully convolutional network with pooling layer if provided.

    Args:
        pooling (Optional[Union[Callable, DictConfig]]): pooling factory, if None, no pooling is used
        *args: positional arguments for FullyConvolutionalNetwork
        **kwargs: keyword arguments for FullyConvolutionalNetwork
    """

    def __init__(self, pooling: Optional[Union[Callable, DictConfig]] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pooling_cfg = pooling
        if self.pooling_cfg:
            factory = get_factory(self.pooling_cfg)
            self.pooling = safe_call_factory(factory)
        self.x_buffer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        self.x_buffer = x
        if self.pooling_cfg:
            x = self.pooling(x)
        return x


class ConvolutionalDecodingBlock(FullyConvolutionalNetwork):
    """Convolutional decoding block of UNet Block is a fully convolutional network with upscale layer if provided.

    Args:
        upscale (Optional[Union[Callable, DictConfig]]): upscale factory, if None, no upscale is used
        *args: positional arguments for FullyConvolutionalNetwork
        **kwargs: keyword arguments for FullyConvolutionalNetwork
    """

    def __init__(self, upscale: Optional[Union[Callable, DictConfig]] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.upscale_cfg = upscale
        if self.upscale_cfg and isinstance(self.upscale_cfg, DictConfig):
            # crutches to override in_channels and out_channels if they exist in config
            if hasattr(self.upscale_cfg, "in_channels"):
                self.upscale_cfg.in_channels = int(self.layers[0] / 2)
            if hasattr(self.upscale_cfg, "out_channels"):
                self.upscale_cfg.out_channels = int(self.layers[0] / 2)
        if self.upscale_cfg and isinstance(self.upscale_cfg, Callable):
            # same crutches but overriding in partial function
            signature = inspect.signature(self.upscale_cfg)
            if "in_channels" in signature.parameters:
                self.upscale_cfg = partial(self.upscale_cfg, in_channels=self.layers[0] / 2)
            if "out_channels" in signature.parameters:
                self.upscale_cfg = partial(self.upscale_cfg, out_channels=self.layers[0] / 2)
        if self.upscale_cfg:
            factory = get_factory(self.upscale_cfg)
            self.upscale = safe_call_factory(factory)

    def forward(self, x: torch.Tensor, x_buffer: torch.Tensor = None) -> torch.Tensor:
        if self.upscale_cfg:
            target_len = x_buffer.shape[-1]
            output_size = (x.shape[0], self.upscale.out_channels, target_len)
            x = self.upscale.forward(x, output_size=output_size)
            x = torch.concat((x, x_buffer), dim=1)
        x = super().forward(x)
        return x


class GlobalMaxPool(nn.Module):
    """Global max pooling layer.

    Global max pooling used to reduce temporal dimension of the input tensor.

    Args:
        dim (list[int]): dimensions to pool over
    """

    def __init__(self, dim: list[int]):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.amax(x, dim=self.dim)


class GlobalAvgPool(nn.Module):
    """Global avg pooling layer.

    Global avg pooling used to reduce temporal dimension of the input tensor.

    Args:
        dim (list[int]): dimensions to pool over
    """

    def __init__(self, dim: list[int]):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return torch.mean(x, dim=self.dim)


def encoder_builder(
    levels: list[list[int]],
    block: Union[Callable, DictConfig],
):
    """Encoder builder.

    This function creates a list of encoder blocks by instantiating each block with the provided factory.
    Last block does not have pooling layer.

    Args:
        levels (list[list[int]]): list of levels, each level is a list of layers
        block (Union[Callable, DictConfig]): block factory
    """
    block_factory = get_factory(block)
    blocks = nn.ModuleList()
    n_levels = len(levels)
    for level, level_layers in enumerate(levels):
        if level == n_levels - 1:
            block = block_factory(layers=level_layers, pooling=None)
        else:
            block = block_factory(layers=level_layers)
        blocks.append(block)
    return blocks


def decoder_builder(
    levels: list[list[int]],
    block: Union[Callable, DictConfig],
):
    """Decoder builder.

    This function creates a list of decoder blocks by instantiating each block with the provided factory.
    First block does not have upscale layer.

    Args:
        levels (list[list[int]]): list of levels, each level is a list of layers
        block (Union[Callable, DictConfig]): block factory
    """
    block_factory = get_factory(block)
    blocks = nn.ModuleList()
    for level, level_layers in enumerate(levels):
        if level == 0:
            block = block_factory(layers=level_layers, upscale=None)
        else:
            block = block_factory(layers=level_layers)
        blocks.append(block)
    return blocks


class Unet(nn.Module):
    """UNet network.

    Args:
        encoder (Union[Callable, DictConfig]): encoder builder function
        decoder (Union[Callable, DictConfig]): decoder builder function
        output_convolution (Union[Callable, DictConfig]): output convolution factory
        global_pool (Optional[Union[Callable, DictConfig]]): global pooling factory, if None, no global pooling is used
    """

    def __init__(
        self,
        encoder: Union[Callable, DictConfig],  # encoder builder function
        decoder: Union[Callable, DictConfig],  # decoder builder function
        output_convolution: Union[Callable, DictConfig],
        global_pool: Optional[Union[Callable, DictConfig]] = None,
    ):
        super().__init__()
        self.encoder = safe_call_factory(encoder)
        self.decoder = safe_call_factory(decoder)

        self.encoder_len = len(self.encoder)
        self.decoder_len = len(self.decoder)
        if self.encoder_len != self.decoder_len:
            raise ValueError(f"Decoder and Encoder length do not match: {self.encoder_len} != {self.decoder_len}")

        self.output_convolution = safe_call_factory(output_convolution)
        if global_pool:
            self.global_pool = safe_call_factory(global_pool)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.encoder:
            x = block.forward(x)
        if hasattr(self, "global_pool"):
            x = self.global_pool(x)
        x = self.decoder[0].forward(x)
        for i in range(1, self.decoder_len):
            j = self.decoder_len - 1 - i
            x_buffer = self.encoder[j].x_buffer
            if hasattr(self, "global_pool"):
                x_buffer = self.global_pool(x_buffer)
            x = self.decoder[i].forward(x, x_buffer)

        x = self.output_convolution.forward(x)
        return x
