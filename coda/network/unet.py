from collections.abc import Callable

import torch
import torch.nn as nn


class ConvStack(nn.Module):
    def __init__(
        self,
        channels: list[int],
        conv: Callable,
        norm: Callable | None,
        activation: Callable,
        dropout: Callable | None = None,
    ):
        super().__init__()
        layers = [conv(in_channels=channels[0], out_channels=channels[1])]
        for cin, cout in zip(channels[1:-1], channels[2:]):
            if norm is not None:
                layers.append(norm(num_features=cin))
            layers.append(activation())
            if dropout is not None:
                layers.append(dropout())
            layers.append(conv(in_channels=cin, out_channels=cout))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class EncoderConvBlock(nn.Module):
    def __init__(
        self,
        channels: list[int],
        conv: Callable,
        norm: Callable | None,
        activation: Callable,
        dropout: Callable | None,
        pooling: Callable | None,
    ):
        super().__init__()
        self.body = ConvStack(channels, conv, norm, activation, dropout)
        self.pooling = None if pooling is None else pooling()
        if self.pooling is not None and not isinstance(self.pooling.kernel_size, int):
            self.pooling.kernel_size = tuple(self.pooling.kernel_size)
            self.pooling.stride = tuple(self.pooling.stride)
        self.skip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.body(x)
        self.skip = x
        return self.pooling(x) if self.pooling is not None else x


class DecoderConvBlock(nn.Module):
    def __init__(
        self,
        channels: list[int],
        conv: Callable,
        norm: Callable | None,
        activation: Callable,
        dropout: Callable | None,
        upscale: Callable | None,
    ):
        super().__init__()
        if upscale is None:
            self.upscale = None
        else:
            width = channels[0] // 2
            self.upscale = upscale(in_channels=width, out_channels=width)
        self.body = ConvStack(channels, conv, norm, activation, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if self.upscale is not None:
            output_size = (x.shape[0], self.upscale.out_channels, *skip.shape[2:])
            x = self.upscale(x, output_size=output_size)
            x = torch.cat((x, skip), dim=1)
        return self.body(x)


class DeterministicHead(nn.Module):
    def __init__(self, convolution: nn.Module):
        super().__init__()
        self.convolution = convolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convolution(x)


class StochasticHead(nn.Module):
    def __init__(self, mean: nn.Module, log_std: nn.Module):
        super().__init__()
        self.mean = mean
        self.log_std = log_std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mean(x), self.log_std(x).clamp(-10, 10)


class GlobalPool(nn.Module):
    """Drop one axis by a max, a mean, or the center index."""

    def __init__(self, reduction: str = "max", dim: int = -2):
        super().__init__()
        if reduction not in {"max", "mean", "center"}:
            raise ValueError(f"reduction must be 'max', 'mean', or 'center', got {reduction!r}.")
        self.reduction = reduction
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.reduction == "max":
            return torch.amax(x, dim=self.dim)
        if self.reduction == "mean":
            return torch.mean(x, dim=self.dim)
        return x.select(self.dim, x.shape[self.dim] // 2)


class Unet(nn.Module):
    def __init__(
        self,
        encoder_channels: list[list[int]],
        decoder_channels: list[list[int]],
        conv_encoder: Callable,
        norm_encoder: Callable | None,
        activation_encoder: Callable,
        dropout_encoder: Callable | None,
        pooling: Callable | None,
        conv_decoder: Callable,
        norm_decoder: Callable | None,
        activation_decoder: Callable,
        dropout_decoder: Callable | None,
        upscale: Callable | None,
        head: nn.Module,
        skip_connection: nn.Module | None = None,
    ):
        super().__init__()
        if len(encoder_channels) != len(decoder_channels):
            raise ValueError("Encoder and decoder must have the same number of levels.")
        last = len(encoder_channels) - 1
        self.encoder = nn.ModuleList(
            EncoderConvBlock(
                channels,
                conv_encoder,
                norm_encoder,
                activation_encoder,
                dropout_encoder,
                None if i == last else pooling,
            )
            for i, channels in enumerate(encoder_channels)
        )
        self.decoder = nn.ModuleList(
            DecoderConvBlock(
                channels,
                conv_decoder,
                norm_decoder,
                activation_decoder,
                dropout_decoder,
                None if i == 0 else upscale,
            )
            for i, channels in enumerate(decoder_channels)
        )
        self.head = head
        self.skip_connection = skip_connection

    def _skip(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.skip_connection is None else self.skip_connection(x)

    def forward(self, x: torch.Tensor):
        for block in self.encoder:
            x = block(x)
        x = self._skip(x)
        x = self.decoder[0](x)
        for i, block in enumerate(self.decoder[1:], start=1):
            skip = self._skip(self.encoder[len(self.decoder) - 1 - i].skip)
            x = block(x, skip)
        return self.head(x)
