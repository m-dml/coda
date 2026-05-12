"""This module contains implementation of fully convolutional network.

We use factory pattern to instantiate different part of the network. Implementation is made to be best used with
hydra structured configs. Howrvery you can use it outside of hydra.

Example how to instantiate FullyConvolutionalNetwork without hydra configs:
```python
    import torch
    from functools import partial
    from coda.network.fully_convolutional import FullyConvolutionalNetwork

    # define factories for convolutions, activation functions, batch norm and dropout layers
    conv_factory = partial(torch.nn.Conv1d, padding_mode="circular", kernel_size=3, stride=1, padding=1)
    activation_factory = partial(torch.nn.ReLU)
    batch_norm_factory = partial(torch.nn.BatchNorm1d)
    dropout_factory = partial(torch.nn.Dropout, p=0.1)

    # instantiate FullyConvolutionalNetwork
    net = FullyConvolutionalNetwork(
        layers=[4, 8, 16],
        convolution=conv_factory,
        activation=activation_factory,
        batch_norm=batch_norm_factory,
        dropout=dropout_factory,
    )
```
"""
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig

from coda.network.base import get_factory


class FullyConvolutionalNetwork(nn.Module):
    """This class can be used to instantiate convolutional network with different types of convolutions, activation
    functions, batch norm and dropout layers.

    Args:
        layers (List[int]): channel numbers of convolutional layers
        convolution (Union[Callable, DictConfig]): convolutional layer factory
        activation (Union[Callable, DictConfig]): activation function factory
        batch_norm (Union[Callable, DictConfig]): batch norm factory
        dropout (Union[Callable, DictConfig]): dropout factory
    """

    def __init__(
        self,
        layers: list[int],
        convolution: Union[Callable, DictConfig],
        activation: Union[Callable, DictConfig],
        batch_norm: Optional[Union[Callable, DictConfig]] = None,
        dropout: Optional[Union[Callable, DictConfig]] = None,
    ):
        super().__init__()
        self.layers = layers
        self.conv_factory = get_factory(convolution)
        self.activation_factory = get_factory(activation)
        if batch_norm:
            self.batch_norm_factory = get_factory(batch_norm)
        if dropout:
            self.dropout_factory = get_factory(dropout)
        self.__setup_model()

    def __setup_model(self):
        use_batch_norm = True if hasattr(self, "batch_norm_factory") else False
        use_dropout = True if hasattr(self, "dropout_factory") else False

        model = [self.conv_factory(in_channels=self.layers[0], out_channels=self.layers[1])]
        for i in range(1, len(self.layers) - 1):
            if use_batch_norm:
                model.append(self.batch_norm_factory(num_features=self.layers[i]))
            model.append(self.activation_factory())
            if use_dropout:
                model.append(self.dropout_factory())
            model.append(self.conv_factory(in_channels=self.layers[i], out_channels=self.layers[i + 1]))
        self.model = nn.Sequential(*model)

    def forward(self, x: torch.Tensor):
        return self.model.forward(x)
