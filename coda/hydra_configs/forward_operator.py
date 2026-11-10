"""Hydra configs for forward operators.

Follow naming covention by keeping the same name for the config class as the class itself.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class L96ForwardOperator:
    """Forward operator for Lorenz 96 dynamics."""

    _target_: str = "coda.forward_operator.lorenz96.L96ForwardOperator"
    _recursive_: bool = False
    forcing: float = 8.0
    learn_parameters: bool = False
    parametrization_network: Any = None


@dataclass
class GOTMNPZDForwardOperator:
    """Forward operator for GOTM with 4 tracers NPZD model."""

    _target_: str = "coda.forward_operator.gotm_npzd.GOTMNPZDForwardOperator"
    _recursive_: bool = False
    path_fabm_file: Any = None
    path_gotm_file: Any = None
    repair_state: bool = True
    device: str = "cpu"
    learn_parameters: bool = False


@dataclass
class GOTMNPZDNNForwardOperator:
    """GOTM transport with NPZD tendencies from a neural network."""

    _target_: str = "coda.forward_operator.gotm_npzd_nn.GOTMNPZDNNForwardOperator"
    _recursive_: bool = False
    path_fabm_file: Any = None
    path_gotm_file: Any = None
    repair_state: bool = True
    device: str = "cpu"
    parametrization_network: Any = None
    tracer_keys: Any = None
    inputs: Any = None
    field_scale: Any = None
    learn_parameters: bool = False


@dataclass
class GOTMNPZDResidualForwardOperator:
    """GOTM transport with the analytical NPZD reaction plus a network correction."""

    _target_: str = "coda.forward_operator.gotm_npzd_nn.GOTMNPZDResidualForwardOperator"
    _recursive_: bool = False
    path_fabm_file: Any = None
    path_gotm_file: Any = None
    repair_state: bool = True
    device: str = "cpu"
    parametrization_network: Any = None
    tracer_keys: Any = None
    inputs: Any = None
    field_scale: Any = None
    learn_parameters: bool = False
    freeze_parameters: bool = False
