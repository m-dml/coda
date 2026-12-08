"""This module contains registration of all structired hydra configs.

Installed PyTorch and Lightning classes are registered from their live signatures. ConfigStore is used to register all
structired hydra configs.
"""

from dataclasses import dataclass
from typing import Any

from hydra.conf import ConfigStore, MISSING
from omegaconf import OmegaConf

from coda.hydra_configs.feature_builder import GOTMNPZDFeatureBuilder, MaskedObservationsFeatureBuilder
from coda.hydra_configs.forward_operator import (
    GOTMNPZDForwardOperator,
    GOTMNPZDNNForwardOperator,
    GOTMNPZDResidualForwardOperator,
    L96ForwardOperator,
)
from coda.hydra_configs.lightning import MaskedObservationsDAModel
from coda.hydra_configs.loader import GOTMNPZDDataLoader, InferenceWindow, Lorenz96DataLoader, StrongWindow, WeakWindow
from coda.hydra_configs.network import DeterministicHead, GlobalPool, ParametrizationNetwork, StochasticHead, Unet
from coda.hydra_configs.zen_registry import register_installed_schemas


def _if_debug(debug: bool, text: str) -> str:
    """Return ``text`` only when ``debug`` is the boolean ``True``."""
    return text if debug is True else ""


def register_configs() -> None:
    """Register all structired hydra configs.

    Stores all structired hydra configs in a singelton ConfigStore instance. Structired configs are used to be able
    check that all passed configs are valid and have correct type.

    Import your structired config dataclass and register it here in the corresponding config group if you extend
    functionality of the package.
    """
    if not OmegaConf.has_resolver("if_debug"):
        OmegaConf.register_new_resolver("if_debug", _if_debug)

    cs = ConfigStore.instance()
    register_installed_schemas(cs)

    cs.store(name="strong_constraint_base", node=StrongWindow, group="window")
    cs.store(name="weak_constraint_base", node=WeakWindow, group="window")
    cs.store(name="inference_base", node=InferenceWindow, group="inference_window")

    # data loaders
    cs.store(name="l96_loader_base", node=Lorenz96DataLoader, group="loader")
    cs.store(name="gotm_npzd_base", node=GOTMNPZDDataLoader, group="loader")

    # feature builders
    cs.store(
        name="masked_observations_feature_builder_base",
        node=MaskedObservationsFeatureBuilder,
        group="feature_builder",
    )
    cs.store(
        name="gotm_npzd_feature_builder_base",
        node=GOTMNPZDFeatureBuilder,
        group="feature_builder",
    )

    # lightning loggers
    cs.store(name="wandb_logger_base", node=WandbLogger, group="lightning_logger")
    cs.store(name="tensorboard_logger_base", node=TensorBoardLogger, group="lightning_logger")

    # lightning modules
    cs.store(
        name="masked_observations_da_model_base",
        node=MaskedObservationsDAModel,
        group="lightning_module",
    )

    # forward operators
    forward_operator_group = "forward_operator"
    cs.store(
        name="l96_forward_operator_base",
        node=L96ForwardOperator,
        group=forward_operator_group,
    )
    cs.store(
        name="gotm_npzd_forward_operator_base",
        node=GOTMNPZDForwardOperator,
        group=forward_operator_group,
    )
    cs.store(
        name="gotm_npzd_nn_forward_operator_base",
        node=GOTMNPZDNNForwardOperator,
        group=forward_operator_group,
    )
    cs.store(
        name="gotm_npzd_residual_forward_operator_base",
        node=GOTMNPZDResidualForwardOperator,
        group=forward_operator_group,
    )

    cs.store(
        name="parametrization_network_base",
        node=ParametrizationNetwork,
        group="parametrization_network",
    )
    cs.store(name="checkpoint_base", node=Checkpoint, group="checkpoint")

    # assimilation network
    cs.store("unet_base", node=Unet, group="assimilation_network")
    cs.store(
        "global_pool_base",
        node=GlobalPool,
        group="assimilation_network/skip_connection",
    )
    cs.store(
        "deterministic_head_base",
        node=DeterministicHead,
        group="assimilation_network/head",
    )
    cs.store("stochastic_head_base", node=StochasticHead, group="assimilation_network/head")

    # register the base config class (this name has to be called in config.yaml):
    cs.store(name="base_config", node=Config)


@dataclass
class Checkpoint:
    """Where to read a training checkpoint, and which parts of it to keep.

    ``mode="resume"`` restores weights, the optimizer, the epoch, and callback state. ``mode="weights"`` copies the
    named submodules and starts the optimizer and epoch over. ``include`` names Lightning-module attributes such as
    ``network``, ``free_parameters``, and ``parametrization_network``. ``rename`` maps a checkpoint prefix onto a module
    prefix. ``allow_missing`` lists prefixes that may be absent from the checkpoint, such as a new head.
    """

    path: str | None = None
    mode: str = "resume"
    include: Any = None
    reset_early_stopping: bool = False
    rename: Any = None
    allow_missing: Any = None


@dataclass
class Config:
    """Base config class for all structired hydra configs.

    This class is used as a root config class for all experiments. Add configuration parametrer here, whenever you add
    new parameter in root config.
    """

    output_dir_base_path: str = MISSING
    print_config: bool = True
    random_seed: int = 101
    debug: bool = False
    run_folder: str = ""

    window: Any = MISSING
    inference_window: Any = MISSING
    loader: Any = MISSING
    assimilation_network: Any = MISSING
    trainer: Any = MISSING
    optimizer: Any = MISSING
    feature_builder: Any = MISSING
    lightning_module: Any = MISSING
    forward_operator: Any = MISSING
    parametrization_network: Any = None
    lightning_logger: Any = MISSING
    checkpoint: Any = MISSING


@dataclass
class WandbLogger:
    """Wandb logger for lightning."""

    _target_: str = "pytorch_lightning.loggers.WandbLogger"
    _recursive_: bool = False
    name: Any = None
    save_dir: str = "."
    version: Any = None
    offline: bool = True
    id: Any = None
    project: Any = None
    log_model: bool = False
    experiment: Any = None
    prefix: str = ""
    checkpoint_name: Any = None


@dataclass
class TensorBoardLogger:
    """TensorBoard logger for lightning."""

    _target_: str = "pytorch_lightning.loggers.TensorBoardLogger"
    _recursive_: bool = False
    save_dir: str = "."
    name: Any = None
    version: str = ""
    log_graph: bool = False
    prefix: str = ""
    default_hp_metric: bool = False
