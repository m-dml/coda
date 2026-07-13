"""This module contains registration of all structired hydra configs.

add_hydra_models_to_config_store is used to add various default hydra configs from mdml_tools package. ConfigStore is
used to register all structired hydra configs.
"""
from dataclasses import dataclass
from typing import Any

from hydra.conf import ConfigStore, MISSING
from mdml_tools.utils import add_hydra_models_to_config_store

from coda.hydra_configs.feature_builder import MaskedObservationsFeatureBuilder
from coda.hydra_configs.forward_operator import GOTMNPZDForwardOperator, L96ForwardOperator
from coda.hydra_configs.lightning import MaskedObservationsDAModel
from coda.hydra_configs.loader import GOTMNPZDDataLoader, Lorenz96DataLoader
from coda.hydra_configs.network import (
    ConvolutionalDecoder,
    ConvolutionalDecodingBlock,
    ConvolutionalEncoder,
    ConvolutionalEncodingBlock,
    GlobalAvgPool,
    GlobalMaxPool,
    Unet,
)
from coda.hydra_configs.strategy import StrongConstraintStrategy, WeakConstraintStrategy


def register_configs() -> None:
    """Register all structired hydra configs.

    Stores all structired hydra configs in a singelton ConfigStore instance. Structired configs are used to be able
    check that all passed configs are valid and have correct type.

    Import your structired config dataclass and register it here in the corresponding config group if you extend
    functionality of the package.
    """
    cs = ConfigStore.instance()
    # add hydra models from mdml_tools
    add_hydra_models_to_config_store(cs)

    # sampling strategy
    sampling_strategy_group = "sampling_strategy"
    cs.store(name="strong_constraint_base", node=StrongConstraintStrategy, group=sampling_strategy_group)
    cs.store(name="weak_constraint_base", node=WeakConstraintStrategy, group=sampling_strategy_group)

    # data loaders
    cs.store(name="l96_loader_base", node=Lorenz96DataLoader, group="loader")
    cs.store(name="gotm_npzd_base", node=GOTMNPZDDataLoader, group="loader")

    # feature builders
    cs.store(
        name="masked_observations_feature_builder_base", node=MaskedObservationsFeatureBuilder, group="feature_builder"
    )

    # lightning loggers
    cs.store(name="wandb_logger_base", node=WandbLogger, group="lightning_logger")
    cs.store(name="tensorboard_logger_base", node=TensorBoardLogger, group="lightning_logger")

    # lightning modules
    cs.store(name="masked_observations_da_model_base", node=MaskedObservationsDAModel, group="lightning_module")

    # forward operators
    forward_operator_group = "forward_operator"
    cs.store(name="l96_forward_operator_base", node=L96ForwardOperator, group=forward_operator_group)
    cs.store(name="gotm_npzd_forward_operator_base", node=GOTMNPZDForwardOperator, group=forward_operator_group)

    # assimilation network
    cs.store("unet_base", node=Unet, group="assimilation_network")
    cs.store("conv_encoder_base", node=ConvolutionalEncoder, group="assimilation_network/encoder")
    cs.store("conv_block_encoding_base", node=ConvolutionalEncodingBlock, group="assimilation_network/encoder/block")
    cs.store("conv_decoder_base", node=ConvolutionalDecoder, group="assimilation_network/decoder")
    cs.store("conv_block_decoding_base", node=ConvolutionalDecodingBlock, group="assimilation_network/decoder/block")
    cs.store("global_max_pool_base", node=GlobalMaxPool, group="assimilation_network/global_pool")
    cs.store("global_avg_pool_base", node=GlobalAvgPool, group="assimilation_network/global_pool")

    # register the base config class (this name has to be called in config.yaml):
    cs.store(name="base_config", node=Config)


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

    sampling_strategy: Any = MISSING
    loader: Any = MISSING
    assimilation_network: Any = MISSING
    trainer: Any = MISSING
    optimizer: Any = MISSING
    feature_builder: Any = MISSING
    lightning_module: Any = MISSING
    forward_operator: Any = MISSING
    lightning_logger: Any = MISSING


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
    version: Any = None
    log_graph: bool = False
    prefix: str = ""
    default_hp_metric: bool = False
