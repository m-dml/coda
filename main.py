"""Script to train data assimilation networks.

How to run experiments: ```bash python main.py +experiment=data_assimilation ... ```
"""
import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import torch.random
from mdml_tools.utils import logging as mdml_logging
from omegaconf import DictConfig

from coda.hydra_configs.config import register_configs

register_configs()


@hydra.main(config_path="conf", config_name="config.yaml")
def main(cfg: DictConfig):
    if cfg.print_config:
        mdml_logging.print_config(cfg, resolve=True)

    console_logger = mdml_logging.get_logger(__name__)
    console_logger.info(f"Hydra version: {hydra.__version__}")

    console_logger.info(f"Applying random seed: {cfg.random_seed}")
    torch.random.manual_seed(cfg.random_seed)
    pl.seed_everything(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    window = hydra.utils.instantiate(cfg.window)
    test_window = hydra.utils.instantiate(cfg.test_window)
    loader = hydra.utils.instantiate(cfg.loader, _partial_=True)(window=window, test_window=test_window)
    loader.setup()

    field_scale = loader.tracer_std()
    feature_builder = hydra.utils.instantiate(cfg.feature_builder, field_scale=field_scale)
    net = hydra.utils.instantiate(cfg.assimilation_network)

    forward_operator = hydra.utils.instantiate(cfg.forward_operator)
    lightning_module = hydra.utils.instantiate(
        cfg.lightning_module,
        forward_operator=forward_operator,
        optimizer=cfg.optimizer,
        feature_builder=feature_builder,
        network=net,
        field_scale=field_scale,
    )
    lightning_logger = hydra.utils.instantiate(cfg.lightning_logger)
    trainer = hydra.utils.instantiate(
        cfg.trainer, logger=lightning_logger, gradient_clip_val=0.5, gradient_clip_algorithm="value"
    )
    trainer.fit(model=lightning_module, datamodule=loader)


if __name__ == "__main__":
    main()
