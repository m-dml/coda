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


@hydra.main(config_path="conf", config_name="config.yaml", version_base="1.2")
def main(cfg: DictConfig):
    if cfg.print_config:
        mdml_logging.print_config(cfg, resolve=True)

    console_logger = mdml_logging.get_logger(__name__)
    console_logger.info(f"Hydra version: {hydra.__version__}")

    console_logger.info(f"Applying random seed: {cfg.random_seed}")
    torch.random.manual_seed(cfg.random_seed)
    pl.seed_everything(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    try:
        strategy = hydra.utils.instantiate(cfg.sampling_strategy)
        loader = hydra.utils.instantiate(cfg.loader)
        loader.set_sampling_strategy(strategy)
        loader.setup()

        feature_builder = hydra.utils.instantiate(cfg.feature_builder)
        net = hydra.utils.instantiate(cfg.assimilation_network)

        forward_operator = hydra.utils.instantiate(cfg.forward_operator)
        lightning_module = hydra.utils.instantiate(
            cfg.lightning_module,
            forward_operator=forward_operator,
            optimizer=cfg.optimizer,
            feature_builder=feature_builder,
            network=net,
        )
        lightning_logger = hydra.utils.instantiate(cfg.lightning_logger)
        trainer = hydra.utils.instantiate(
            cfg.trainer, logger=lightning_logger, gradient_clip_val=0.5, gradient_clip_algorithm="value"
        )
        trainer.fit(model=lightning_module, datamodule=loader)

    except Exception as exception:
        console_logger.exception(f"Error occurred during main(): {exception}.")
        print("Error!", exception)
        raise exception


if __name__ == "__main__":
    main()
