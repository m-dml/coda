"""Script to train data assimilation networks.

How to run experiments: ```bash python main.py +experiment=deterministic/da_l96 ... ```
"""

import logging

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import torch.random
from omegaconf import DictConfig

from coda.hydra_configs.config import register_configs
from coda.utils.checkpoint import build_module, resolve_checkpoint
from coda.utils.logging import print_config

register_configs()


@hydra.main(config_path="conf", config_name="config.yaml", version_base="1.3")
def main(cfg: DictConfig):
    if cfg.print_config:
        print_config(cfg, resolve=True)

    console_logger = logging.getLogger(__name__)
    console_logger.info(f"Hydra version: {hydra.__version__}")

    console_logger.info(f"Applying random seed: {cfg.random_seed}")
    torch.random.manual_seed(cfg.random_seed)
    pl.seed_everything(cfg.random_seed)
    np.random.seed(cfg.random_seed)

    try:
        window = hydra.utils.instantiate(cfg.window)
        inference_window = hydra.utils.instantiate(cfg.inference_window)
        loader = hydra.utils.instantiate(cfg.loader, _partial_=True)(window=window, test_window=inference_window)
        loader.setup()

        lightning_module = build_module(cfg, loader.tracer_std(), loader.forcing_std())
        lightning_logger = hydra.utils.instantiate(cfg.lightning_logger)
        trainer = hydra.utils.instantiate(cfg.trainer, logger=lightning_logger)
        ckpt_path = resolve_checkpoint(lightning_module, cfg.checkpoint)
        if ckpt_path is not None:
            console_logger.info(f"Resuming from checkpoint: {ckpt_path}")
        elif cfg.checkpoint.path:
            console_logger.info(f"Loaded weights from checkpoint: {cfg.checkpoint.path}")
        trainer.fit(model=lightning_module, datamodule=loader, ckpt_path=ckpt_path)
    except Exception as e:
        console_logger.error(f"{e}")
        raise e


if __name__ == "__main__":
    main()
