"""Console helpers for a composed Hydra config."""

import pytorch_lightning.utilities
import rich.syntax
import rich.tree
from omegaconf import DictConfig, OmegaConf


@pytorch_lightning.utilities.rank_zero_only
def print_config(config: DictConfig, resolve: bool = True) -> None:
    """Print a DictConfig as a Rich tree.

    Args:
        config (DictConfig): configuration composed by Hydra.
        resolve (bool, optional): whether to resolve interpolations. Defaults to True.
    """
    style = "dim"
    tree = rich.tree.Tree(":gear: CONFIG", style=style, guide_style=style)

    for field in config.keys():
        branch = tree.add(field, style=style, guide_style=style)
        config_section = config.get(field)
        branch_content = str(config_section)
        if isinstance(config_section, DictConfig):
            branch_content = OmegaConf.to_yaml(config_section, resolve=resolve)
        branch.add(rich.syntax.Syntax(branch_content, "yaml"))

    rich.print(tree)
