"""Build a Lightning module and load a checkpoint as a full resume or as selected weights."""

from collections.abc import Mapping, Sequence
from typing import Any

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig


def build_module(
    cfg: DictConfig,
    field_scale: Mapping[str, float] | None,
    forcing_scale: Mapping[str, float] | None = None,
) -> pl.LightningModule:
    """Build the Lightning module for one experiment config.

    Args:
        cfg (DictConfig): experiment config, including a saved ``.hydra/config.yaml``.
        field_scale (Mapping[str, float] | None): per-tracer scale from the training simulation.
            ``None`` leaves features and predictions unscaled.
        forcing_scale (Mapping[str, float] | None): scales for forcing channels. Passed only to a feature builder
            that declares ``forcing_scale``.

    Returns:
        pl.LightningModule: module with freshly initialized weights.
    """
    builder_kwargs = {"field_scale": field_scale}
    if forcing_scale is not None and "forcing_scale" in cfg.feature_builder:
        builder_kwargs["forcing_scale"] = forcing_scale
    feature_builder = hydra.utils.instantiate(cfg.feature_builder, **builder_kwargs)
    net = hydra.utils.instantiate(cfg.assimilation_network)

    operator_kwargs = {}
    if cfg.get("parametrization_network") is not None:
        preset = cfg.parametrization_network
        operator_kwargs = {"parametrization_network": hydra.utils.instantiate(preset.network)}
        if preset.get("tracer_keys") is not None:
            operator_kwargs["tracer_keys"] = list(preset.tracer_keys)
            operator_kwargs["inputs"] = preset.inputs
            operator_kwargs["field_scale"] = field_scale
    if "device" in cfg.forward_operator and torch.cuda.is_available():
        cfg.forward_operator.device = "cuda"
    forward_operator = hydra.utils.instantiate(cfg.forward_operator, **operator_kwargs)
    return hydra.utils.instantiate(
        cfg.lightning_module,
        forward_operator=forward_operator,
        optimizer=cfg.optimizer,
        feature_builder=feature_builder,
        network=net,
        field_scale=field_scale,
    )


def resolve_checkpoint(module: torch.nn.Module, checkpoint: DictConfig) -> str | None:
    """Prepare ``module`` and return the path Lightning should resume from.

    Args:
        module (torch.nn.Module): model built for this run. Weights mode copies tensors into it.
        checkpoint (DictConfig): ``path``, ``mode``, ``include``, and ``reset_early_stopping``.

    Returns:
        str | None: checkpoint path for ``Trainer.fit``. ``None`` starts a new optimizer and epoch.
    """
    if not checkpoint.path:
        return None
    if checkpoint.mode == "resume":
        if checkpoint.include is not None:
            raise ValueError("checkpoint.include is only used when checkpoint.mode is weights.")
        if checkpoint.reset_early_stopping:
            return drop_early_stopping(checkpoint.path, "resume.ckpt")
        return checkpoint.path
    if checkpoint.mode == "weights":
        if checkpoint.reset_early_stopping:
            raise ValueError("checkpoint.reset_early_stopping is only used when checkpoint.mode is resume.")
        load_weights(module, checkpoint.path, _group_names(checkpoint.include))
        return None
    raise ValueError(f"Unknown checkpoint mode: {checkpoint.mode}")


def load_weights(module: torch.nn.Module, path: str, include: Sequence[str]) -> None:
    """Copy the named submodules from a Lightning checkpoint onto ``module``.

    Args:
        module (torch.nn.Module): destination module. Tensors outside ``include`` stay as they are.
        path (str): Lightning checkpoint file.
        include (Sequence[str]): module attribute names, matched as ``"{name}."`` prefixes.
    """
    source = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    prefixes = tuple(f"{name}." for name in include)
    selected = {key: value for key, value in source.items() if key.startswith(prefixes)}
    missing_groups = [name for name in include if not any(key.startswith(f"{name}.") for key in selected)]
    if missing_groups:
        raise ValueError(f"Checkpoint has no tensors for: {', '.join(missing_groups)}.")
    incompatible = module.load_state_dict(selected, strict=False)
    leaked = [key for key in incompatible.missing_keys if key.startswith(prefixes)]
    if leaked or incompatible.unexpected_keys:
        raise ValueError(
            "Checkpoint tensors do not match the module. "
            f"Missing: {leaked}. Unexpected: {list(incompatible.unexpected_keys)}."
        )


def drop_early_stopping(path: str, destination: str) -> str:
    """Write a copy of ``path`` whose early-stopping callback state has been removed.

    Lightning restores ``patience`` and ``wait_count`` onto an ``EarlyStopping`` callback with the same monitor.
    Removing that entry lets the callback keep the patience from the new config.

    Args:
        path (str): checkpoint to read. The file is left unchanged.
        destination (str): where to write the copy.

    Returns:
        str: ``destination``.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    callbacks: dict[Any, Any] = checkpoint.get("callbacks") or {}
    checkpoint["callbacks"] = {key: value for key, value in callbacks.items() if not _is_early_stopping(key)}
    torch.save(checkpoint, destination)
    return destination


def _group_names(include: Any) -> list[str]:
    if include is None:
        raise ValueError("checkpoint.include is required when checkpoint.mode is weights.")
    names = [include] if isinstance(include, str) else [str(name) for name in include]
    if not names or any(name == "" for name in names):
        raise ValueError("checkpoint.include must list module names such as network or free_parameters.")
    return names


def _is_early_stopping(key: Any) -> bool:
    if isinstance(key, type):
        return key.__name__ == "EarlyStopping"
    return str(key).startswith("EarlyStopping")
