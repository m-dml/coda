"""Browse Hydra runs from a notebook: filter configs, load checkpoints, plot curves.

A run is a directory that contains ``.hydra/config.yaml``. Runs that resume from one another share a ``chain_id``.
``glue`` joins a chain on the training step and drops the unsaved tail of each earlier part.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from omegaconf import OmegaConf
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

_SCALAR_COLUMNS = ["step", "tag", "value", "run"]


class Experiment:
    """One Hydra run directory.

    Args:
        path: Directory that contains ``.hydra/config.yaml``.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        config_path = self.path / ".hydra" / "config.yaml"
        self.config = OmegaConf.load(config_path) if config_path.exists() else None
        self._scalars: pd.DataFrame | None = None
        self._scalar_keys: list[str] | None = None

    def __repr__(self) -> str:
        return f"Experiment(path={self.path})"

    @property
    def checkpoint_names(self) -> list[str]:
        """Checkpoint filenames, with ``last.ckpt`` first when it exists."""
        directory = self.path / "checkpoints"
        if not directory.is_dir():
            return []
        names = sorted(path.name for path in directory.glob("*.ckpt"))
        if "last.ckpt" in names:
            names.remove("last.ckpt")
            names.insert(0, "last.ckpt")
        return names

    @property
    def scalar_keys(self) -> list[str]:
        """TensorBoard tags written by this run.

        Values stay unloaded.
        """
        if self._scalar_keys is None:
            self._scalar_keys = sorted(self._accumulator_tags())
        return self._scalar_keys

    def resume_target(self) -> Path | None:
        """Checkpoint file this run resumes from, when ``checkpoint.mode`` is ``resume``."""
        checkpoint = None if self.config is None else self.config.get("checkpoint")
        if checkpoint is None or not checkpoint.get("path"):
            return None
        if (checkpoint.get("mode") or "resume") != "resume":
            return None
        return Path(str(checkpoint.path))

    def _checkpoint_path(self, name: str = "last") -> Path:
        filename = name if name.endswith(".ckpt") else f"{name}.ckpt"
        path = self.path / "checkpoints" / filename
        if not path.is_file():
            known = ", ".join(self.checkpoint_names) or "none"
            raise FileNotFoundError(f"No checkpoint {filename} in {self.path}. Known checkpoints: {known}.")
        return path

    def load_checkpoint(self, name: str = "last") -> dict[str, Any]:
        """Load a Lightning checkpoint.

        Args:
            name: ``last``, or a filename from ``checkpoint_names``.

        Returns:
            dict: checkpoint mapping, including ``state_dict`` and ``global_step``.
        """
        return torch.load(self._checkpoint_path(name), map_location="cpu", weights_only=False)

    def load_assimilator(
        self,
        name: str = "last",
        *,
        field_scale: Mapping[str, float] | None = None,
        forcing_scale: Mapping[str, float] | None = None,
        field_order: Sequence[str] | None = None,
        device: str | torch.device = "cpu",
    ):
        """Load an :class:`~coda.assimilation.Assimilator` for one checkpoint of this run."""
        from coda.assimilation import Assimilator

        return Assimilator.load(
            self._checkpoint_path(name),
            config_path=self.path / ".hydra" / "config.yaml",
            field_scale=field_scale,
            forcing_scale=forcing_scale,
            field_order=field_order,
            device=device,
        )

    def load_forward_operator(
        self,
        name: str = "last",
        *,
        field_scale: Mapping[str, float] | None = None,
        device: str | torch.device = "cpu",
        **operator_overrides: Any,
    ):
        """Load the configured :class:`~coda.forward_operator.base.ForwardOperator` for one checkpoint of this run."""
        from coda.assimilation import load_forward_operator

        return load_forward_operator(
            self._checkpoint_path(name),
            config_path=self.path / ".hydra" / "config.yaml",
            field_scale=field_scale,
            device=device,
            **operator_overrides,
        )

    def scalars(self) -> pd.DataFrame:
        """Every TensorBoard scalar as columns ``step``, ``tag``, and ``value``.

        Loaded once.
        """
        if self._scalars is not None:
            return self._scalars
        rows = [
            {"step": event.step, "tag": tag, "value": event.value}
            for tag, events in self._accumulator_scalars().items()
            for event in events
        ]
        self._scalars = pd.DataFrame(rows, columns=["step", "tag", "value"])
        self._scalar_keys = sorted(self._scalars["tag"].unique()) if not self._scalars.empty else []
        return self._scalars

    def plot(self, tags: list[str] | None = None):
        """One panel per tag.

        The x-axis is the training step.
                Args:
                    tags: Scalar names. Defaults to loss and rollout RMSE when those were logged.
        """
        return plot_frame(self.scalars().assign(run=str(self.path)), _choose_tags(self.scalars(), tags), legend=False)

    def _accumulator_tags(self) -> list[str]:
        if not any(self.path.glob("events.out.tfevents.*")):
            return []
        accumulator = EventAccumulator(str(self.path), size_guidance={"scalars": 0})
        accumulator.Reload()
        return list(accumulator.Tags().get("scalars", []))

    def _accumulator_scalars(self) -> dict[str, list[Any]]:
        if not any(self.path.glob("events.out.tfevents.*")):
            return {}
        accumulator = EventAccumulator(str(self.path), size_guidance={"scalars": 0})
        accumulator.Reload()
        return {tag: accumulator.Scalars(tag) for tag in accumulator.Tags().get("scalars", [])}


def catalog(root: Path | str) -> pd.DataFrame:
    """One row per run under ``root``.

    Config leaves become columns such as ``loader.batch_size``. Rows that share
    ``chain_id`` are one continued experiment. ``chain_size`` is 1 for a unique run.

    Args:
        root: Output directory to scan, for example ``nns-npzd-10y-base/output``.

    Returns:
        pd.DataFrame: runs sorted by chain, then path.
    """
    experiments = [Experiment(path.parent.parent) for path in Path(root).rglob(".hydra/config.yaml")]
    owner = {
        checkpoint.resolve(): item.path
        for item in experiments
        for checkpoint in (item.path / "checkpoints").glob("*.ckpt")
    }
    parent: dict[Path, Path] = {}
    for item in experiments:
        target = item.resume_target()
        if target is None:
            continue
        try:
            resolved = target.resolve()
        except OSError:
            continue
        owner_path = owner.get(resolved)
        if owner_path is not None and owner_path != item.path:
            parent[item.path] = owner_path
    chain_of = {item.path: _chain_root(item.path, parent) for item in experiments}
    rows = []
    for item in experiments:
        row: dict[str, Any] = {
            "path": str(item.path),
            "experiment": _experiment_name(item),
            "chain_id": str(chain_of[item.path]),
            "resumes_from": str(parent[item.path]) if item.path in parent else pd.NA,
            "checkpoints": item.checkpoint_names,
            "scalar_keys": item.scalar_keys,
        }
        row.update(_config_columns(item.config))
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["chain_size"] = frame.groupby("chain_id")["path"].transform("size")
    return frame.sort_values(["chain_id", "path"]).reset_index(drop=True)


def glue(frame: pd.DataFrame, chain_id: str) -> pd.DataFrame:
    """Scalars for one chain, oldest run first, without the unsaved tail of each earlier part.

    A point from an earlier run is kept when its step is less than or equal to the
    checkpoint step the next run resumes from. Later steps exist only in the
    continuation, so they are not stored twice.

    Args:
        frame: Catalog that contains every member of the chain.
        chain_id: Value from the catalog's ``chain_id`` column.

    Returns:
        pd.DataFrame: columns ``step``, ``tag``, ``value``, and ``run``.
    """
    members = frame[frame["chain_id"] == chain_id]
    parts = [Experiment(path) for path in _ordered_paths(members)]
    frames = [item.scalars().assign(run=str(item.path)) for item in parts]
    kept = []
    for index, scalars in enumerate(frames):
        if index + 1 < len(parts):
            resumed_at = _resume_step(parts[index + 1])
            if resumed_at is not None:
                scalars = scalars[scalars["step"] <= resumed_at]
        kept.append(scalars)
    if not kept:
        return pd.DataFrame(columns=_SCALAR_COLUMNS)
    combined = pd.concat(kept, ignore_index=True)
    combined = combined.drop_duplicates(["tag", "step"], keep="last")
    return combined.sort_values(["tag", "step"]).reset_index(drop=True)


def compare(frame: pd.DataFrame, tags: list[str]):
    """Overlay one line per chain in ``frame``.

    Each line is the glued curve of the rows in ``frame`` that share a ``chain_id``.
    Pass every member of a chain, otherwise the missing part is left out.

    Args:
        frame: Catalog rows to compare.
        tags: Scalar names, one panel each.
    """
    curves = []
    for chain_id in pd.unique(frame["chain_id"]):
        curve = glue(frame, chain_id)
        if curve.empty:
            continue
        curves.append(curve.assign(chain=_chain_label(chain_id)))
    if not curves:
        raise ValueError("No scalars to plot.")
    return plot_frame(pd.concat(curves, ignore_index=True), tags, legend=True, group="chain")


def plot_frame(frame: pd.DataFrame, tags: list[str], legend: bool = True, group: str = "run"):
    """Plot ``tags`` from a scalar table.

    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt

    chosen = _choose_tags(frame, tags)
    figure, axes = plt.subplots(len(chosen), 1, sharex=True, figsize=(8, 2.4 * len(chosen)), squeeze=False)
    for axis, tag in zip(axes[:, 0], chosen):
        part = frame[frame["tag"] == tag]
        if group in part.columns:
            for name, piece in part.groupby(group, sort=False):
                piece = piece.sort_values("step")
                axis.plot(piece["step"], piece["value"], label=name)
        else:
            piece = part.sort_values("step")
            axis.plot(piece["step"], piece["value"])
        axis.set_ylabel(tag)
        if legend and group in part.columns:
            axis.legend()
    axes[-1, 0].set_xlabel("step")
    figure.tight_layout()
    return figure


def _chain_root(path: Path, parent: dict[Path, Path]) -> Path:
    seen = []
    node = path
    while node in parent and node not in seen:
        seen.append(node)
        node = parent[node]
    return node


def _ordered_paths(frame: pd.DataFrame) -> list[str]:
    paths = set(frame["path"])
    parent: dict[str, str] = {}
    for _, row in frame.iterrows():
        source = row["resumes_from"]
        if isinstance(source, str) and source in paths:
            parent[row["path"]] = source
    ordered = []
    pending = set(paths)
    while pending:
        roots = sorted(path for path in pending if parent.get(path) not in pending)
        if not roots:
            ordered.extend(sorted(pending))
            break
        ordered.append(roots[0])
        pending.remove(roots[0])
    return ordered


def _resume_step(item: Experiment) -> int | None:
    target = item.resume_target()
    if target is None or not target.is_file():
        return None
    checkpoint = torch.load(target, map_location="cpu", weights_only=False)
    return int(checkpoint["global_step"])


def _experiment_name(item: Experiment) -> str | None:
    overrides = item.path / ".hydra" / "overrides.yaml"
    if overrides.is_file():
        for entry in OmegaConf.load(overrides):
            text = str(entry)
            marker = "experiment="
            if marker in text:
                return text.split(marker, 1)[1]
    hydra_yaml = item.path / ".hydra" / "hydra.yaml"
    if hydra_yaml.is_file():
        choices = OmegaConf.load(hydra_yaml).get("hydra", {}).get("runtime", {}).get("choices", {})
        if choices is not None and choices.get("experiment") is not None:
            return str(choices.get("experiment"))
    return None


def _config_columns(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    container = OmegaConf.to_container(config, resolve=True)
    if not isinstance(container, dict):
        return {}
    container.pop("hydra", None)
    return _flatten(container)


def _flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        columns: dict[str, Any] = {}
        for key, value in node.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            columns.update(_flatten(value, name))
        return columns
    if isinstance(node, (str, int, float, bool)) or node is None:
        return {prefix: node} if prefix else {}
    return {}


def _choose_tags(frame: pd.DataFrame, tags: list[str] | None) -> list[str]:
    present = set(frame["tag"]) if "tag" in frame.columns else set()
    if tags is None:
        preferred = ["training/loss", "validation/loss", "training/rmse_rollout", "validation/rmse_rollout"]
        tags = [tag for tag in preferred if tag in present] or sorted(present)[:4]
    missing = [tag for tag in tags if tag not in present]
    if missing:
        known = ", ".join(sorted(present)) or "none"
        raise KeyError(f"Unknown scalar tags: {', '.join(missing)}. Known tags: {known}.")
    if not tags:
        raise ValueError("No scalars to plot.")
    return list(tags)


def _chain_label(chain_id: str) -> str:
    path = Path(chain_id)
    if path.name.isdigit():
        return f"{path.parent.parent.name}/{path.parent.name}"
    return path.name
