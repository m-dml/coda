"""Hydra callbacks used by coda runs."""

import logging
from pathlib import Path
from typing import Any

import git
from hydra.experimental.callback import Callback
from omegaconf import DictConfig, OmegaConf


class LogGitHash(Callback):
    """Write git revisions into ``.hydra/git.yaml`` when a job starts."""

    def __init__(self, repos: dict[str, str] | None = None) -> None:
        self.repos = {} if not repos else {str(name): str(path) for name, path in repos.items()}
        self.console_logger = logging.getLogger(__name__)

    def _revision(self, name: str, repo_destination: str) -> dict[str, Any] | None:
        """Return commit, branch, and dirty flag.

        Args:
            name (str): label used in logs when ``repo_destination`` is not a git checkout.
            repo_destination (str): directory inside the repository.

        Returns:
            dict[str, Any] | None: revision info, or ``None`` when the directory is not a git checkout.
        """
        try:
            repo = git.Repo(path=repo_destination, search_parent_directories=True)
        except git.InvalidGitRepositoryError:
            self.console_logger.warning(f"No git repository for {name} at {repo_destination}")
            return None
        branch = None if repo.head.is_detached else repo.active_branch.name
        return {
            "commit": repo.head.object.hexsha,
            "branch": branch,
            "dirty": repo.is_dirty(),
        }

    def on_job_start(self, config: DictConfig, **kwargs: Any) -> None:
        """Save the coda revision, plus any dependency revisions whose paths were provided.

        Args:
            config (DictConfig): composed Hydra config.
            **kwargs (Any): extra arguments Hydra or submitit may pass.
        """
        del kwargs
        output_subdir = config.hydra.output_subdir
        if output_subdir is None:
            return

        coda_info = self._revision("coda", config.hydra.runtime.cwd)
        if coda_info is None:
            return
        recorded: dict[str, Any] = {"coda": coda_info}

        dependencies: dict[str, Any] = {}
        for name, path in self.repos.items():
            info = self._revision(name, path)
            if info is None:
                continue
            dependencies[name] = {"path": path, **info}
        if dependencies:
            recorded["repos"] = dependencies

        hydra_dir = Path(config.hydra.runtime.output_dir) / output_subdir
        OmegaConf.save(OmegaConf.create(recorded), hydra_dir / "git.yaml")
        self.console_logger.info(f"Git commit: {coda_info['commit']} (dirty={coda_info['dirty']})")
