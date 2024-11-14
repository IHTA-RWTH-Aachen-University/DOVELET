# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from typing import Any

import git
import hydra_callbacks
from omegaconf import DictConfig

log = logging.getLogger("dovelet-app")


class GitChanges(hydra_callbacks.AnyRunCallback):
    """Hydra callback to save changes to the git repository.

    This callback saves the changes to the git repository to a patch file in the hydra run directory.
    This is useful to keep track of "on-the-fly" changes to the codebase.
    """

    def __init__(self):
        self.changes = None

    def _on_anyrun_start(
        self,
        config: DictConfig,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        """Check for changes in the git repository on any start of a hydra run.

        This method checks for changes in the git repository.
        Also includes untracked files in the `src` and `dovelet_core/src` directories.
        The patch file is saved to the hydra run directory at the end of the run via [`_on_anyrun_end`][hydra_callbacks.AnyRunCallback._on_anyrun_end].

        Args:
            config: The configuration for the hydra run.
        """
        repo = git.Repo(search_parent_directories=True)

        if repo.is_dirty():
            repo.git.add("src/*", intent_to_add=True)
            repo.git.add("dovelet_core/src/*", intent_to_add=True)
            self.changes = repo.git.diff()
            repo.git.reset(mixed=True)

    def on_run_start(self, config: DictConfig, **kwargs: None) -> None:
        """Execute after a single run."""
        self.patch_file = Path(config.hydra.run.dir) / "changes.patch"
        self._on_anyrun_start(config, **kwargs)

    def on_multirun_start(self, config: DictConfig, **kwargs: None) -> None:
        """Execute after a multi run."""
        self.patch_file = Path(config.hydra.sweep.dir) / "changes.patch"
        self._on_anyrun_start(config, **kwargs)

    def _on_anyrun_end(self, config: DictConfig, **kwargs: Any) -> None:  # noqa: ARG002
        """Save the changes to a patch file in the hydra run directory.

        This method saves the changes to a patch file in the hydra run directory.
        The patch file is named `changes.patch`.

        Args:
            config: The configuration for the hydra run.
        """
        if self.changes:
            log.info("Changes detected. Saving patch to %s", str(self.patch_file))

            with open(self.patch_file, "w") as f:
                f.write(self.changes)
