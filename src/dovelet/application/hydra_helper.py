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
    def __init__(self):
        self.changes = None

    def _on_anyrun_start(
        self,
        config: DictConfig,  # noqa: ARG002
        **kwargs: Any,  # noqa: ARG002
    ) -> None:
        repo = git.Repo(search_parent_directories=True)

        if repo.is_dirty():
            repo.git.add("src/*", intent_to_add=True)
            repo.git.add("dovelet_core/src/*", intent_to_add=True)
            self.changes = repo.git.diff()
            repo.git.reset(mixed=True)

    def _on_anyrun_end(self, config: DictConfig, **kwargs: Any) -> None:  # noqa: ARG002
        if self.changes:
            patch_file = Path(config.hydra.run.dir) / "changes.patch"

            log.info("Changes detected. Saving patch to %s", str(patch_file))

            with open(patch_file, "w") as f:
                f.write(self.changes)
