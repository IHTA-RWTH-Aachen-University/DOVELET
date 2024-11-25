# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from collections.abc import Iterable

import xarray as xr  # noqa TCH002

log = logging.getLogger("dovelet-app")


def exclude_paths(ds: xr.Dataset, *, exclude_regex: list[str]) -> xr.Dataset:
    """Exclude paths from the dataset based on a regular expression.

    Args:
        ds: Dataset containing the paths.
        exclude_regex: List of regular expressions to exclude paths based on their name.

    Returns:
        Dataset with the paths excluded.

    Raises:
        ValueError: If the exclude_regex is not a list of strings or the dataset does not contain the necessary variable 'paths'.
        TypeError: If the exclude_regex is not a list of strings or the dataset does not contain the necessary variable 'paths' of type string.
    """
    if not isinstance(exclude_regex, Iterable) or isinstance(exclude_regex, str):
        msg = "The exclude_regex must be a list of strings."
        raise TypeError(msg)

    if not all(isinstance(regex, str) for regex in exclude_regex):
        msg = "The exclude_regex must be a list of strings."
        raise ValueError(msg)

    if "paths" not in ds:
        msg = "The dataset does not contain the necessary variable 'paths'."
        raise ValueError(msg)

    path_names = ds["paths"].values

    if not all(isinstance(path, str) for path in path_names):
        msg = "The paths must be strings."
        raise TypeError(msg)

    indices_set: set[int] = set()
    for regex in exclude_regex:
        indices_set.update(i for i, path in enumerate(path_names) if re.match(regex, path))
    indices = sorted(indices_set)

    if indices:
        log_msg = f"Excluded paths: {', '.join([path_names[i] for i in indices])}"
        log.info(log_msg)

        ds = ds.drop_isel(paths=indices)

    return ds
