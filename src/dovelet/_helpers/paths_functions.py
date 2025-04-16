# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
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


def exclude_path_duration_limit(ds: xr.Dataset, *, min_block_duration: int) -> xr.Dataset:
    """Exclude paths from the dataset based on their duration.

    Paths are excluded if they contain sections of duration smaller or equal to the minimum block duration.
    The duration of a section is determined by counting the number of consecutive non-nan blocks in the path.

    Args:
        ds: Dataset containing the paths.
        min_block_duration: Minimum duration of a path in number of blocks.

    Returns:
        Dataset with the paths excluded.

    Raises:
        ValueError: If the dataset does not contain the necessary variable 'sound_source_id'.
    """
    if "sound_source_id" not in ds:
        msg = "The dataset does not contain the necessary variable 'sound_source_id'."
        raise ValueError(msg)

    source_ids = ds["sound_source_id"]

    paths = ds["paths"]
    indices_set: set[int] = set()

    for i, path in enumerate(paths):
        path_slice = source_ids.sel(paths=path)

        consecutive_non_nan = _determine_path_duration(path_slice).non_nan_blocks

        if all(block <= min_block_duration for block in consecutive_non_nan):
            indices_set.add(i)
        elif any(block <= min_block_duration for block in consecutive_non_nan):
            log_msg = f"Path '{path.values}' has sections of duration smaller or equal to {min_block_duration} blocks. Sections of size {sorted(set(consecutive_non_nan))} found."
            log.warning(log_msg)

            sections = {block: consecutive_non_nan.count(block) for block in set(consecutive_non_nan)}
            log_msg = "\n".join([f"sections of size {block}: {sections[block]}" for block in sorted(sections)])
            log.debug(log_msg)

    indices = sorted(indices_set)

    if indices:
        log_msg = f"Excluded paths due to too short section length: {', '.join([paths.values[i] for i in indices])}"
        log.info(log_msg)

        ds = ds.drop_isel(paths=indices)

    return ds


@dataclass
class PathDuration:
    non_nan_blocks: list[int]
    nan_blocks: list[int]


def _determine_path_duration(path_slice: xr.DataArray) -> PathDuration:
    """Determine the duration of a path in blocks.

    The duration is determined by counting the number of consecutive non-nan values in the path.

    Args:
        path_slice: Slice of the dataset containing the path.

    Returns:
        PathDuration: A dataclass containing the number of non-nan blocks and nan blocks.
    """
    consecutive_non_nan = [0]
    consecutive_nan_blocks = [0]

    path_slice_numpy = path_slice.values

    for j in range(len(path_slice)):
        if np.isnan(path_slice_numpy[j]):
            if consecutive_non_nan[-1] != 0:
                consecutive_non_nan.append(0)
            consecutive_nan_blocks[-1] += 1
        else:
            if consecutive_nan_blocks[-1] != 0:
                consecutive_nan_blocks.append(0)
            consecutive_non_nan[-1] += 1

    if consecutive_non_nan[-1] == 0:
        consecutive_non_nan.pop()
    if consecutive_nan_blocks[-1] == 0:
        consecutive_nan_blocks.pop()

    return PathDuration(
        non_nan_blocks=consecutive_non_nan,
        nan_blocks=consecutive_nan_blocks,
    )


def exclude_path_with_holes(ds: xr.Dataset, *, min_hole_duration: int) -> xr.Dataset:
    """Exclude paths from the dataset based on the duration of their "holes.

    In this context, a "hole" is defined as a section of consecutive nan values in the path.
    Paths are excluded if they contain sections of holes smaller or equal to the minimum hole duration anywhere in the whole dataset.

    Args:
        ds: Dataset containing the paths.
        min_hole_duration: Minimum duration of a hole in number of blocks.

    Returns:
        Dataset with the paths excluded.

    Raises:
        ValueError: If the dataset does not contain the necessary variable 'sound_source_id'.
    """
    if "sound_source_id" not in ds:
        msg = "The dataset does not contain the necessary variable 'sound_source_id'."
        raise ValueError(msg)

    source_ids = ds["sound_source_id"]

    paths = ds["paths"]
    indices_set: set[int] = set()

    for i, path in enumerate(paths):
        path_slice = source_ids.sel(paths=path)

        consecutive_nan = _determine_path_duration(path_slice).nan_blocks

        if not consecutive_nan:
            continue

        if all(block <= min_hole_duration for block in consecutive_nan):
            indices_set.add(i)
        elif any(block <= min_hole_duration for block in consecutive_nan):
            log_msg = f"Path '{path.values}' has holes duration smaller or equal to {min_hole_duration} blocks. Sections of size {sorted(set(consecutive_nan))} found. Excluding path."
            log.warning(log_msg)
            indices_set.add(i)

            sections = {block: consecutive_nan.count(block) for block in set(consecutive_nan)}
            log_msg = "\n".join([f"sections of size {block}: {sections[block]}" for block in sorted(sections)])
            log.debug(log_msg)

    indices = sorted(indices_set)

    if indices:
        log_msg = f"Excluded paths due to holes: {', '.join([paths.values[i] for i in indices])}"
        log.info(log_msg)

        ds = ds.drop_isel(paths=indices)

    return ds
