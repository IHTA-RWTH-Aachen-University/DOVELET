# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import xarray as xr  # noqa TCH002


def block_diffraction_fading(ds: xr.Dataset, *, fading_blocks: int) -> xr.Dataset:
    if fading_blocks < 0:
        msg = "The number of fading blocks must be greater or equal to zero."
        raise ValueError(msg)

    if fading_blocks == 0:
        return ds

    if "diffraction_gain" not in ds:
        msg = "The dataset does not contain the necessary variable 'diffraction_gain'."
        raise ValueError(msg)

    if "diffraction_order" not in ds:
        msg = "The dataset does not contain the necessary variable 'diffraction_order'."
        raise ValueError(msg)

    diffraction_mask = ds["diffraction_order"] > 0
    diffraction_gain = ds["diffraction_gain"].where(diffraction_mask)
    diffraction_gain = diffraction_gain.fillna(0)

    for path in diffraction_gain.paths.values:
        diffraction_gain.loc[{"paths": path}] = _apply_fade(diffraction_gain.sel(paths=path).values, fading_blocks)

    ds["diffraction_gain"] *= diffraction_gain.where(diffraction_mask, 1)

    return ds


def _apply_fade(data: np.ndarray, fade_length: int) -> np.ndarray:
    if fade_length < 0:
        msg = "The fade length must be greater or equal to zero."
        raise ValueError(msg)

    if fade_length == 0:
        return data

    kernel_right = _create_fading_kernel(fade_length)
    kernel_left = np.flip(kernel_right)

    data_right = np.convolve(data, kernel_right, mode="same")
    data_left = np.convolve(data, kernel_left, mode="same")

    return np.minimum(data_right, data_left)


def _create_fading_kernel(fade_length: int) -> np.ndarray:
    if fade_length < 0:
        msg = "The fade length must be greater or equal to zero."
        raise ValueError(msg)

    if fade_length == 0:
        return np.ones(1)

    kernel = np.concatenate([np.ones((fade_length,)), [0.0], np.zeros((fade_length,))])

    return kernel / np.sum(kernel)
