# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import xarray as xr  # noqa TCH002


def calculate_combined_order(ds: xr.Dataset) -> xr.Dataset:
    # check that the dataset has the necessary variables reflection_order and diffraction_order
    if "reflection_order" not in ds or "diffraction_order" not in ds:
        msg = "The dataset does not contain the necessary variables 'reflection_order' and 'diffraction_order'."
        raise ValueError(msg)

    # check if 'combined_order' already exists in the dataset
    if "combined_order" in ds:
        return ds

    # calculate the combined order
    ds["combined_order"] = ds["reflection_order"] + ds["diffraction_order"]

    return ds


def limit_order(
    ds: xr.Dataset,
    *,
    reflection_order: int | None = None,
    diffraction_order: int | None = None,
    combined_order: int | None = None,
) -> xr.Dataset:
    if "reflection_order" not in ds or "diffraction_order" not in ds:
        msg = "The dataset does not contain the necessary variables 'reflection_order' and 'diffraction_order'."
        raise ValueError(msg)

    if "combined_order" not in ds:
        ds = calculate_combined_order(ds)

    if reflection_order is not None:
        ds = ds.where(
            np.less_equal(ds["reflection_order"], reflection_order) | np.isnan(ds["reflection_order"]), drop=True
        )

    if diffraction_order is not None:
        ds = ds.where(
            np.less_equal(ds["diffraction_order"], diffraction_order) | np.isnan(ds["diffraction_order"]), drop=True
        )

    if combined_order is not None:
        ds = ds.where(np.less_equal(ds["combined_order"], combined_order) | np.isnan(ds["combined_order"]), drop=True)

    return ds
