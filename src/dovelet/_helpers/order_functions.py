# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import xarray as xr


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
