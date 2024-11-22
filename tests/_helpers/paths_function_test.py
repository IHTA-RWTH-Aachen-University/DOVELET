# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0


import pytest
import xarray as xr

from dovelet._helpers.paths_functions import exclude_paths


def test_exclude_paths_valid():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "path2", "exclude_me"], "block": [0, 1, 2]},
    )
    exclude_regex = ["exclude_me"]
    result = exclude_paths(ds, exclude_regex=exclude_regex)
    assert "exclude_me" not in result["paths"].values
    assert len(result["paths"]) == 2


def test_exclude_paths_no_match():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "path2", "path3"], "block": [0, 1, 2]},
    )
    exclude_regex = ["no_match"]
    result = exclude_paths(ds, exclude_regex=exclude_regex)
    assert len(result["paths"]) == 3


def test_exclude_paths_multiple_regex():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "exclude_me", "also_exclude"], "block": [0, 1, 2]},
    )
    exclude_regex = ["exclude_me", "also_exclude"]
    result = exclude_paths(ds, exclude_regex=exclude_regex)
    assert "exclude_me" not in result["paths"].values
    assert "also_exclude" not in result["paths"].values
    assert len(result["paths"]) == 1


def test_exclude_paths_actual_regex():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "exclude_me", "also_exclude"], "block": [0, 1, 2]},
    )
    exclude_regex = ["exclude.*"]
    result = exclude_paths(ds, exclude_regex=exclude_regex)
    assert "exclude_me" not in result["paths"].values
    assert "also_exclude" in result["paths"].values
    assert len(result["paths"]) == 2


def test_exclude_paths_empty_regex():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "exclude_me", "also_exclude"], "block": [0, 1, 2]},
    )
    exclude_regex = []
    result = exclude_paths(ds, exclude_regex=exclude_regex)
    assert len(result["paths"]) == 3


def test_exclude_paths_invalid_regex_list():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "path2", "path3"], "block": [0, 1, 2]},
    )
    exclude_regex = "not_a_list"
    with pytest.raises(TypeError, match="The exclude_regex must be a list of strings."):
        exclude_paths(ds, exclude_regex=exclude_regex)  # type: ignore


def test_exclude_paths_invalid_regex_elements():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": ["path1", "path2", "path3"], "block": [0, 1, 2]},
    )
    exclude_regex = ["valid_regex", 123]
    with pytest.raises(ValueError, match="The exclude_regex must be a list of strings."):
        exclude_paths(ds, exclude_regex=exclude_regex)


def test_exclude_paths_missing_paths_variable():
    ds = xr.Dataset(
        {"data": (("block"), [1, 2, 3])},
        coords={"block": [0, 1, 2]},
    )
    exclude_regex = ["exclude_me"]
    with pytest.raises(ValueError, match="The dataset does not contain the necessary variable 'paths'."):
        exclude_paths(ds, exclude_regex=exclude_regex)


def test_exclude_paths_non_string_paths():
    ds = xr.Dataset(
        {"data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])},
        coords={"paths": [1, 2, 3], "block": [0, 1, 2]},
    )
    exclude_regex = ["exclude_me"]
    with pytest.raises(TypeError, match="The paths must be strings."):
        exclude_paths(ds, exclude_regex=exclude_regex)
