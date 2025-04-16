# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pytest
import xarray as xr

from dovelet._helpers.paths_functions import (
    _determine_path_duration,
    exclude_path_duration_limit,
    exclude_path_with_holes,
    exclude_paths,
)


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


def test__determine_path_duration():
    path_slice = xr.DataArray([1, 1, 1, 1, 1, 1, 1], dims="block")
    result = _determine_path_duration(path_slice)
    assert result.non_nan_blocks == [7]
    assert result.nan_blocks == []

    path_slice = xr.DataArray([np.nan, 1, np.nan, 1, np.nan, 1, np.nan], dims="block")
    result = _determine_path_duration(path_slice)
    assert result.non_nan_blocks == [1, 1, 1]
    assert result.nan_blocks == [1, 1, 1, 1]

    path_slice = xr.DataArray([np.nan, np.nan, 1, 1, np.nan, np.nan, np.nan], dims="block")
    result = _determine_path_duration(path_slice)
    assert result.non_nan_blocks == [2]
    assert result.nan_blocks == [2, 3]

    path_slice = xr.DataArray([np.nan, 1, np.nan, 1, 1, 1, np.nan], dims="block")
    result = _determine_path_duration(path_slice)
    assert result.non_nan_blocks == [1, 3]
    assert result.nan_blocks == [1, 1, 1]


def test_exclude_path_duration_limit():
    ds = xr.Dataset(
        {
            "sound_source_id": (
                ("paths", "block"),
                [
                    [1, 1, 1, 1, 1, 1, 1],
                    [np.nan, 1, np.nan, 1, np.nan, 1, np.nan],
                    [np.nan, np.nan, 1, 1, np.nan, np.nan, np.nan],
                    [np.nan, 1, np.nan, 1, 1, 1, np.nan],
                ],
            ),
        },
        coords={"paths": ["path1", "path2", "path3", "path4"]},
    )

    min_block_duration = 2
    result = exclude_path_duration_limit(ds, min_block_duration=min_block_duration)

    assert result["paths"].values.size == 2
    assert "path2" not in result["paths"]
    assert "path3" not in result["paths"]

    min_block_duration = 3
    result = exclude_path_duration_limit(ds, min_block_duration=min_block_duration)

    assert result["paths"].values.size == 1
    assert "path2" not in result["paths"]
    assert "path3" not in result["paths"]
    assert "path4" not in result["paths"]


def test_exclude_path_duration_limit_info_logged(mocker):
    ds = xr.Dataset(
        {
            "sound_source_id": (
                ("paths", "block"),
                [
                    [1, 1, 1, 1, 1, 1, 1],
                    [np.nan, 1, np.nan, 1, np.nan, 1, np.nan],
                    [np.nan, np.nan, 1, 1, np.nan, np.nan, np.nan],
                    [np.nan, 1, np.nan, 1, 1, 1, np.nan],
                ],
            ),
        },
        coords={"paths": ["path1", "path2", "path3", "path4"]},
    )

    min_block_duration = 2
    log = mocker.patch("dovelet._helpers.paths_functions.log")
    exclude_path_duration_limit(ds, min_block_duration=min_block_duration)
    log.warning.assert_any_call(
        "Path 'path4' has sections of duration smaller or equal to 2 blocks. Sections of size [1, 3] found."
    )


def test_exclude_path_duration_limit_missing_sound_source_id():
    ds = xr.Dataset(
        {
            "data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        },
        coords={"paths": ["path1", "path2", "path3"], "block": [0, 1, 2]},
    )
    min_block_duration = 2
    with pytest.raises(ValueError, match="The dataset does not contain the necessary variable 'sound_source_id'."):
        exclude_path_duration_limit(ds, min_block_duration=min_block_duration)


def test_exclude_path_with_holes():
    ds = xr.Dataset(
        {
            "sound_source_id": (
                ("paths", "block"),
                [
                    [1, 1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, np.nan, np.nan, 1],
                    [np.nan, np.nan, 1, 1, np.nan, np.nan, np.nan],
                    [1, 1, np.nan, 1, 1, 1, np.nan],
                ],
            ),
        },
        coords={"paths": ["path1", "path2", "path3", "path4"]},
    )

    min_hole_duration = 1
    result = exclude_path_with_holes(ds, min_hole_duration=min_hole_duration)

    assert result["paths"].values.size == 3
    assert "path4" not in result["paths"]

    min_hole_duration = 2
    result = exclude_path_with_holes(ds, min_hole_duration=min_hole_duration)

    assert result["paths"].values.size == 1
    assert "path2" not in result["paths"]
    assert "path3" not in result["paths"]
    assert "path4" not in result["paths"]


def test_exclude_path_with_holes_missing_sound_source_id():
    ds = xr.Dataset(
        {
            "data": (("paths", "block"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        },
        coords={"paths": ["path1", "path2", "path3"], "block": [0, 1, 2]},
    )
    min_hole_duration = 2
    with pytest.raises(ValueError, match="The dataset does not contain the necessary variable 'sound_source_id'."):
        exclude_path_with_holes(ds, min_hole_duration=min_hole_duration)
