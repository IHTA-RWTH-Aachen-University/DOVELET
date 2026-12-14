# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import xarray as xr

from dovelet._helpers.order_functions import calculate_combined_order, limit_order


def test_calculate_combined_order_valid_input():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
        }
    )
    result = calculate_combined_order(ds)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8, 10, 12], [14, 16, 18]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_calculate_combined_order_missing_variables():
    ds = xr.Dataset({"reflection_order": xr.DataArray([1, 2, 3], dims="x")})
    with pytest.raises(
        ValueError,
        match=r"The dataset does not contain the necessary variables 'reflection_order' and 'diffraction_order'\.",
    ):
        calculate_combined_order(ds)


def test_calculate_combined_order_already_exists():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([1, 2, 3], dims="x"),
            "diffraction_order": xr.DataArray([4, 5, 6], dims="x"),
            "combined_order": xr.DataArray([5, 7, 9], dims="x"),
        }
    )
    result = calculate_combined_order(ds)
    expected = ds
    xr.testing.assert_equal(result, expected)


def test_calculate_combined_order_with_nans():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, np.nan], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[4, np.nan, 6], [7, 8, 9]], dims=("x", "y")),
        }
    )
    result = calculate_combined_order(ds)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, np.nan], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[4, np.nan, 6], [7, 8, 9]], dims=("x", "y")),
            "combined_order": xr.DataArray([[5, np.nan, np.nan], [11, 13, 15]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_limit_order_reflection_order():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, reflection_order=3)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8, 10, 12]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_limit_order_diffraction_order():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, diffraction_order=9)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8, 10, 12]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_limit_order_combined_order():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, combined_order=12)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8, 10, 12]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_limit_order_missing_variables():
    ds = xr.Dataset({"reflection_order": xr.DataArray([1, 2, 3], dims="x")})
    with pytest.raises(
        ValueError,
        match=r"The dataset does not contain the necessary variables 'reflection_order' and 'diffraction_order'\.",
    ):
        limit_order(ds, reflection_order=3)


def test_limit_order_with_nans():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, np.nan], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[4, np.nan, 6], [7, 8, 9]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, combined_order=10)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, np.nan]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[4, np.nan, 6]], dims=("x", "y")),
            "combined_order": xr.DataArray([[5, np.nan, np.nan]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_limit_diff_order_with_nans_and_other_data():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 1, np.nan], [2, np.nan, 2]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[1, 1, np.nan], [3, np.nan, 3]], dims=("x", "y")),
            "other_data": xr.DataArray([[13, 14, np.nan], [16, np.nan, 18]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, diffraction_order=2)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 1, np.nan], [np.nan, np.nan, np.nan]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[1, 1, np.nan], [np.nan, np.nan, np.nan]], dims=("x", "y")),
            "combined_order": xr.DataArray([[2, 2, np.nan], [np.nan, np.nan, np.nan]], dims=("x", "y")),
            "other_data": xr.DataArray([[13, 14, np.nan], [np.nan, np.nan, np.nan]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)


def test_limit_order_no_limiting():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
        }
    )
    result = limit_order(ds)
    expected = ds
    xr.testing.assert_equal(result, expected)


def test_limit_order_with_other_data():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
            "other_data": xr.DataArray([[13, 14, 15], [16, 17, 18]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, combined_order=8)

    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7]], dims=("x", "y")),
            "other_data": xr.DataArray([[13]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8]], dims=("x", "y")),
        }
    )

    xr.testing.assert_equal(result, expected)


def test_limit_order_combined_pre_calculated():
    ds = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3], [4, 5, 6]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9], [10, 11, 12]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8, 10, 12], [14, 16, 18]], dims=("x", "y")),
        }
    )
    result = limit_order(ds, combined_order=12)
    expected = xr.Dataset(
        {
            "reflection_order": xr.DataArray([[1, 2, 3]], dims=("x", "y")),
            "diffraction_order": xr.DataArray([[7, 8, 9]], dims=("x", "y")),
            "combined_order": xr.DataArray([[8, 10, 12]], dims=("x", "y")),
        }
    )
    xr.testing.assert_equal(result, expected)
