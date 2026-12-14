# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_almost_equal, assert_array_almost_equal, assert_array_equal

from dovelet._helpers.diffraction_fading import _apply_fade, _create_fading_kernel, block_diffraction_fading


def test_create_fading_kernel_zero_length():
    result = _create_fading_kernel(0)
    expected = np.array([1.0])
    assert_array_equal(result, expected)


def test_create_fading_kernel_positive_length():
    result = _create_fading_kernel(2)
    expected = np.array([0.5, 0.5, 0.0, 0.0, 0.0])
    assert_array_almost_equal(result, expected)
    assert_almost_equal(result.sum(), 1.0)


def test_create_fading_kernel_negative_length():
    with pytest.raises(ValueError, match=r"The fade length must be greater or equal to zero\."):
        _create_fading_kernel(-1)


def test_apply_fade_zero_length():
    data = np.random.rand(5)
    result = _apply_fade(data, 0)
    expected = data
    assert_array_equal(result, expected)


def test_apply_fade_positive_length():
    data = np.ones(5)
    result = _apply_fade(data, 2)
    expected = np.array([0, 0.5, 1, 0.5, 0.0])
    assert_array_almost_equal(result, expected)


def test_apply_fade_positive_length_2():
    data = np.ones(10)
    result = _apply_fade(data, 3)
    expected = np.array([0, 1 / 3, 2 / 3, 1, 1, 1, 1, 2 / 3, 1 / 3, 0])
    assert_array_almost_equal(result, expected)


def test_apply_fade_positive_length_3():
    data = np.ones(10)
    data[0:2] = 0
    data[-2:] = 0
    result = _apply_fade(data, 2)
    expected = np.array([0, 0, 0, 0.5, 1, 1, 0.5, 0, 0, 0])
    assert_array_almost_equal(result, expected)


def test_apply_fade_negative_length():
    data = np.ones(5)
    with pytest.raises(ValueError, match=r"The fade length must be greater or equal to zero\."):
        _apply_fade(data, -1)


def test_block_diffraction_fading():
    ds = xr.Dataset(
        {
            "diffraction_gain": (
                ["paths", "block"],
                np.array([[np.nan, 1, 1, 1, 1, np.nan], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
            ),
            "diffraction_order": (
                ["paths", "block"],
                np.array([[np.nan, 1, 1, 1, 1, np.nan], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]),
            ),
        },
        coords={"paths": ["one", "two", "three"]},
    )

    result = block_diffraction_fading(ds, fading_blocks=2)  # F841

    expected = np.array([[np.nan, 0.0, 0.5, 0.5, 0.0, np.nan], [0.0, 0.5, 1, 1, 0.5, 0.0], [1, 1, 1, 1, 1, 1]])

    assert_array_almost_equal(result["diffraction_gain"].values, expected)


def test_block_diffraction_fading_error_messages():
    ds = xr.Dataset()

    with pytest.raises(ValueError, match=r"The number of fading blocks must be greater or equal to zero\."):
        block_diffraction_fading(ds, fading_blocks=-1)

    with pytest.raises(ValueError, match=r"The dataset does not contain the necessary variable 'diffraction_gain'\."):
        block_diffraction_fading(ds, fading_blocks=1)

    ds["diffraction_gain"] = xr.DataArray(np.ones((2, 2)))

    with pytest.raises(ValueError, match=r"The dataset does not contain the necessary variable 'diffraction_order'\."):
        block_diffraction_fading(ds, fading_blocks=1)


def test_block_diffraction_fading_no_fading():
    ds = xr.Dataset(
        {
            "diffraction_gain": (
                ["paths", "block"],
                np.array([[np.nan, 1, 1, 1, 1, np.nan], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]]),
            ),
            "diffraction_order": (
                ["paths", "block"],
                np.array([[np.nan, 1, 1, 1, 1, np.nan], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]),
            ),
        },
        coords={"paths": ["one", "two", "three"]},
    )
    expected = ds["diffraction_gain"].values.copy()

    result = block_diffraction_fading(ds, fading_blocks=0)

    assert_array_almost_equal(result["diffraction_gain"].values, expected)
