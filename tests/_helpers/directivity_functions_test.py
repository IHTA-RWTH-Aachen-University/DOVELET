# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
import pytest
import scipy.spatial.transform as spt
from numpy.testing import assert_array_almost_equal

from dovelet._helpers.directivity_functions import get_direction_from_orientation


def test_get_direction_from_orientation_invalid_input():
    with pytest.raises(ValueError, match="Orientation quaternion must be a 1D array of length 4."):
        get_direction_from_orientation(np.array([1, 0, 0]))

    with pytest.raises(ValueError, match="Forward direction must be a 1D array of length 3."):
        get_direction_from_orientation(np.array([0, 0, 0, 0]), forward_direction=np.array([1, 0]))


@pytest.mark.parametrize(
    ("forward_direction", "expected"),
    [
        (np.array([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]),
        (np.array([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]),
        (np.array([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]),
        (np.array([-1.0, 0.0, 0.0]), [-1.0, 0.0, 0.0]),
        (np.array([0.0, -1.0, 0.0]), [0.0, -1.0, 0.0]),
        (np.array([0.0, 0.0, -1.0]), [0.0, 0.0, -1.0]),
    ],
)
def test_get_direction_from_orientation_no_rotation(forward_direction, expected):
    orientation = np.array([1.0, 0.0, 0.0, 0.0])
    result = get_direction_from_orientation(orientation, forward_direction=forward_direction)

    assert isinstance(result, pf.Coordinates)
    assert result.cdim == 1
    assert_array_almost_equal(result.cartesian[0], expected)


@pytest.mark.parametrize(
    ("yaw", "expected"),
    [
        (0, [1.0, 0.0, 0.0]),
        (np.pi / 4, [np.sqrt(2) / 2, np.sqrt(2) / 2, 0.0]),
        (np.pi / 2, [0.0, 1.0, 0.0]),
        (np.pi, [-1.0, 0.0, 0.0]),
        (3 * np.pi / 2, [0.0, -1.0, 0.0]),
    ],
)
def test_get_direction_from_orientation_with_yaw_rotation(yaw, expected):
    orientation = spt.Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
    result = get_direction_from_orientation(orientation)

    assert isinstance(result, pf.Coordinates)
    assert result.cdim == 1
    assert_array_almost_equal(result.cartesian[0], expected)


@pytest.mark.parametrize(
    ("pitch", "expected"),
    [
        (0, [1.0, 0.0, 0.0]),
        (np.pi / 4, [np.sqrt(2) / 2, 0.0, -np.sqrt(2) / 2]),
        (np.pi / 2, [0.0, 0.0, -1.0]),
        (np.pi, [-1.0, 0.0, 0.0]),
        (3 * np.pi / 2, [0.0, 0.0, 1.0]),
    ],
)
def test_get_direction_from_orientation_with_pitch_rotation(pitch, expected):
    orientation = spt.Rotation.from_euler("y", pitch).as_quat(scalar_first=True)
    result = get_direction_from_orientation(orientation)

    assert isinstance(result, pf.Coordinates)
    assert result.cdim == 1
    assert_array_almost_equal(result.cartesian[0], expected)


@pytest.mark.parametrize(
    ("roll", "expected"),
    [
        (0, [1.0, 0.0, 0.0]),
        (np.pi / 4, [1.0, 0.0, 0.0]),
        (np.pi / 2, [1.0, 0.0, 0.0]),
        (np.pi, [1.0, 0.0, 0.0]),
        (3 * np.pi / 2, [1.0, 0.0, 0.0]),
    ],
)
def test_get_direction_from_orientation_with_roll_rotation(roll, expected):
    orientation = spt.Rotation.from_euler("x", roll).as_quat(scalar_first=True)
    result = get_direction_from_orientation(orientation)

    assert isinstance(result, pf.Coordinates)
    assert result.cdim == 1
    assert_array_almost_equal(result.cartesian[0], expected)


def test_get_direction_from_orientation_with_given_direction():
    expected_direction = pf.Coordinates.from_spherical_elevation(np.pi / 4, np.pi / 4, 1)
    orientation = spt.Rotation.align_vectors(expected_direction.cartesian[0], np.array([1, 0, 0]))[0]
    result = get_direction_from_orientation(orientation.as_quat(scalar_first=True))

    assert isinstance(result, pf.Coordinates)
    assert result.cdim == 1
    assert_array_almost_equal(result.cartesian[0], expected_direction.cartesian[0])
