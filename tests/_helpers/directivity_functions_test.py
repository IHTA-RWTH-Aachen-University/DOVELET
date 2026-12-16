# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pyfar as pf
import pytest
import scipy.spatial.transform as spt
from numpy.testing import assert_array_almost_equal

from dovelet._helpers.directivity_functions import (
    DIRECTIVITY_CACHE,
    get_direction_from_orientation,
    get_directivity_from_orientation,
    interpolate_directivity,
)


def test_get_direction_from_orientation_invalid_input():
    with pytest.raises(ValueError, match=r"Orientation quaternion must be a 1D array of length 4\."):
        get_direction_from_orientation(np.array([1, 0, 0]))

    with pytest.raises(ValueError, match=r"Forward direction must be a 1D array of length 3\."):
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


def test_get_directivity_from_orientation_invalid_inputs():
    with pytest.raises(ValueError, match=r"Orientation quaternion must be a 1D array of length 4\."):
        get_directivity_from_orientation(np.array([1, 0, 0]), "")

    with pytest.raises(FileNotFoundError, match=r"Directivity file 'foo' does not exist\."):
        get_directivity_from_orientation(np.array([0, 0, 0, 0]), "foo")

    with pytest.raises(ValueError, match=r"Invalid type 'invalid'\. Must be 'source' or 'receiver'\."):
        get_directivity_from_orientation(
            np.array([0, 0, 0, 0]),
            directivity_file=Path(__file__),
            directivity_type="invalid",  # type: ignore
        )


def test_get_directivity_from_orientation_warnings(mocker):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            pf.signals.impulse(128),
            pf.Coordinates.from_cartesian(0, 0, 0),
            pf.Coordinates.from_cartesian(1, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    orientation = np.array([1.0, 0.0, 0.0, 0.0])

    with pytest.warns(UserWarning, match=r"Directivity for the source only defines a single receiver point\."):
        get_directivity_from_orientation(orientation, directivity_file=Path("source"), directivity_type="source")

    with pytest.warns(UserWarning, match=r"Directivity for the receiver only defines a single source point\."):
        get_directivity_from_orientation(orientation, directivity_file=Path("receiver"), directivity_type="receiver")


def test_get_directivity_from_orientation(mocker, request):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            pf.utils.concatenate_channels((pf.signals.impulse(128), pf.signals.impulse(128))),
            pf.Coordinates.from_cartesian(0, 0, 0),
            pf.Coordinates.from_cartesian([1, 1], 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    orientation = np.array([1.0, 0.0, 0.0, 0.0])
    result = get_directivity_from_orientation(orientation, directivity_file=Path(request.node.name))

    assert isinstance(result, pf.Signal)
    assert Path(request.node.name) in DIRECTIVITY_CACHE


def test_get_directivity_from_orientation_freqdata(mocker, request):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            pf.FrequencyData(
                np.ones(
                    (
                        2,
                        128,
                    )
                ),
                np.linspace(20, 20e3, 128),
            ),
            pf.Coordinates.from_cartesian(0, 0, 0),
            pf.Coordinates.from_cartesian([1, 1], 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    orientation = np.array([1.0, 0.0, 0.0, 0.0])
    result = get_directivity_from_orientation(orientation, directivity_file=Path(request.node.name))

    assert isinstance(result, pf.FrequencyData)
    assert Path(request.node.name) in DIRECTIVITY_CACHE


def test_get_directivity_from_orientation_hrtf(mocker, request):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            *pf.signals.files.head_related_impulse_responses(position="horizontal"),
            pf.Coordinates.from_cartesian(0, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    orientation = np.array([1.0, 0.0, 0.0, 0.0])
    result = get_directivity_from_orientation(
        orientation, directivity_file=Path(request.node.name), directivity_type="receiver"
    )

    assert isinstance(result, pf.Signal)
    assert Path(request.node.name) in DIRECTIVITY_CACHE

    energy = pf.dsp.energy(result)
    assert energy[0] == pytest.approx(energy[1], abs=0.5), "Energy of the two channels should be equal for HRTF data."

    # orientation with 90deg yaw
    orientation = spt.Rotation.from_euler("z", np.pi / 2).as_quat(scalar_first=True)
    result = get_directivity_from_orientation(
        orientation, directivity_file=Path(request.node.name), directivity_type="receiver"
    )

    assert isinstance(result, pf.Signal)
    assert Path(request.node.name) in DIRECTIVITY_CACHE

    energy = pf.dsp.energy(result)
    assert energy[0] > energy[1], "Energy of the left channel should be greater than the right channel."

    # orientation with 180deg yaw
    orientation = spt.Rotation.from_euler("z", np.pi).as_quat(scalar_first=True)
    result = get_directivity_from_orientation(
        orientation, directivity_file=Path(request.node.name), directivity_type="receiver"
    )

    assert isinstance(result, pf.Signal)
    assert Path(request.node.name) in DIRECTIVITY_CACHE

    energy = pf.dsp.energy(result)
    assert energy[0] == pytest.approx(energy[1], abs=0.5), "Energy of the two channels should be equal for HRTF data."

    # orientation with -90deg yaw
    orientation = spt.Rotation.from_euler("z", -np.pi / 2).as_quat(scalar_first=True)
    result = get_directivity_from_orientation(
        orientation, directivity_file=Path(request.node.name), directivity_type="receiver"
    )

    assert isinstance(result, pf.Signal)
    assert Path(request.node.name) in DIRECTIVITY_CACHE

    energy = pf.dsp.energy(result)
    assert energy[0] < energy[1], "Energy of the right channel should be greater than the left channel."


def test_interpolate_directivity():
    raw_data = pf.FrequencyData(np.random.rand(1, 30), pf.dsp.filter.fractional_octave_frequencies(num_fractions=3)[1])
    result = interpolate_directivity(raw_data, num_samples=1024, sampling_rate=44100)
    assert isinstance(result, pf.Signal)
    assert result.n_samples == 1024
    assert result.sampling_rate == 44100


def test_interpolate_directivity_with_oversampling():
    raw_data = pf.FrequencyData(np.random.rand(1, 30), pf.dsp.filter.fractional_octave_frequencies(num_fractions=3)[1])
    result = interpolate_directivity(raw_data, num_samples=1024, sampling_rate=44100, over_sampling_factor=2)
    assert isinstance(result, pf.Signal)
    assert result.n_samples == 1024
    assert result.sampling_rate == 44100
