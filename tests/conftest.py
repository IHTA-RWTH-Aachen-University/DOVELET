# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import netCDF4  # this needs to be imported first  # noqa: F401
import numpy as np
import pyfar as pf
import pytest
import xarray as xr


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="Run slow tests")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="need '--runslow' option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def dummy_dataset() -> xr.Dataset:
    third_oct_center_frequencies, _ = pf.dsp.filter.fractional_octave_frequencies(  # type: ignore
        num_fractions=3, frequency_range=(20, 20e3)
    )
    third_oct_center_frequencies = np.insert(third_oct_center_frequencies, 0, 20, axis=0)  # type: ignore

    # Create a matrix of zeros with shape (4, 4, 4), then set the first element of the last dimension to one
    source_wavefront_rotation = np.zeros((4, 4, 4))
    source_wavefront_rotation[..., 0] = 1

    return xr.Dataset(
        {
            "sound_source_id": (["paths", "block"], np.ones((4, 4))),
            "sound_receiver_id": (
                ["paths", "block"],
                np.vstack((np.ones((2, 4)), 2 * np.ones((2, 4)))),
            ),
            "diffraction_gain": (["paths", "block"], np.ones((4, 4))),
            "spreading_loss": (
                ["paths", "block"],
                np.divide(np.arange(16), 8).reshape((4, 4)),
            ),
            "propagation_delay": (["paths", "block"], 5 * np.ones((4, 4))),
            "air_attenuation_third_octaves": (
                ["paths", "block", "frequency"],
                np.ones((4, 4, 31)),
            ),
            "object_interaction_third_octaves": (
                ["paths", "block", "frequency"],
                np.ones((4, 4, 31)),
            ),
            "reflection_order": (
                ["paths", "block"],
                np.array([[1, 0, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0], [2, 2, 2, 2]]),
            ),
            "diffraction_order": (
                ["paths", "block"],
                np.array([[0, 1, 0, 1], [np.nan, np.nan, np.nan, np.nan], [1, 1, 1, 1], [0, 0, 0, 0]]),
            ),
            "source_wavefront_rotation": (["paths", "block", "quaternion"], source_wavefront_rotation),
        },
        coords={
            "frequency": third_oct_center_frequencies,
            "vector": ["x", "y", "z"],
            "quaternion": ["w", "x", "y", "z"],
            "paths": ["s1r1_1", "s1r1_2", "s1r2_1", "s1r2_2"],
        },
    )
