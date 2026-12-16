# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pyfar as pf
import pytest
import scipy.spatial.transform as spt
import xarray as xr

from dovelet.spatialization.directivity import Directivity


def test_directivity_processor_initialization(mocker, request):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            *pf.signals.files.head_related_impulse_responses(position="horizontal"),
            pf.Coordinates.from_cartesian(0, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    spatialization = Directivity(256, 44100, Path(request.node.name))

    assert spatialization.block_size == 256
    assert spatialization.sample_rate == 44100
    assert spatialization.directivity_file == Path(request.node.name)
    assert spatialization.output_channels == 2
    assert spatialization.filter_initialized is False
    assert spatialization.filter.n_channels == 2


def test_directivity_processor_initialize_freq_data(mocker, request):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            pf.FrequencyData(np.ones((2, 3, 512)), frequencies=np.linspace(0, 22050, 512)),
            pf.Coordinates.from_cartesian([1, 1], 0, 0),
            pf.Coordinates.from_cartesian(0, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    spatialization = Directivity(256, 44100, Path(request.node.name))

    assert spatialization.block_size == 256
    assert spatialization.sample_rate == 44100
    assert spatialization.directivity_file == Path(request.node.name)
    assert spatialization.output_channels == 3
    assert spatialization.filter_initialized is False
    assert spatialization.filter.n_channels == 3


def test_directivity_processor_initialization_failures():
    with pytest.raises(ValueError, match=r"Directivity file must be provided for Directivity spatialization\."):
        Directivity(256, 44100, None)


def test_directivity_processor_process_error(mocker, request):
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            *pf.signals.files.head_related_impulse_responses(position="horizontal"),
            pf.Coordinates.from_cartesian(0, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    spatialization = Directivity(256, 44100, Path(request.node.name))

    with pytest.raises(
        NotImplementedError, match=r"Currently `receiver_wavefront_rotation` must be provided in the block slice\."
    ):
        spatialization.process(np.zeros((2, 256)), xr.Dataset())


def test_directivity_processor_process(mocker, request, plt):
    plt.saveas = "directivity_processor_process.png"
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            *pf.signals.files.head_related_impulse_responses(position="horizontal"),
            pf.Coordinates.from_cartesian(0, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    receiver_wavefront_rotation = np.zeros((4, 4))
    receiver_wavefront_rotation[0, :] = [1, 0, 0, 0]
    receiver_wavefront_rotation[1, :] = spt.Rotation.from_euler("z", 90, degrees=True).as_quat(scalar_first=True)
    receiver_wavefront_rotation[2, :] = spt.Rotation.from_euler("z", 135, degrees=True).as_quat(scalar_first=True)
    receiver_wavefront_rotation[3, :] = spt.Rotation.from_euler("z", 270, degrees=True).as_quat(scalar_first=True)

    dataset = xr.Dataset(
        {
            "receiver_wavefront_rotation": (["block", "quaternion"], receiver_wavefront_rotation),
        },
        coords={
            "quaternion": ["w", "x", "y", "z"],
        },
    )

    impulse = pf.signals.impulse(256)

    spatialization = Directivity(256, 44100, Path(request.node.name))

    block_output_1 = spatialization.process(impulse.time, dataset.sel(block=0))
    block_output_2 = spatialization.process(impulse.time, dataset.sel(block=1))
    block_output_3 = spatialization.process(impulse.time, dataset.sel(block=2))
    block_output_4 = spatialization.process(impulse.time, dataset.sel(block=3))

    fig, ax = plt.subplots(4, 1)
    fig.set_size_inches(8, 16)

    block_outputs = [block_output_1, block_output_2, block_output_3, block_output_4]
    for i, block_output in enumerate(block_outputs):
        ax[i].plot(block_output.T)
        ax[i].legend(["left", "right"])
        ax[i].grid()
        ax[i].set_xlabel("Sample [1]")
        ax[i].set_ylabel("Amplitude [1]")

    assert block_output_1.shape == (2, 256)
    assert np.max(np.abs(block_output_1[0, :])) == pytest.approx(np.max(np.abs(block_output_1[1, :])), abs=0.5)
    assert block_output_2.shape == (2, 256)
    assert np.max(np.abs(block_output_2[0, :])) > np.max(np.abs(block_output_2[1, :]))
    assert block_output_3.shape == (2, 256)
    assert np.max(np.abs(block_output_3[0, :])) > np.max(np.abs(block_output_3[1, :]))
    assert block_output_4.shape == (2, 256)
    assert np.max(np.abs(block_output_4[0, :])) < np.max(np.abs(block_output_4[1, :]))


def test_directivity_processor_process_freq_data(mocker, request, plt):
    plt.saveas = "directivity_processor_process.png"
    mocker.patch(
        "pyfar.io.read_sofa",
        return_value=(
            pf.FrequencyData(np.ones((2, 3, 64)), frequencies=np.linspace(0, 22050, 64)),
            pf.Coordinates.from_cartesian([1, 1], 0, 0),
            pf.Coordinates.from_cartesian(0, 0, 0),
        ),
    )
    mocker.patch("pathlib.Path.exists", return_value=True)

    receiver_wavefront_rotation = np.zeros((1, 4))
    receiver_wavefront_rotation[0, :] = [1, 0, 0, 0]

    dataset = xr.Dataset(
        {
            "receiver_wavefront_rotation": (["block", "quaternion"], receiver_wavefront_rotation),
        },
        coords={
            "quaternion": ["w", "x", "y", "z"],
        },
    )

    impulse = pf.signals.impulse(256)

    spatialization = Directivity(256, 44100, Path(request.node.name))

    block_output = spatialization.process(impulse.time, dataset.sel(block=0))

    assert block_output.shape == (3, 256)
