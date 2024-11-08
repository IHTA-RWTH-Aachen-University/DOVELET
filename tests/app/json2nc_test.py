# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import numpy as np
import pyfar as pf
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import dovelet.application.json2nc as j2n


def test_main_valid_args(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_dir), "-o", str(output_file)])
    mocker.patch("dovelet.application.json2nc.read_prop_parameters", return_value=xr.Dataset())

    j2n.main()

    assert output_file.exists()


def test_main_output_is_directory(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_dir), "-o", str(output_dir)])

    with pytest.raises(ValueError, match="Output must be a file, not a directory"):
        j2n.main()


def test_main_input_is_not_directory(mocker, tmp_path):
    input_file = tmp_path / "input.json"
    input_file.touch()
    output_file = tmp_path / "output.nc"

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_file), "-o", str(output_file)])

    with pytest.raises(ValueError, match="Input must be a directory, not a file"):
        j2n.main()


def test_main_output_file_exists_without_force(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"
    output_file.touch()

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_dir), "-o", str(output_file)])

    with pytest.raises(FileExistsError, match="Output file already exists"):
        j2n.main()


def test_main_output_file_exists_with_force(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output.nc"
    output_file.touch()

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_dir), "-o", str(output_file), "-f"])
    mocker.patch("dovelet.application.json2nc.read_prop_parameters", return_value=xr.Dataset())

    j2n.main()

    assert output_file.exists()


def test_main_output_suffix_adapted(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_file = tmp_path / "output"

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_dir), "-o", str(output_file)])
    mocker.patch("dovelet.application.json2nc.read_prop_parameters", return_value=xr.Dataset())

    j2n.main()

    assert (tmp_path / "output.nc").exists()


def test_main_creates_output_directory(mocker, tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    output_file = output_dir / "output.nc"

    mocker.patch("sys.argv", ["json2nc.py", "-i", str(input_dir), "-o", str(output_file)])
    mocker.patch("dovelet.application.json2nc.read_prop_parameters", return_value=xr.Dataset())

    j2n.main()

    assert output_dir.exists()
    assert output_file.exists()


def test_read_prop_parameters(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    json_file = input_dir / "test.json"
    json_file.write_text(
        json.dumps(
            {
                "freq_vec": [1000.0],
                "sound_source_id": 1,
                "sound_receiver_id": 2,
                "path_id": {
                    "sound_source_id": 1,
                    "sound_receiver_id": 2,
                    "reflection_order": 1,
                    "diffraction_order": 1,
                    "spreading_loss": 0.0,
                    "diffraction_gain": 0.0,
                    "propagation_delay": 0.0,
                    "air_attenuation_third_octaves": [0.0],
                    "object_interaction_third_octaves": [0.0],
                    "object_interaction_third_octaves_phase": [0.0],
                    "source_wavefront_normal": [0.0, 0.0, 0.0],
                    "receiver_wavefront_normal": [0.0, 0.0, 0.0],
                    "position": [0.0, 0.0, 0.0],
                },
            }
        )
    )

    ds = j2n.read_prop_parameters(input_dir)

    assert isinstance(ds, xr.Dataset)
    assert "air_attenuation" in ds
    assert "object_interaction" in ds
    assert "object_interaction_phase" in ds


def test_read_prop_parameters_no_freq(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    json_file = input_dir / "test.json"
    json_file.write_text(
        json.dumps(
            {
                "sound_source_id": 1,
                "sound_receiver_id": 2,
                "path_id": {
                    "sound_source_id": 1,
                    "sound_receiver_id": 2,
                    "reflection_order": 1,
                    "diffraction_order": 1,
                    "spreading_loss": 0.0,
                    "diffraction_gain": 0.0,
                    "propagation_delay": 0.0,
                    "air_attenuation_third_octaves": [0.0],
                    "object_interaction_third_octaves": [0.0],
                    "object_interaction_third_octaves_phase": [0.0],
                    "source_wavefront_normal": [0.0, 0.0, 0.0],
                    "receiver_wavefront_normal": [0.0, 0.0, 0.0],
                    "position": [0.0, 0.0, 0.0],
                },
            }
        )
    )

    # also test input is a string
    ds = j2n.read_prop_parameters(str(input_dir))  # type: ignore

    assert isinstance(ds, xr.Dataset)
    assert "air_attenuation" in ds
    assert "object_interaction" in ds
    assert "object_interaction_phase" in ds
    assert "frequency" in ds
    desired_freq: np.ndarray = pf.dsp.filter.fractional_octave_frequencies(num_fractions=3)[0]  # type: ignore
    desired_freq = np.insert(desired_freq, 0, 20)
    assert_allclose(ds["frequency"].values, desired_freq)  # type: ignore


def test_read_prop_parameters_invalid_directory():
    with pytest.raises(ValueError, match="auralization_path must be a directory, not a file"):
        j2n.read_prop_parameters(Path("invalid_path"))


def test_read_prop_parameters_no_json_files(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    with pytest.raises(ValueError, match="must supply at least one object to concatenate"):
        j2n.read_prop_parameters(input_dir)
