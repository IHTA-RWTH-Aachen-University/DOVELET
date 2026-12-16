# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyfar as pf
import pytest
import scipy

if TYPE_CHECKING:
    import xarray as xr

from dovelet.application.__main__ import DoveletConfig, main, write_output_audio
from dovelet.auralization_engine import AuralizationEngineConfig


def run_main_app(
    *,
    resource_path_root,
    tmp_path,
    plt,
    engine_config,
    correlation_test,
    mse_test,
    block_size_factor_test,
    input_dataset,
):
    block_size = 256

    dovelet_config = DoveletConfig(
        name="test_run",
        input_audio=resource_path_root / "triangle_wave.wav",
        output_audio=tmp_path / "auralization.wav",
        block_size=block_size,
        sample_rate=44100,
        auralization_parameter_dataset=resource_path_root / input_dataset,
        engine_config=engine_config,
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=tmp_path,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=None,
        diffraction_fading_blocks=0,
    )

    main(dovelet_config)

    finished_auralization = pf.io.read_audio(dovelet_config.output_audio)
    expected_auralization = pf.io.read_audio(resource_path_root / "auralization.wav")

    finished_auralization = pf.dsp.normalize(finished_auralization)
    expected_auralization = pf.dsp.normalize(expected_auralization)

    correlation = scipy.signal.correlate(
        finished_auralization.time[0, :], expected_auralization.time[0, :], mode="full"
    )
    normalization_factor = np.sqrt(
        np.sum(finished_auralization.time[0, :] ** 2) * np.sum(finished_auralization.time[0, :] ** 2)
    )
    correlation_normalized = correlation / normalization_factor

    correlation_max = np.max(np.abs(correlation_normalized))

    correlation_max_index = np.argmax(correlation_normalized) - finished_auralization.n_samples + 1

    expected_auralization = pf.dsp.time_shift(expected_auralization, correlation_max_index)

    squared_error = (finished_auralization.time[0, :] - expected_auralization.time[0, :]) ** 2

    fig, ax = plt.subplots(4, 1)
    fig.set_size_inches(8, 8)

    ax[0].plot(expected_auralization.time[0, :], label="Expected")
    ax[0].plot(finished_auralization.time[0, :], label="Finished")
    ax[0].legend()
    ax[0].grid()
    ax[0].set_xlabel("Sample [1]")
    ax[0].set_ylabel("Amplitude [1]")

    zoom_range = range(45500, 48000)
    ax[1].plot(zoom_range, expected_auralization.time[0, zoom_range], label="Expected")
    ax[1].plot(zoom_range, finished_auralization.time[0, zoom_range], label="Finished")
    ax[1].legend()
    ax[1].grid()
    ax[1].set_xlabel("Sample [1]")
    ax[1].set_ylabel("Amplitude [1]")

    ax[2].plot(
        np.arange(-expected_auralization.n_samples + 1, finished_auralization.n_samples),
        correlation_normalized,
        label="Correlation",
    )
    ax[2].grid()
    ax[2].set_xlabel("Sample [1]")
    ax[2].set_ylabel("Correlation [1]")

    ax[3].plot(squared_error)
    ax[3].grid()
    ax[3].set_xlabel("Sample [1]")
    ax[3].set_ylabel("Squared Error [1]")

    assert correlation_max > correlation_test

    assert expected_auralization.n_samples == finished_auralization.n_samples

    assert block_size_factor_test * block_size > np.abs(correlation_max_index)

    mse_error = np.mean(squared_error)

    assert mse_error < mse_test


@pytest.mark.slow
def test_main_app_va_equivalent(resource_path_root, tmp_path, plt):
    plt.saveas = "main_app_test_scene_aura_IHTAFilterBank.png"

    engine_config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )

    run_main_app(
        resource_path_root=resource_path_root,
        tmp_path=tmp_path,
        plt=plt,
        correlation_test=0.99,
        mse_test=0.5e-3,
        block_size_factor_test=1,
        input_dataset="pynamic_test_scene.nc",
        engine_config=engine_config,
    )


@pytest.mark.slow
def test_main_app_va_equivalent_with_dovelet_gain(resource_path_root, tmp_path, plt):
    plt.saveas = "main_app_test_scene_aura_IHTAFilterBank_DoveletGain.svg"

    engine_config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="DoveletGain",
        gain_processor_kwargs={"nan_switch": False},
    )

    run_main_app(
        resource_path_root=resource_path_root,
        tmp_path=tmp_path,
        plt=plt,
        correlation_test=0.99,
        mse_test=0.5e-3,
        block_size_factor_test=1,
        input_dataset="pynamic_test_scene.nc",
        engine_config=engine_config,
    )


@pytest.mark.slow
def test_main_app_fir_no_phase(resource_path_root, tmp_path, plt):
    plt.saveas = "main_app_test_scene_aura_IHTAConvolver.png"

    engine_config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )

    run_main_app(
        resource_path_root=resource_path_root,
        tmp_path=tmp_path,
        plt=plt,
        correlation_test=0.9,
        mse_test=1e-2,
        block_size_factor_test=2,
        input_dataset="pynamic_test_scene.nc",
        engine_config=engine_config,
    )


@pytest.mark.slow
def test_main_app_fir_with_phase(resource_path_root, tmp_path, plt):
    plt.saveas = "main_app_test_scene_aura_IHTAConvolver_with_phase.png"

    engine_config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="IHTAStatefulSmoothedGain",
        filter_processor_kwargs={"input_data_domain": "time"},
    )

    run_main_app(
        resource_path_root=resource_path_root,
        tmp_path=tmp_path,
        plt=plt,
        correlation_test=0.9,
        mse_test=1e-2,
        block_size_factor_test=2,
        input_dataset="pynamic_test_scene_w_phase.nc",
        engine_config=engine_config,
    )


@pytest.mark.slow
def test_main_app_new_pelican(resource_path_root, tmp_path, plt):
    plt.saveas = "main_app_wedge_pelican.png"

    engine_config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="DoveletGain",
        filter_processor_kwargs={"input_data_domain": "time"},
        source_directivity_mapping={0: resource_path_root / "test_directivity.sofa"},
    )

    block_size = 256

    dovelet_config = DoveletConfig(
        name="test_run",
        input_audio=resource_path_root / "triangle_wave.wav",
        output_audio=tmp_path / "auralization.wav",
        block_size=block_size,
        sample_rate=44100,
        auralization_parameter_dataset=resource_path_root / "wedge_scene_pelican.nc",
        engine_config=engine_config,
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=tmp_path,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=None,
        diffraction_fading_blocks=0,
    )

    main(dovelet_config)

    expected_auralization = pf.io.read_audio(resource_path_root / "wedge_aura.wav")
    if expected_auralization is None:
        msg = "Could not read expected auralization file"
        raise ValueError(msg)

    finished_auralization = pf.io.read_audio(dovelet_config.output_audio)
    if finished_auralization is None:
        msg = "Could not read finished auralization file"
        raise ValueError(msg)

    squared_error = (finished_auralization.time[0, :] - expected_auralization.time[0, :]) ** 2
    error = np.abs(expected_auralization.time[0, :]) - np.abs(finished_auralization.time[0, :])

    # apply a moving average to the two errors using numpy
    moving_average_window = block_size * 2
    error = np.convolve(error, np.ones(moving_average_window) / moving_average_window, mode="same")
    squared_error = np.convolve(squared_error, np.ones(moving_average_window) / moving_average_window, mode="same")

    fig, ax = plt.subplots(2, 1)
    fig.set_size_inches(8, 8)

    ax[0].plot(expected_auralization.time[0, :], label="Expected")
    ax[0].plot(finished_auralization.time[0, :], label="Finished")
    ax[0].legend()
    ax[0].grid()
    ax[0].set_xlabel("Sample [1]")
    ax[0].set_ylabel("Amplitude [1]")

    ax[1].plot(error, label="Difference")
    ax[1].plot(squared_error, label="Squared Error")
    ax[1].legend()
    ax[1].grid()
    ax[1].set_xlabel("Sample [1]")
    ax[1].set_ylabel("Amplitude [1]")

    plt.tight_layout()
    plt.show()

    assert pf.dsp.power(expected_auralization) > pf.dsp.power(finished_auralization)
    assert np.all(error > 0)
    assert np.all(squared_error > 0)


def test_main_app_input_audio_not_found(mocker):
    config = DoveletConfig(
        name="test_run",
        input_audio=Path("non_existing_file.wav"),
        output_audio=Path("output.wav"),
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=Path("auralization_parameters.nc"),
        engine_config=AuralizationEngineConfig(
            delay_processor_type="IHTASimoVDL",
            filter_processor_type="IHTAFilterBank",
            gain_processor_type="IHTAStatefulSmoothedGain",
        ),
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=None,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=None,
        diffraction_fading_blocks=0,
    )

    mocker.patch("dovelet.application.__main__.pf.io.read_audio", return_value=None)

    with pytest.raises(ValueError, match="Could not read audio file"):
        main(config)


@pytest.mark.parametrize(
    ("json_data", "store_raw"),
    [({"propagation_paths": []}, True), ({"propagation_paths": []}, False), ({"foo": "bar"}, True)],
)
def test_main_app_input_directory(mocker, tmp_path, json_data, store_raw):
    config = DoveletConfig(
        name="test_run",
        input_audio=Path("input.wav"),
        output_audio=Path("output.wav"),
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=tmp_path,
        engine_config=AuralizationEngineConfig(
            delay_processor_type="IHTASimoVDL",
            filter_processor_type="IHTAFilterBank",
            gain_processor_type="IHTAStatefulSmoothedGain",
        ),
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=store_raw,
        working_dir=tmp_path,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=None,
        diffraction_fading_blocks=0,
    )

    (tmp_path / "test_file.json").touch()

    mocker.patch(
        "dovelet.application.__main__.pf.io.read_audio", return_value=pf.Signal(np.zeros(1000), sampling_rate=44100)
    )

    json2nc_mock = mocker.patch("dovelet.application.__main__.json2nc")
    paths2nc_mock = mocker.patch("dovelet.application.__main__.paths2nc")
    mocker.patch("dovelet.application.__main__.json.load", return_value=json_data)
    mocker.patch("dovelet.application.__main__.xr.open_dataset", side_effect=Exception("test"))

    with pytest.raises(Exception, match="test"):
        main(config)

    if "propagation_paths" in json_data and store_raw:
        assert paths2nc_mock.called
        paths2nc_mock.assert_called_with(tmp_path, tmp_path / "propagation_parameters.nc", tmp_path / "aura_updates")
    elif "propagation_paths" in json_data and not store_raw:
        assert paths2nc_mock.called
        paths2nc_mock.assert_called_with(tmp_path, tmp_path / "propagation_parameters.nc", None)
    else:
        assert json2nc_mock.called
        json2nc_mock.assert_called_with(tmp_path, tmp_path / "propagation_parameters.nc")


def test_main_working_dir_none(mocker):
    config = DoveletConfig(
        name="test_run",
        input_audio=Path("input.wav"),
        output_audio=Path("output.wav"),
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=Path("auralization_parameters.nc"),
        engine_config=AuralizationEngineConfig(
            delay_processor_type="IHTASimoVDL",
            filter_processor_type="IHTAFilterBank",
            gain_processor_type="IHTAStatefulSmoothedGain",
        ),
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=None,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=None,
        diffraction_fading_blocks=0,
    )

    mocker.patch(
        "dovelet.application.__main__.pf.io.read_audio", return_value=pf.Signal(np.zeros(1000), sampling_rate=44100)
    )

    with pytest.raises(ValueError, match=r"Working directory must be specified\."):
        main(config)


def test_main_app_order_limiting(mocker, dummy_dataset, tmp_path):
    config = DoveletConfig(
        name="test_run",
        input_audio=Path("input.wav"),
        output_audio=Path("output.wav"),
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=Path("auralization_parameters.nc"),
        engine_config=AuralizationEngineConfig(
            delay_processor_type="IHTASimoVDL",
            filter_processor_type="IHTAFilterBank",
            gain_processor_type="IHTAStatefulSmoothedGain",
        ),
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=tmp_path,
        reflection_order=2,
        diffraction_order=0,
        combined_order=1,
        path_exclusion_regex=None,
        diffraction_fading_blocks=0,
    )

    mocker.patch(
        "dovelet.application.__main__.pf.io.read_audio", return_value=pf.Signal(np.zeros(1000), sampling_rate=44100)
    )
    mocker.patch("dovelet.application.__main__.xr.open_dataset", return_value=dummy_dataset)
    auralize_mock = mocker.patch(
        "dovelet.application.__main__.AuralizationEngine.auralize",
        return_value=pf.Signal(np.zeros(1000), sampling_rate=44100),
    )
    mocker.patch("dovelet.application.__main__.pf.io.write_audio")

    main(config)

    assert auralize_mock.called
    call_dataset: xr.Dataset = auralize_mock.call_args[1]["auralization_parameters_dataset"]  # type: ignore

    assert call_dataset["propagation_delay"].shape == (2, 4)
    np.testing.assert_array_equal(call_dataset["reflection_order"], np.array([[1, np.nan, 1, np.nan], [1, 1, 1, 1]]))
    np.testing.assert_array_equal(
        call_dataset["combined_order"], np.array([[1, np.nan, 1, np.nan], [np.nan, np.nan, np.nan, np.nan]])
    )


def test_main_app_path_exclusion(mocker, dummy_dataset, tmp_path):
    config = DoveletConfig(
        name="test_run",
        input_audio=Path("input.wav"),
        output_audio=Path("output.wav"),
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=Path("auralization_parameters.nc"),
        engine_config=AuralizationEngineConfig(
            delay_processor_type="IHTASimoVDL",
            filter_processor_type="IHTAFilterBank",
            gain_processor_type="IHTAStatefulSmoothedGain",
        ),
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=tmp_path,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=["s1r1.*"],
        diffraction_fading_blocks=0,
    )

    mocker.patch(
        "dovelet.application.__main__.pf.io.read_audio", return_value=pf.Signal(np.zeros(1000), sampling_rate=44100)
    )
    mocker.patch("dovelet.application.__main__.xr.open_dataset", return_value=dummy_dataset)
    auralize_mock = mocker.patch(
        "dovelet.application.__main__.AuralizationEngine.auralize",
        return_value=pf.Signal(np.zeros(1000), sampling_rate=44100),
    )
    mocker.patch("dovelet.application.__main__.pf.io.write_audio")

    main(config)

    assert auralize_mock.called
    call_dataset: xr.Dataset = auralize_mock.call_args[1]["auralization_parameters_dataset"]  # type: ignore

    assert call_dataset["paths"].values.tolist() == ["s1r2_1", "s1r2_2"]
    assert call_dataset["propagation_delay"].shape == (2, 4)


def test_main_app_diffraction_fading(mocker, dummy_dataset, tmp_path):
    config = DoveletConfig(
        name="test_run",
        input_audio=Path("input.wav"),
        output_audio=Path("output.wav"),
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=Path("auralization_parameters.nc"),
        engine_config=AuralizationEngineConfig(
            delay_processor_type="IHTASimoVDL",
            filter_processor_type="IHTAFilterBank",
            gain_processor_type="IHTAStatefulSmoothedGain",
        ),
        vdl_pre_fill_blocks=10,
        store_raw_auralization_parameters=False,
        working_dir=tmp_path,
        reflection_order=None,
        diffraction_order=None,
        combined_order=None,
        path_exclusion_regex=None,
        diffraction_fading_blocks=2,
    )

    mocker.patch(
        "dovelet.application.__main__.pf.io.read_audio", return_value=pf.Signal(np.zeros(1000), sampling_rate=44100)
    )
    mocker.patch("dovelet.application.__main__.xr.open_dataset", return_value=dummy_dataset)
    fading_mock = mocker.patch("dovelet.application.__main__.block_diffraction_fading", return_value=dummy_dataset)
    mocker.patch(
        "dovelet.application.__main__.AuralizationEngine.auralize",
        return_value=pf.Signal(np.zeros(1000), sampling_rate=44100),
    )
    mocker.patch("dovelet.application.__main__.pf.io.write_audio")

    main(config)

    assert fading_mock.called


def test_write_output_audio(mocker):
    mocker.patch("dovelet.application.__main__.pf.io.write_audio")

    signal = pf.Signal(np.zeros(1000), sampling_rate=44100)
    path = Path("output.wav")

    write_output_audio(signal, path, separate_sr_pairs=False)

    pf.io.write_audio.assert_called_once_with(signal, path, "FLOAT")


def test_write_output_audio_separate_sr_pairs(mocker):
    mocker.patch("dovelet.application.__main__.pf.io.write_audio")

    signal = pf.Signal(np.zeros((3, 5, 1000)), sampling_rate=44100)
    path = Path("output.wav")

    write_output_audio(signal, path, separate_sr_pairs=True)

    assert pf.io.write_audio.call_count == 3


def test_write_output_audio_unsupported_output_format():
    signal = pf.Signal(np.zeros(1000), sampling_rate=44100)
    path = Path("output.sofa")

    with pytest.raises(ValueError, match=r"Output format 'SOFA' not supported\."):
        write_output_audio(signal, path, separate_sr_pairs=False)
