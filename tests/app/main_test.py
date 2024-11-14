# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
import pytest
import scipy

from dovelet.application.__main__ import DoveletConfig, main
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
