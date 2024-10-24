# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from dovelet.auralization_engine import AuralizationEngineConfig
from dovelet.application.__main__ import main, DoveletConfig
import pyfar as pf
import scipy
import numpy as np


@pytest.mark.slow
def test_main_app(resource_path_root, tmp_path):
    engine_config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    dovelet_config = DoveletConfig(
        name="test_run",
        input_audio=resource_path_root / "triangle_wave.wav",
        output_audio=tmp_path / "auralization.wav",
        block_size=256,
        sample_rate=44100,
        auralization_parameter_dataset=resource_path_root / "pynamic_test_scene.nc",
        engine_config=engine_config,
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
        np.sum(finished_auralization.time[0, :] ** 2)
        * np.sum(finished_auralization.time[0, :] ** 2)
    )
    correlation_normalized = correlation / normalization_factor

    correlation_max = np.max(np.abs(correlation_normalized))

    assert correlation_max > 0.95

    assert expected_auralization.n_samples == finished_auralization.n_samples

    mse_error = np.mean(
        (finished_auralization.time[0, :] - expected_auralization.time[0, :]) ** 2
    )

    assert mse_error < 0.2
