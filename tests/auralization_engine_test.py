# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
import pytest

from dovelet.auralization_engine import AuralizationEngine
import dovelet.audio_processor as ap


def test_auralization_engine_warnings_and_errors(dummy_dataset):
    engine = AuralizationEngine()

    input_signal = pf.Signal(np.zeros((3, 3, 100)), 44100)

    with pytest.warns(
        UserWarning, match="Input audio must have a cdim of 1. Reshaping."
    ):
        with pytest.raises(
            ValueError,
            match="Number of sound sources does not match the number of input channels.",
        ):
            engine.auralize(input_signal, dummy_dataset, 256, 44100)

    input_signal = pf.Signal(np.zeros((4, 100)), 44100)
    with pytest.raises(
        ValueError,
        match="Number of sound sources does not match the number of input channels.",
    ):
        engine.auralize(input_signal, dummy_dataset, 256, 44100)


def test_auralization_engine_auralize(dummy_dataset, mocker):
    block_size = 256
    length = 4 * block_size
    sample_rate = 44100

    mocker.patch("dovelet.auralization_engine.ap.Pipeline.set_parameters")
    mocker.patch(
        "dovelet.auralization_engine.ap.Pipeline.process",
        return_value=np.zeros((block_size)),
    )

    engine = AuralizationEngine()

    input_signal = pf.Signal(np.zeros((1, length)), sample_rate)

    output = engine.auralize(input_signal, dummy_dataset, block_size, sample_rate)

    assert output.cshape == (2,)
    assert output.n_samples == length

    ap.Pipeline.set_parameters.assert_called()
    assert ap.Pipeline.set_parameters.call_count == 8  # 4 blocks * 2 sr_pairs
    ap.Pipeline.process.assert_called()
    assert ap.Pipeline.process.call_count == 8  # 4 blocks * 2 sr_pairs
