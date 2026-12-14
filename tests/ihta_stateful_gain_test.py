# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
import pytest
from numpy.testing import assert_allclose

from dovelet.audio_processor.ihta_stateful_gain import IHTAStatefulSmoothedGain
from dovelet.haiopy.buffer import SignalBuffer


def test_ihta_stateful_gain():
    block_size = 16
    signal_length = 4 * block_size
    sample_rate = 44100

    sine = pf.signals.sine(440, signal_length, sampling_rate=sample_rate)
    output = pf.Signal(np.zeros_like(sine.time), sampling_rate=sample_rate)
    buffer = SignalBuffer(block_size, sine)
    output_buffer = SignalBuffer(block_size, output)

    gain_processor = IHTAStatefulSmoothedGain(block_size, fading_mode="linear")

    gains = np.array([0, 1, 1, 0.5, -1])  # first element is the initial gain

    for idx, block in enumerate(buffer):
        gain_processor.gain = gains[idx + 1]
        next(output_buffer)[:] = gain_processor.process(block)

    # take the gains array and interpolate linearly to get the expected output
    expected_gain = np.interp(
        np.arange(signal_length),
        np.arange(0, signal_length + block_size, block_size),
        gains,
    )
    expected_output = sine.time[0] * expected_gain
    expected_output = np.array([expected_output], dtype=np.float32)

    assert_allclose(output.time, expected_output, rtol=float(10 * np.finfo(np.float32).eps))


@pytest.mark.parametrize("fading_mode", ["linear", "cosine_square"])
def test_ihta_stateful_gain_kwargs(fading_mode, mocker):
    mocker.patch(
        "dovelet.audio_processor.ihta_stateful_gain.IHTAStatefulSmoothedGain.__init__",
        autospec=True,
        return_value=None,
    )

    arguments = {"fading_mode": fading_mode}

    IHTAStatefulSmoothedGain(128, **arguments)

    IHTAStatefulSmoothedGain.__init__.assert_called_once_with(
        mocker.ANY,
        128,
        fading_mode,
    )


def test_ihta_stateful_gain_kwargs_errors():
    IHTAStatefulSmoothedGain(128, "linear")
    IHTAStatefulSmoothedGain(128, "cosine_square")

    with pytest.raises(
        ValueError,
        match=r"Invalid fading mode 'invalid_fading_mode', must be one of 'linear' or 'cosine_square'\.",
    ):
        IHTAStatefulSmoothedGain(128, "invalid_fading_mode")  # type: ignore
