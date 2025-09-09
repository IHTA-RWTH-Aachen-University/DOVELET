# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dovelet.audio_processor.ihta_simovdl import IHTASimoVDL
from dovelet.haiopy.buffer import SignalBuffer


def test_ihta_simovdl():
    block_size = 16
    signal_length = 4 * block_size
    sample_rate = 44100
    num_output_channels = 3

    sine = pf.signals.sine(440, signal_length, sampling_rate=sample_rate)
    output = pf.Signal(np.zeros((num_output_channels, signal_length)), sampling_rate=sample_rate)
    buffer = SignalBuffer(block_size, sine)
    output_buffer = SignalBuffer(block_size, output)

    ihta = IHTASimoVDL(block_size, sample_rate)
    ihta.delays = np.array([0, 6, signal_length - block_size]) / sample_rate
    for block in buffer:
        next(output_buffer)[:] = ihta.process(block)

    expected_output = np.array(
        [
            sine.time[0],
            np.pad(sine.time[0], 6)[:signal_length],
            np.pad(sine.time[0], signal_length - block_size)[:signal_length],
        ],
        dtype=np.float32,
    )

    assert_array_equal(output.time, expected_output)


@pytest.mark.parametrize("algorithm", ["crossfade", "linear", "sinc", "spline"])
def test_ihta_simovdl_kwargs(algorithm, mocker):
    mocker.patch(
        "dovelet.audio_processor.ihta_simovdl.IHTASimoVDL.__init__",
        autospec=True,
        return_value=None,
    )

    arguments = {"algorithm": algorithm}

    IHTASimoVDL(128, 44100, **arguments)

    IHTASimoVDL.__init__.assert_called_once_with(
        mocker.ANY,
        128,
        44100,
        algorithm,
    )


def test_ihta_simovdl_kwargs_errros():
    IHTASimoVDL(128, 44100, "crossfade")
    IHTASimoVDL(128, 44100, "linear")
    IHTASimoVDL(128, 44100, "sinc")
    IHTASimoVDL(128, 44100, "spline")

    with pytest.raises(
        ValueError, match="Invalid algorithm 'invalid', must be one of 'crossfade', 'linear', 'sinc', 'spline'."
    ):
        IHTASimoVDL(128, 44100, "invalid")  # type: ignore


def test_ihta_simovdl_nan_switch_out():
    block_size = 16
    sample_rate = 44100
    delay = 5

    ihta = IHTASimoVDL(block_size, sample_rate)
    ihta.delays = np.array([delay]) / sample_rate
    audio = np.ones(block_size)

    output = ihta.process(audio)

    expected = np.concatenate([np.zeros((1, delay)), np.ones((1, block_size - delay))], axis=1)

    assert_array_equal(output, expected)

    ihta.delays = np.array([np.nan]) / sample_rate

    expected = np.zeros((1, block_size))
    output = ihta.process(audio)

    assert_array_equal(output, expected)


def test_ihta_simovdl_nan_hold1():
    block_size = 16
    sample_rate = 44100
    nan_hold = 1
    delay = 5

    ihta = IHTASimoVDL(block_size, sample_rate, nan_hold=nan_hold)
    ihta.nan_hold = nan_hold
    audio = np.ones(block_size)

    ihta.delays = np.array([delay]) / sample_rate
    output = ihta.process(audio)
    expected = np.concatenate([np.zeros((1, delay)), np.ones((1, block_size - delay))], axis=1)
    assert_allclose(output, expected, rtol=1e-3, atol=1e-6)

    ihta.delays = np.array([np.nan]) / sample_rate
    expected = np.ones((1, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected, rtol=1e-3, atol=1e-6)

    ihta.delays = np.array([np.nan]) / sample_rate
    expected = np.zeros((1, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected, rtol=1e-3, atol=1e-6)


def test_ihta_simovdl_nan_hold2():
    block_size = 16
    sample_rate = 44100
    nan_hold = 2
    delay = 5

    ihta = IHTASimoVDL(block_size, sample_rate, nan_hold=nan_hold)
    audio = np.ones(block_size)

    ihta.delays = np.array([delay]) / sample_rate
    output = ihta.process(audio)
    expected = np.concatenate([np.zeros((1, delay)), np.ones((1, block_size - delay))], axis=1)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan]) / sample_rate
    expected = np.ones((1, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan]) / sample_rate
    expected = np.ones((1, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan]) / sample_rate
    expected = np.zeros((1, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected)


def test_ihta_simovdl_nan_hold2_2channel():
    block_size = 16
    sample_rate = 44100
    nan_hold = 2
    delay_ch1 = 5
    delay_ch2 = 10

    ihta = IHTASimoVDL(block_size, sample_rate, nan_hold=nan_hold)
    audio = np.ones(block_size)

    ihta.delays = np.array([delay_ch1, delay_ch2]) / sample_rate
    output = ihta.process(audio)
    expected = np.array(
        [
            np.concatenate([np.zeros(delay_ch1), np.ones(block_size - delay_ch1)]),
            np.concatenate([np.zeros(delay_ch2), np.ones(block_size - delay_ch2)]),
        ]
    )
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.ones((1, block_size))
    expected = np.ones((2, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.ones((1, block_size))
    expected = np.ones((2, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.zeros((1, block_size))
    expected = np.zeros((2, block_size))
    output = ihta.process(audio)
    assert_allclose(output, expected)


def test_ihta_simovdl_nan_hold2_2channel_nan_block_reset():
    block_size = 16
    sample_rate = 44100
    nan_hold = 2
    delay_ch1 = 5
    delay_ch2 = 11

    ihta = IHTASimoVDL(block_size, sample_rate, nan_hold=nan_hold)
    audio = np.ones(block_size)

    ihta.delays = np.array([delay_ch1, delay_ch2]) / sample_rate
    output = ihta.process(audio)
    expected = np.array(
        [
            np.concatenate([np.zeros(delay_ch1), np.ones(block_size - delay_ch1)]),
            np.concatenate([np.zeros(delay_ch2), np.ones(block_size - delay_ch2)]),
        ]
    )
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.array([np.ones(block_size), np.ones(block_size)])
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.array([np.zeros(block_size), np.zeros(block_size)])
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    output = ihta.process(audio)
    assert_allclose(output, expected)

    # Both channels nan_blocks should hav been resetted now
    # Test sequence (- = expected output is 1; _ = expected output is 0; 1=Delay value not NaN; N=NaN)
    # CH1: -----_
    #      1N1NNN
    # CH2: _---__
    #      N1NNNN

    ihta.delays = np.array([delay_ch1, np.nan]) / sample_rate
    output = ihta.process(audio)
    expected = np.array([np.ones(block_size), np.zeros(block_size)])
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, delay_ch2]) / sample_rate
    output = ihta.process(audio)
    expected = np.array([np.ones(block_size), np.ones(block_size)])
    assert_allclose(output, expected)

    ihta.delays = np.array([delay_ch1, np.nan]) / sample_rate
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.array([np.ones(block_size), np.zeros(block_size)])
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    expected = np.array([np.zeros(block_size), np.zeros(block_size)])
    output = ihta.process(audio)
    assert_allclose(output, expected)

    ihta.delays = np.array([np.nan, np.nan]) / sample_rate
    output = ihta.process(audio)
    assert_allclose(output, expected)
