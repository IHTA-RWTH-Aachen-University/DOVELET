# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from numpy.testing import assert_allclose

from dovelet.audio_processor.dovelet_gain import DoveletGain
from dovelet_core import FadingFunction


@pytest.mark.parametrize(
    ("fading_function", "dovelet_function"),
    [
        ("linear", FadingFunction.LINEAR),
        ("cosine", FadingFunction.COSINE),
        ("cosine_square", FadingFunction.COSINE_SQUARE),
        ("quadratic", FadingFunction.QUADRATIC),
        ("cubic", FadingFunction.CUBIC),
        ("square_root", FadingFunction.SQUARE_ROOT),
        ("exponential", FadingFunction.EXPONENTIAL),
        ("logarithmic", FadingFunction.LOGARITHMIC),
    ],
)
def test_dovelet_gain_init_valid_fading_functions(fading_function, dovelet_function):
    dg = DoveletGain(block_size=1024, fading_function=fading_function)  # type: ignore
    assert dg._fading_function == dovelet_function
    assert dg._prev_gain is np.nan
    assert dg._nan_switch is True


def test_dovelet_gain_init_invalid_fading_function():
    with pytest.raises(ValueError, match="Invalid fading function 'invalid', must be one of"):
        DoveletGain(block_size=1024, fading_function="invalid")  # type: ignore


def test_dovelet_gain_init_default_values():
    dg = DoveletGain(block_size=1024)
    assert dg._fading_function == FadingFunction.COSINE_SQUARE
    assert dg._prev_gain is np.nan
    assert dg._nan_switch is True


def test_dovelet_gain_init_nan_switch():
    dg = DoveletGain(block_size=1024, nan_switch=False)
    assert dg._nan_switch is False


@pytest.mark.parametrize(
    ("audio_input", "pre_gain", "gain", "expected_output"),
    [
        (np.ones(4), 1.0, np.nan, np.zeros(4)),
        (np.ones(4), np.nan, 1.0, np.ones(4)),
        (np.ones(4), 1.0, 1.0, np.ones(4)),
        (np.ones(4), 1.0, 0.5, np.linspace(1.0, 0.5, 4)),
    ],
)
def test_dovelet_gain_process(audio_input, pre_gain, gain, expected_output):
    dg = DoveletGain(block_size=4, fading_function="linear")
    dg._prev_gain = pre_gain
    dg.gain = gain
    output = dg.process(audio_input)
    assert_allclose(output, expected_output)


def test_dovelet_gain_process_invalid_audio_input():
    dg = DoveletGain(block_size=4)
    invalid_audio = np.array([[1.0, 0.5], [-0.5, -1.0]])
    with pytest.raises(ValueError, match=r"Audio input must have exactly one channel\."):
        dg.process(invalid_audio)


def test_dovelet_gain_process_nan_switch_disabled():
    dg = DoveletGain(block_size=4, nan_switch=False, fading_function="linear")
    dg.gain = np.nan
    dg._prev_gain = 1.0
    audio_input = np.ones(4)
    output = dg.process(audio_input)
    expected = np.linspace(1.0, 0.0, 4)
    assert_allclose(output, expected)

    dg.gain = 1.0
    output = dg.process(audio_input)
    expected = np.linspace(0.0, 1.0, 4)
    assert_allclose(output, expected)


def test_dovelet_gain_process_ndim_2():
    dg = DoveletGain(block_size=4, fading_function="linear")
    audio_input = np.ones((1, 4))
    output = dg.process(audio_input)
    expected = np.zeros(4)
    assert_allclose(output, expected)


def test_dovelet_gain_process_prev_gain_set_correctly():
    dg = DoveletGain(block_size=4)
    dg.gain = np.random.rand()
    audio_input = np.ones(4)

    dg.process(audio_input)
    assert dg._prev_gain == dg.gain


def test_dovelet_gain_fadinglength_nan_disabled_fadeout():
    block_size = 16
    fading_length = 4
    dg = DoveletGain(block_size=16, fading_length=fading_length, nan_switch=False, fading_function="linear")
    dg.gain = np.nan
    dg._prev_gain = 1.0
    audio_input = np.ones(16)
    output = dg.process(audio_input)
    expected = np.concatenate([np.linspace(1.0, 0.0, fading_length), np.zeros(block_size - fading_length)])

    assert_allclose(output, expected)


def test_dovelet_gain_fadinglength_nan_disabled_fadein():
    block_size = 16
    fading_length = 4
    dg = DoveletGain(block_size=16, fading_length=fading_length, nan_switch=False, fading_function="linear")
    dg.gain = 1.0
    dg._prev_gain = np.nan
    audio_input = np.ones(16)
    output = dg.process(audio_input)
    expected = np.concatenate([np.linspace(0.0, 1.0, fading_length), np.ones(block_size - fading_length)])

    assert_allclose(output, expected)


def test_dovelet_gain_fadinglength_nan_disabled_fadeover():
    block_size = 16
    fading_length = 4
    dg = DoveletGain(block_size=16, fading_length=fading_length, nan_switch=False, fading_function="linear")
    dg.gain = 1.0
    dg._prev_gain = 0.5
    audio_input = np.ones(16)
    output = dg.process(audio_input)
    expected = np.concatenate([np.linspace(0.5, 1.0, fading_length), np.ones(block_size - fading_length)])

    assert_allclose(output, expected)


def test_dovelet_gain_fadinglength_nan_enabled_fadeover():
    block_size = 16
    fading_length = 4
    dg = DoveletGain(block_size=16, fading_length=fading_length, nan_switch=True, fading_function="linear")
    dg.gain = 1.0
    dg._prev_gain = 0.5
    audio_input = np.ones(16)
    output = dg.process(audio_input)
    expected = np.concatenate([np.linspace(0.5, 1.0, fading_length), np.ones(block_size - fading_length)])

    assert_allclose(output, expected)


def test_dovelet_gain_fadinglength_nan_enabled_switchinout():
    fading_length = 4
    dg = DoveletGain(block_size=16, fading_length=fading_length, nan_switch=True, fading_function="linear")
    dg.gain = 1.0
    dg._prev_gain = np.nan
    audio_input = np.ones(16)
    output = dg.process(audio_input)
    expected = np.ones(16)

    assert_allclose(output, expected)

    dg.gain = np.nan
    audio_input = np.ones(16)
    output = dg.process(audio_input)
    expected = np.zeros(16)

    assert_allclose(output, expected)
