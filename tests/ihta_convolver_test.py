# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import re

import numpy as np
import pyfar as pf
import pytest
from numpy.testing import assert_allclose

from dovelet.audio_processor.ihta_convolver import IHTAConvolver
from dovelet.haiopy.buffer import SignalBuffer


def test_convolver_constructor_errors():
    with pytest.raises(
        ValueError,
        match="Invalid exchange function 'invalid', must be one of 'switch', 'linear', 'cosine_square'.",
    ):
        IHTAConvolver(8, 44100, exchange_function="invalid")  # type: ignore


def test_convolver_constructor_no_errors():
    conv = IHTAConvolver(8, 44100)
    assert conv.input_data_domain == "third_octave"
    assert conv.exchange_function == "cosine_square"
    assert conv.fading_length == 8

    conv = IHTAConvolver(8, 44100, exchange_function="switch")
    assert conv.exchange_function == "switch"
    conv = IHTAConvolver(8, 44100, exchange_function="liNEAR")  # type: ignore
    assert conv.exchange_function == "linear"
    conv = IHTAConvolver(8, 44100, exchange_function="cosine_Square")  # type: ignore
    assert conv.exchange_function == "cosine_square"

    conv = IHTAConvolver(8, 44100, input_data_domain="time")
    assert conv.input_data_domain == "time"
    conv = IHTAConvolver(8, 44100, input_data_domain="third_octave")
    assert conv.input_data_domain == "third_octave"
    conv = IHTAConvolver(8, 44100, input_data_domain="frequency")
    assert conv.input_data_domain == "frequency"

    convolver = IHTAConvolver(8, 44100, fading_length=16)
    assert convolver.convolver.fading_length == 16


def test_convolver_process_without_filter_spec():
    convolver = IHTAConvolver(8, 44100)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match="Filter must be set before processing."):
        convolver.process(audio)


def test_convolver_process_with_wrong_filter_spec():
    convolver = IHTAConvolver(8, 44100)
    convolver.filter_spec = [1, 2, 3]
    audio = np.random.randn(8)

    with pytest.raises(
        NotImplementedError, match="Filter representations other than numpy arrays are not supported yet."
    ):
        convolver.process(audio)


def test_convolver_process_with_wrong_input_domain():
    convolver = IHTAConvolver(8, 44100, input_data_domain="foo")  # type: ignore
    convolver.filter_spec = np.arange(8)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match="Unknown input data domain 'foo'."):
        convolver.process(audio)


def test_convolver_process_with_wrong_input_third_oct():
    convolver = IHTAConvolver(8, 44100, input_data_domain="third_octave")
    convolver.filter_spec = np.zeros(8)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match=re.escape("Filter arrays must have shape (1, 31).")):
        convolver.process(audio)


def test_convolver_process_with_wrong_input_freq_domain():
    convolver = IHTAConvolver(8, 44100, input_data_domain="frequency")
    convolver.filter_spec = np.zeros(8)
    audio = np.random.randn(8)

    with pytest.raises(NotImplementedError, match="Frequency domain filter spec is not supported yet."):
        convolver.process(audio)


def test_convolver_process_impulse_response_passed_correctly(mocker):
    convolver = IHTAConvolver(8, 44100, input_data_domain="time", max_filter_length=32)

    impulse_response = np.random.randn(32)

    mocker.patch("dovelet.audio_processor.ihta_convolver.UPConvolution.set_impulse_response")

    convolver.filter_spec = impulse_response

    audio = np.random.randn(8)

    convolver.process(audio)

    convolver.convolver.set_impulse_response.assert_called_once_with(impulse_response=impulse_response)

