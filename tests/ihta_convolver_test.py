# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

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
    assert conv.input_data_domain == "frequency"
    assert conv.exchange_function == "cosine_square"
    assert conv.fading_length == 8

    conv = IHTAConvolver(8, 44100, exchange_function="switch")
    assert conv.exchange_function == "switch"
    conv = IHTAConvolver(8, 44100, exchange_function="liNEAR") # type: ignore
    assert conv.exchange_function == "linear"
    conv = IHTAConvolver(8, 44100, exchange_function="cosine_Square")  # type: ignore
    assert conv.exchange_function == "cosine_square"

    conv = IHTAConvolver(8, 44100, input_data_domain="time")
    assert conv.input_data_domain == "time"

    convolver = IHTAConvolver(8, 44100, fading_length=16)
    assert convolver.convolver.fading_length == 16

