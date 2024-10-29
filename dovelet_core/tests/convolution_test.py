import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

import dovelet_core as core


def test_properties_gain():
    convolver = core.UPConvolution(8, 16)

    new_gain = 3.141
    convolver.set_gain(new_gain, True)

    assert pytest.approx(convolver.gain) == new_gain


@pytest.mark.parametrize(
    "length",
    [32, 64, 42],
)
def test_properties_fade_length(length):
    convolver = core.UPConvolution(8, 16)

    convolver.fading_length = length

    assert convolver.fading_length == length


@pytest.mark.parametrize(
    "fade_function",
    [
        core.UPConvolution.ExchangeFunction.SWITCH,
        core.UPConvolution.ExchangeFunction.LINEAR,
        core.UPConvolution.ExchangeFunction.COSINE_SQUARE,
    ],
)
def test_properties_fade_function(fade_function):
    convolver = core.UPConvolution(8, 16)

    convolver.filter_exchange_function = fade_function

    assert convolver.filter_exchange_function == fade_function


def test_convolution_dirac():
    convolver = core.UPConvolution(8, 16)
    convolver.filter_exchange_function = core.UPConvolution.ExchangeFunction.SWITCH

    impulse = np.zeros(16)
    impulse[0] = 1

    convolver.set_impulse_response(impulse, False)

    block = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6], dtype=np.float32)

    result = convolver.process(block)

    assert_array_almost_equal(result, block)


def test_convolution_zero():
    convolver = core.UPConvolution(8, 16)
    convolver.filter_exchange_function = core.UPConvolution.ExchangeFunction.SWITCH

    zero_filter = np.zeros(16)

    convolver.set_impulse_response(zero_filter, False)

    block = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6], dtype=np.float32)

    result = convolver.process(block)

    assert_array_almost_equal(result, np.zeros(8))


def test_convolution_impulse_measurement():
    convolver = core.UPConvolution(8, 16)
    convolver.filter_exchange_function = core.UPConvolution.ExchangeFunction.SWITCH

    impulse_response = np.array(
        [
            0.0,
            0.0,
            1.0,
            -0.2,
            0.1,
            0.2,
            -0.1,
            0.5,
            0.1,
            0.05,
            0.1,
            0.05,
            0.1,
            0.05,
            0.1,
            0.05,
        ],
        dtype=np.float32,
    )

    convolver.set_impulse_response(impulse_response, False)

    block = np.zeros(16)
    block[0] = 1

    result = convolver.process(block)

    assert_array_almost_equal(result, impulse_response[:8])
