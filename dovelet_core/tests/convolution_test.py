import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

import dovelet_core as core


def test_properties_gain():
    convolver = core.UPConvolution(8, 16)

    new_gain = 3.141
    convolver.gain = new_gain

    assert convolver.gain == new_gain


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


def test_convolution():
    convolver = core.UPConvolution(8, 16)
    convolver.filter_exchange_function = core.UPConvolution.ExchangeFunction.SWITCH

    impulse = np.zeros(16)
    impulse[0] = 1

    convolver.set_impulse_response(impulse, False)

    block = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6], dtype=np.float32)

    result = convolver.process(block)

    assert_array_almost_equal(result, block)
