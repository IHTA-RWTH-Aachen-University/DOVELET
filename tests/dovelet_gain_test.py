# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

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
