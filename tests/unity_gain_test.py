# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from numpy.testing import assert_allclose

from dovelet.audio_processor.unity_gain import UnityGain


def test_unity_gain_raise_errors():
    ug = UnityGain(block_size=4)
    invalid_audio = np.array([[1.0, 0.5], [-0.5, -1.0]])
    with pytest.raises(ValueError, match=r"Audio input must have exactly one channel\."):
        ug.process(invalid_audio)


@pytest.mark.parametrize(("gain"), [1.0, 0.5, 0.0, -1.0, np.nan])
def test_unity_gain_process(gain):
    ug = UnityGain(block_size=4)
    ug.gain = gain
    audio_input = np.ones(4)
    output = ug.process(audio_input)
    assert_allclose(output, audio_input)


def test_unity_gain_process_ndim_2():
    ug = UnityGain(block_size=4)
    audio_input = np.ones((1, 4))
    output = ug.process(audio_input)
    assert_allclose(output, audio_input[0])
