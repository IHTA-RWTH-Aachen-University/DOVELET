# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
from numpy.testing import assert_array_equal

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
