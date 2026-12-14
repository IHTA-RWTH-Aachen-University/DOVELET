# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pyfar as pf
import pytest
from numpy.testing import assert_allclose

from dovelet.audio_processor.ihta_filter_bank import IHTAFilterBank
from dovelet.haiopy.buffer import SignalBuffer


def test_ihta_filterbank():
    block_size = 16
    signal_length = 6 * block_size
    sample_rate = 44100

    sine = pf.signals.sine(440, signal_length, sampling_rate=sample_rate)
    output = pf.Signal(np.zeros_like(sine.time), sampling_rate=sample_rate)
    buffer = SignalBuffer(block_size, sine)
    output_buffer = SignalBuffer(block_size, output)

    filter_processor = IHTAFilterBank(block_size, sample_rate, filter_realization="IIR")

    assert filter_processor.input_data_domain == "third_octave"

    magnitudes = np.zeros((6, 31))
    magnitudes[:3] = np.ones((3, 31))

    for idx, block in enumerate(buffer):
        filter_processor.filter_spec = magnitudes[idx]
        next(output_buffer)[:] = filter_processor.process(block)

    assert_allclose(np.mean(output.time[0, -3:]), 0, atol=1e-6)

    assert np.mean(output.time[0, :48]) != 0


@pytest.mark.parametrize("filter_realization", ["IIR", "FIR", "Burg4", "Burg10"])
def test_ihta_filter_bank_kwargs(filter_realization, mocker):
    mocker.patch(
        "dovelet.audio_processor.ihta_filter_bank.IHTAFilterBank.__init__",
        autospec=True,
        return_value=None,
    )

    arguments = {"filter_realization": filter_realization}

    IHTAFilterBank(128, 44100, **arguments)

    IHTAFilterBank.__init__.assert_called_once_with(
        mocker.ANY,
        128,
        44100,
        filter_realization,
    )


def test_ihta_filter_bank_kwargs_errors():
    IHTAFilterBank(128, 44100, "IIR")
    IHTAFilterBank(128, 44100, "FIR")
    IHTAFilterBank(128, 44100, "Burg4")
    IHTAFilterBank(128, 44100, "Burg10")

    with pytest.raises(
        ValueError, match=r"Invalid filter realization 'Invalid', must be one of 'IIR', 'FIR', 'Burg4', 'Burg10'\."
    ):
        IHTAFilterBank(128, 44100, "Invalid")  # type: ignore


def test_ihta_filter_bank_input_data_domain_is_ro():
    block_size = 128
    sample_rate = 44100

    filter_processor = IHTAFilterBank(block_size, sample_rate, filter_realization="IIR")

    with pytest.raises(AttributeError):
        filter_processor.input_data_domain = "time"  # type: ignore
