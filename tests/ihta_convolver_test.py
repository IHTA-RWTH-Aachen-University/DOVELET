# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import re

import numpy as np
import pyfar as pf
import pytest
import scipy
from numpy.testing import assert_allclose

from dovelet.audio_processor.ihta_convolver import IHTAConvolver


def test_convolver_constructor_errors():
    with pytest.raises(
        ValueError,
        match=r"Invalid exchange function 'invalid', must be one of 'switch', 'linear', 'cosine_square'\.",
    ):
        IHTAConvolver(8, 44100, exchange_function="invalid")  # type: ignore


def test_convolver_constructor_no_errors():
    conv = IHTAConvolver(8, 44100)
    assert conv.input_data_domain == "third_octave"
    assert conv.exchange_function == "switch"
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

    conv = IHTAConvolver(8, 44100, max_filter_length=16)
    assert conv._max_filter_length == 16


def test_convolver_process_without_filter_spec():
    convolver = IHTAConvolver(8, 44100)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match=r"Filter must be set before processing\."):
        convolver.process(audio)


def test_convolver_process_with_wrong_filter_spec():
    convolver = IHTAConvolver(8, 44100)
    convolver.filter_spec = [1, 2, 3]
    audio = np.random.randn(8)

    with pytest.raises(
        NotImplementedError,
        match=r"Filter representations other than numpy arrays are not supported yet\.",
    ):
        convolver.process(audio)


def test_convolver_process_with_wrong_input_domain():
    convolver = IHTAConvolver(8, 44100, input_data_domain="foo")  # type: ignore
    convolver.filter_spec = np.arange(8)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match=r"Unknown input data domain 'foo'\."):
        convolver.process(audio)


def test_convolver_process_with_wrong_input_third_oct():
    convolver = IHTAConvolver(8, 44100, input_data_domain="third_octave")
    convolver.filter_spec = np.zeros(8)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match=re.escape("Filter arrays must have shape (1, 31).")):
        convolver.process(audio)


def test_convolver_process_input_channel_errors():
    convolver = IHTAConvolver(8, 44100, max_filter_length=8, input_data_domain="time")
    convolver.filter_spec = np.zeros(8)

    audio = np.random.randn(8, 2)

    with pytest.raises(ValueError, match=r"Audio input must have exactly one channel\."):
        convolver.process(audio)

    audio = np.random.randn(1, 8)

    output = convolver.process(audio)

    assert_allclose(output, np.zeros(8))


def test_convolver_process_with_input_freq_domain():
    convolver = IHTAConvolver(8, 44100, input_data_domain="frequency")
    convolver.filter_spec = np.zeros(8)
    audio = np.random.randn(8)

    with pytest.raises(ValueError, match=r"Filter arrays must be complex-valued\."):
        convolver.process(audio)

    convolver.filter_spec = np.zeros((1, 8), dtype=np.complex64)

    with pytest.raises(ValueError, match=r"Filter arrays must be 1D\."):
        convolver.process(audio)


def test_convolver_process_impulse_response_passed_correctly(mocker):
    convolver = IHTAConvolver(8, 44100, input_data_domain="time", max_filter_length=32)

    impulse_response = np.random.randn(32)

    mocker.patch("dovelet.audio_processor.ihta_convolver.UPConvolution.set_impulse_response")

    convolver.filter_spec = impulse_response

    audio = np.random.randn(8)

    convolver.process(audio)

    convolver.convolver.set_impulse_response.assert_called_once_with(
        impulse_response=impulse_response, smooth_changeover=False
    )


def test_convolver_process_third_oct_passed_correctly(mocker, plt):
    # settings
    plt.saveas = "third_oct_passed_correctly.svg"
    filter_length = 128

    # setup convolver
    convolver = IHTAConvolver(8, 44100, input_data_domain="third_octave", max_filter_length=filter_length)
    mocker.patch(
        "dovelet.audio_processor.ihta_convolver.UPConvolution.set_impulse_response",
        wraps=convolver.convolver.set_impulse_response,
    )

    # setup lowpass filter, this is the desired result
    impulse = pf.signals.impulse(filter_length)
    lowpass: pf.Signal = pf.dsp.filter.butterworth(impulse, 10, 1.5e3, btype="lowpass")  # type: ignore

    # prepare and set the filter spec for the convolver
    center_nominal, _ = pf.dsp.filter.fractional_octave_frequencies(num_fractions=3, frequency_range=(20, 20e3))  # type: ignore
    center_nominal = np.insert(center_nominal, 0, 20, axis=0)  # type: ignore
    indices = lowpass.find_nearest_frequency(center_nominal)
    magnitude = np.abs(lowpass.freq[0, indices])
    convolver.filter_spec = magnitude

    # process the convolver with an impulse
    result_audio = np.zeros(filter_length)
    audio = np.zeros(8)
    audio[0] = 1

    for i in range(filter_length // 8):
        if i == 1:
            audio[0] = 0
        result_audio[i * 8 : (i + 1) * 8] = convolver.process(audio)

    # check if the impulse response was passed correctly
    convolver.convolver.set_impulse_response.assert_called()

    call_argument = convolver.convolver.set_impulse_response.call_args_list[0][1]["impulse_response"]
    assert call_argument.shape == (filter_length,)

    actual = pf.Signal(data=call_argument, sampling_rate=44100, domain="time", n_samples=filter_length)
    measurement = pf.Signal(data=result_audio, sampling_rate=44100, domain="time", n_samples=filter_length)

    # Calculate correlation for actual and lowpass
    correlation = scipy.signal.correlate(actual.time[0, :], lowpass.time[0, :], mode="full")
    normalization_factor = np.sqrt(np.sum(actual.time[0, :] ** 2) * np.sum(lowpass.time[0, :] ** 2))
    correlation_normalized = correlation / normalization_factor

    correlation_max = np.max(np.abs(correlation_normalized))

    # Calculate correlation for measurement and lowpass
    correlation_measurement = scipy.signal.correlate(measurement.time[0, :], lowpass.time[0, :], mode="full")
    normalization_factor_measurement = np.sqrt(np.sum(measurement.time[0, :] ** 2) * np.sum(lowpass.time[0, :] ** 2))
    correlation_normalized_measurement = correlation_measurement / normalization_factor_measurement

    correlation_max_measurement = np.max(np.abs(correlation_normalized_measurement))

    fig, ax = plt.subplots(1, 3)
    fig.set_size_inches(20, 8)

    ax[0].plot(lowpass.time[0, :], label="desired")
    ax[0].plot(actual.time[0, :], label="actual")
    ax[0].plot(measurement.time[0, :], label="measurement")
    ax[0].legend()
    ax[0].grid()
    ax[0].set_xlabel("Sample [1]")
    ax[0].set_ylabel("Amplitude [1]")

    ax[1].plot(20 * np.log(np.abs(lowpass.freq[0, :])), label="desired")
    ax[1].plot(20 * np.log(np.abs(actual.freq[0, :])), label="actual")
    ax[1].plot(20 * np.log(np.abs(measurement.freq[0, :])), label="measurement")
    ax[1].legend()
    ax[1].grid()
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Frequency [Hz]")
    ax[1].set_ylabel("Amplitude [dB re 1]")

    ax[2].plot(np.arange(-actual.n_samples + 1, lowpass.n_samples), correlation_normalized, label="actual vs desired")
    ax[2].plot(
        np.arange(-actual.n_samples + 1, lowpass.n_samples),
        correlation_normalized_measurement,
        label="measurement vs desired",
    )
    ax[2].grid()
    ax[2].set_xlabel("Sample [1]")
    ax[2].set_ylabel("Correlation [1]")
    ax[2].legend()

    assert correlation_max > 0.99
    assert correlation_max_measurement > 0.99
    assert_allclose(np.abs(actual.freq[0, :]), np.abs(lowpass.freq[0, :]), atol=0.25)
    assert_allclose(np.abs(measurement.freq[0, :]), np.abs(lowpass.freq[0, :]), atol=0.25)

    # test for mean squared error
    mse_call = np.mean((np.abs(actual.freq[0, :]) - np.abs(lowpass.freq[0, :])) ** 2)
    mse_measurement = np.mean((np.abs(measurement.freq[0, :]) - np.abs(lowpass.freq[0, :])) ** 2)

    assert mse_call < 1e-3
    assert mse_measurement < 1e-3


def test_convolver_process_third_oct_passed_correctly_complex(mocker, plt):
    # settings
    plt.saveas = "third_oct_passed_correctly_complex.svg"
    filter_length = 128

    # setup convolver
    convolver = IHTAConvolver(8, 44100, input_data_domain="third_octave", max_filter_length=filter_length)
    mocker.patch(
        "dovelet.audio_processor.ihta_convolver.UPConvolution.set_impulse_response",
        wraps=convolver.convolver.set_impulse_response,
    )

    # setup lowpass filter, this is the desired result
    impulse = pf.signals.impulse(filter_length)
    lowpass: pf.Signal = pf.dsp.filter.butterworth(impulse, 10, 1.5e3, btype="lowpass")  # type: ignore

    # prepare and set the filter spec for the convolver
    center_nominal, _ = pf.dsp.filter.fractional_octave_frequencies(num_fractions=3, frequency_range=(20, 20e3))  # type: ignore
    center_nominal = np.insert(center_nominal, 0, 20, axis=0)  # type: ignore
    indices = lowpass.find_nearest_frequency(center_nominal)
    convolver.filter_spec = lowpass.freq[0, indices]

    # process the convolver with an impulse
    result_audio = np.zeros(filter_length)
    audio = np.zeros(8)
    audio[0] = 1

    for i in range(filter_length // 8):
        if i == 1:
            audio[0] = 0
        result_audio[i * 8 : (i + 1) * 8] = convolver.process(audio)

    # check if the impulse response was passed correctly
    convolver.convolver.set_impulse_response.assert_called()

    call_argument = convolver.convolver.set_impulse_response.call_args_list[0][1]["impulse_response"]
    assert call_argument.shape == (filter_length,)

    actual = pf.Signal(data=call_argument, sampling_rate=44100, domain="time", n_samples=filter_length)
    measurement = pf.Signal(data=result_audio, sampling_rate=44100, domain="time", n_samples=filter_length)

    # Calculate correlation for actual and lowpass
    correlation = scipy.signal.correlate(actual.time[0, :], lowpass.time[0, :], mode="full")
    normalization_factor = np.sqrt(np.sum(actual.time[0, :] ** 2) * np.sum(lowpass.time[0, :] ** 2))
    correlation_normalized = correlation / normalization_factor

    correlation_max = np.max(np.abs(correlation_normalized))

    # Calculate correlation for measurement and lowpass
    correlation_measurement = scipy.signal.correlate(measurement.time[0, :], lowpass.time[0, :], mode="full")
    normalization_factor_measurement = np.sqrt(np.sum(measurement.time[0, :] ** 2) * np.sum(lowpass.time[0, :] ** 2))
    correlation_normalized_measurement = correlation_measurement / normalization_factor_measurement

    correlation_max_measurement = np.max(np.abs(correlation_normalized_measurement))

    fig, ax = plt.subplots(2, 2)
    fig.set_size_inches(12, 12)

    ax[0, 0].plot(lowpass.time[0, :], label="desired")
    ax[0, 0].plot(actual.time[0, :], label="actual")
    ax[0, 0].plot(measurement.time[0, :], label="measurement")
    ax[0, 0].legend()
    ax[0, 0].grid()
    ax[0, 0].set_xlabel("Sample [1]")
    ax[0, 0].set_ylabel("Amplitude [1]")

    ax[0, 1].plot(20 * np.log(np.abs(lowpass.freq[0, :])), label="desired")
    ax[0, 1].plot(20 * np.log(np.abs(actual.freq[0, :])), label="actual")
    ax[0, 1].plot(20 * np.log(np.abs(measurement.freq[0, :])), label="measurement")
    ax[0, 1].legend()
    ax[0, 1].grid()
    ax[0, 1].set_xscale("log")
    ax[0, 1].set_xlabel("Frequency [Hz]")
    ax[0, 1].set_ylabel("Amplitude [dB re 1]")

    ax[1, 1].plot(np.unwrap(np.angle(lowpass.freq[0, :])), label="desired")
    ax[1, 1].plot(np.unwrap(np.angle(actual.freq[0, :])), label="actual")
    ax[1, 1].plot(np.unwrap(np.angle(measurement.freq[0, :])), label="measurement")
    ax[1, 1].legend()
    ax[1, 1].grid()
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_xlabel("Frequency [Hz]")
    ax[1, 1].set_ylabel("Phase [1]")

    ax[1, 0].plot(
        np.arange(-actual.n_samples + 1, lowpass.n_samples), correlation_normalized, label="actual vs desired"
    )
    ax[1, 0].plot(
        np.arange(-actual.n_samples + 1, lowpass.n_samples),
        correlation_normalized_measurement,
        label="measurement vs desired",
    )
    ax[1, 0].grid()
    ax[1, 0].set_xlabel("Sample [1]")
    ax[1, 0].set_ylabel("Correlation [1]")
    ax[1, 0].legend()

    assert correlation_max > 0.95
    assert correlation_max_measurement > 0.95
    assert_allclose(np.abs(actual.freq[0, :]), np.abs(lowpass.freq[0, :]), atol=0.25)
    assert_allclose(np.abs(measurement.freq[0, :]), np.abs(lowpass.freq[0, :]), atol=0.25)

    # test for mean squared error
    mse_call = np.mean((np.abs(actual.freq[0, :]) - np.abs(lowpass.freq[0, :])) ** 2)
    mse_measurement = np.mean((np.abs(measurement.freq[0, :]) - np.abs(lowpass.freq[0, :])) ** 2)

    assert mse_call < 1e-3
    assert mse_measurement < 1e-3


def test_convolver_process_freq_passed_correctly(mocker, plt):
    # settings
    plt.saveas = "freq_passed_correctly.svg"
    filter_length = 128

    # setup convolver
    convolver = IHTAConvolver(8, 44100, input_data_domain="frequency", max_filter_length=filter_length)
    mocker.patch(
        "dovelet.audio_processor.ihta_convolver.UPConvolution.set_impulse_response",
        wraps=convolver.convolver.set_impulse_response,
    )

    # setup lowpass filter, this is the desired result
    impulse = pf.signals.impulse(filter_length)
    lowpass: pf.Signal = pf.dsp.filter.butterworth(impulse, 10, 1.5e3, btype="lowpass")  # type: ignore

    # prepare and set the filter spec for the convolver
    convolver.filter_spec = lowpass.freq[0]

    # process the convolver with an impulse
    result_audio = np.zeros(filter_length)
    audio = np.zeros(8)
    audio[0] = 1

    for i in range(filter_length // 8):
        if i == 1:
            audio[0] = 0
        result_audio[i * 8 : (i + 1) * 8] = convolver.process(audio)

    # check if the impulse response was passed correctly
    convolver.convolver.set_impulse_response.assert_called()

    call_argument = convolver.convolver.set_impulse_response.call_args_list[0][1]["impulse_response"]
    assert call_argument.shape == (filter_length,)

    actual = pf.Signal(data=call_argument, sampling_rate=44100, domain="time", n_samples=filter_length)
    measurement = pf.Signal(data=result_audio, sampling_rate=44100, domain="time", n_samples=filter_length)

    # Calculate correlation for actual and lowpass
    correlation = scipy.signal.correlate(actual.time[0, :], lowpass.time[0, :], mode="full")
    normalization_factor = np.sqrt(np.sum(actual.time[0, :] ** 2) * np.sum(lowpass.time[0, :] ** 2))
    correlation_normalized = correlation / normalization_factor

    correlation_max = np.max(np.abs(correlation_normalized))

    # Calculate correlation for measurement and lowpass
    correlation_measurement = scipy.signal.correlate(measurement.time[0, :], lowpass.time[0, :], mode="full")
    normalization_factor_measurement = np.sqrt(np.sum(measurement.time[0, :] ** 2) * np.sum(lowpass.time[0, :] ** 2))
    correlation_normalized_measurement = correlation_measurement / normalization_factor_measurement

    correlation_max_measurement = np.max(np.abs(correlation_normalized_measurement))

    fig, ax = plt.subplots(2, 2)
    fig.set_size_inches(12, 12)

    ax[0, 0].plot(lowpass.time[0, :], label="desired")
    ax[0, 0].plot(actual.time[0, :], label="actual")
    ax[0, 0].plot(measurement.time[0, :], label="measurement")
    ax[0, 0].legend()
    ax[0, 0].grid()
    ax[0, 0].set_xlabel("Sample [1]")
    ax[0, 0].set_ylabel("Amplitude [1]")

    ax[0, 1].plot(20 * np.log(np.abs(lowpass.freq[0, :])), label="desired")
    ax[0, 1].plot(20 * np.log(np.abs(actual.freq[0, :])), label="actual")
    ax[0, 1].plot(20 * np.log(np.abs(measurement.freq[0, :])), label="measurement")
    ax[0, 1].legend()
    ax[0, 1].grid()
    ax[0, 1].set_xscale("log")
    ax[0, 1].set_xlabel("Frequency [Hz]")
    ax[0, 1].set_ylabel("Amplitude [dB re 1]")

    ax[1, 1].plot(np.unwrap(np.angle(lowpass.freq[0, :])), label="desired")
    ax[1, 1].plot(np.unwrap(np.angle(actual.freq[0, :])), label="actual")
    ax[1, 1].plot(np.unwrap(np.angle(measurement.freq[0, :])), label="measurement")
    ax[1, 1].legend()
    ax[1, 1].grid()
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_xlabel("Frequency [Hz]")
    ax[1, 1].set_ylabel("Phase [1]")

    ax[1, 0].plot(
        np.arange(-actual.n_samples + 1, lowpass.n_samples), correlation_normalized, label="actual vs desired"
    )
    ax[1, 0].plot(
        np.arange(-actual.n_samples + 1, lowpass.n_samples),
        correlation_normalized_measurement,
        label="measurement vs desired",
    )
    ax[1, 0].grid()
    ax[1, 0].set_xlabel("Sample [1]")
    ax[1, 0].set_ylabel("Correlation [1]")
    ax[1, 0].legend()

    assert correlation_max > 0.99
    assert correlation_max_measurement > 0.99
    assert_allclose(np.abs(actual.freq[0, :]), np.abs(lowpass.freq[0, :]), atol=0.25)
    assert_allclose(np.abs(measurement.freq[0, :]), np.abs(lowpass.freq[0, :]), atol=0.25)

    # test for mean squared error
    mse_call = np.mean((np.abs(actual.freq[0, :]) - np.abs(lowpass.freq[0, :])) ** 2)
    mse_measurement = np.mean((np.abs(measurement.freq[0, :]) - np.abs(lowpass.freq[0, :])) ** 2)

    assert mse_call < 1e-5
    assert mse_measurement < 1e-5


def test_convolver_no_fading(plt):
    plt.saveas = "convolver_no_fading.svg"

    block_length = 16
    filter_length = block_length // 2
    convolver = IHTAConvolver(
        block_length,
        44100,
        input_data_domain="time",
        # exchange_function="linear", # linear exchange did not work. See issue #15
        max_filter_length=filter_length,
        fading_length=filter_length,
    )
    impulse = np.zeros(filter_length)
    impulse[0] = 1
    convolver.filter_spec = impulse

    audio = np.ones(block_length)

    result = convolver.process(audio)

    assert_allclose(result, audio, rtol=1e-5)

    impulse[0] = 0.5
    convolver.filter_spec = impulse

    result = convolver.process(audio)

    expected = np.concatenate(
        [np.cos(np.linspace(0, np.pi / 2, filter_length + 1)) ** 2 * 0.5 + 0.5, 0.5 * np.ones(filter_length - 1)]
    )
    # expected = np.concatenate(
    #     [np.linspace(1, .5 , filter_length + 1), 0.5 * np.ones(filter_length - 1)]
    # ) # expected linear fade

    fig, ax = plt.subplots(1, 1)
    fig.set_size_inches(8, 8)

    ax.plot(result, label="actual")
    ax.plot(expected, label="expected")
    ax.legend()

    assert_allclose(result, expected, rtol=1e-5)


def test_convolver_auto_fading_disabled(plt):
    plt.saveas = "convolver_no_fading.svg"

    block_length = 16
    filter_length = block_length // 2
    convolver = IHTAConvolver(
        block_length,
        44100,
        input_data_domain="time",
        max_filter_length=filter_length,
        fading_length=filter_length,
        auto_switch=False,
    )
    impulse = np.zeros(filter_length)
    impulse[0] = 1
    convolver.filter_spec = impulse

    audio = np.ones(block_length)

    result = convolver.process(audio)

    expected = np.concatenate(
        [(1 - np.cos(np.linspace(0, np.pi / 2, filter_length + 1)) ** 2), np.ones(filter_length - 1)]
    )

    assert_allclose(result, expected, rtol=1e-5)


def test_convolver_fading_nan_input(plt):
    plt.saveas = "convolver_fading_nan_input.svg"

    block_length = 16
    filter_length = block_length // 2
    fading_length = filter_length // 2
    convolver = IHTAConvolver(
        block_length,
        44100,
        input_data_domain="time",
        max_filter_length=filter_length,
        fading_length=fading_length,
        exchange_function="cosine_square",
        auto_switch=False,
    )
    impulse = np.zeros(filter_length)
    impulse[0] = 1
    convolver.filter_spec = impulse

    audio = np.ones(block_length)

    expected = np.concatenate(
        [1 - np.cos(np.linspace(0, np.pi / 2, fading_length + 1)) ** 2, np.ones(block_length - fading_length - 1)]
    )
    result = convolver.process(audio)

    assert_allclose(result, expected, rtol=1e-5)

    impulse[:] = np.nan
    convolver.filter_spec = impulse

    result = convolver.process(audio)

    expected = np.concatenate(
        [np.cos(np.linspace(0, np.pi / 2, fading_length + 1)) ** 2, np.zeros(block_length - fading_length - 1)]
    )

    fig, ax = plt.subplots(1, 1)
    fig.set_size_inches(8, 8)

    ax.plot(result, label="actual")
    ax.plot(expected, label="expected")
    ax.legend()

    assert_allclose(result, expected, rtol=1e-3, atol=1e-6)


def test_convolver_fading_nan_input_with_auto_switch(plt):
    plt.saveas = "convolver_nan_input_with_auto_switch.svg"

    block_length = 16
    filter_length = block_length // 2
    fading_length = filter_length // 2
    convolver = IHTAConvolver(
        block_length,
        44100,
        input_data_domain="time",
        max_filter_length=filter_length,
        fading_length=fading_length,
        exchange_function="cosine_square",
        auto_switch=True,
    )
    impulse = np.zeros(filter_length)
    impulse[0] = 1
    convolver.filter_spec = impulse

    audio = np.ones(block_length)

    result = convolver.process(audio)

    expected = np.ones(block_length)

    assert_allclose(result, expected, rtol=1e-3, atol=1e-6)

    impulse[0] = 0.5
    convolver.filter_spec = impulse

    result = convolver.process(audio)

    expected = np.concatenate(
        [
            np.cos(np.linspace(0, np.pi / 2, fading_length + 1)) ** 2 * 0.5 + 0.5,
            np.ones(block_length - fading_length - 1) * 0.5,
        ]
    )

    assert_allclose(result, expected, rtol=1e-3, atol=1e-6)

    impulse[:] = np.nan
    convolver.filter_spec = impulse

    result = convolver.process(audio)

    expected = np.zeros(block_length)

    fig, ax = plt.subplots(1, 1)
    fig.set_size_inches(8, 8)

    ax.legend()

    assert_allclose(result, expected, rtol=1e-3, atol=1e-6)


def test_convolver_fading_filter_to_filter(plt):
    plt.saveas = "convolver_fading_filter_to_filter.svg"

    block_length = 16
    filter_length = block_length // 2
    fading_length = filter_length // 2
    convolver = IHTAConvolver(
        block_length,
        44100,
        input_data_domain="time",
        max_filter_length=filter_length,
        fading_length=fading_length,
        exchange_function="cosine_square",
        auto_switch=False,
    )
    impulse = np.zeros(filter_length)
    impulse[0] = 1
    convolver.filter_spec = impulse

    audio = np.ones(block_length)

    result = convolver.process(audio)

    impulse[0] = 0.5
    convolver.filter_spec = impulse

    result = convolver.process(audio)

    expected = np.concatenate(
        [
            np.cos(np.linspace(0, np.pi / 2, fading_length + 1)) ** 2 * 0.5 + 0.5,
            np.ones(block_length - fading_length - 1) * 0.5,
        ]
    )

    fig, ax = plt.subplots(1, 1)
    fig.set_size_inches(8, 8)

    ax.plot(result, label="actual")
    ax.plot(expected, label="expected")
    ax.legend()

    assert_allclose(result, expected, rtol=1e-3, atol=1e-6)
