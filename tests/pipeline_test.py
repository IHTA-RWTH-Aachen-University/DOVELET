# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy

import numpy as np
import pytest

import dovelet.audio_processor as ap
from dovelet.audio_processor.base import DelayProcessor, FilterProcessor, GainProcessor
from dovelet.audio_processor.pipeline import Pipeline


def test_pipeline_raises_errors():
    with pytest.raises(TypeError, match="delay_processor must be a subclass of DelayProcessor"):
        Pipeline(512, 44100, int, int, int)  # type: ignore

    with pytest.raises(TypeError, match="filter_processor must be a subclass of FilterProcessor"):
        Pipeline(512, 44100, ap.IHTASimoVDL, int, int)  # type: ignore

    with pytest.raises(TypeError, match="gain_processor must be a subclass of GainProcessor"):
        Pipeline(512, 44100, ap.IHTASimoVDL, ap.IHTAFilterBank, int)  # type: ignore

    with pytest.raises(TypeError, match=r"The type .*? cannot be instantiated\."):
        Pipeline(512, 44100, DelayProcessor, ap.IHTAFilterBank, ap.IHTAStatefulSmoothedGain)  # type: ignore

    with pytest.raises(TypeError, match=r"The type .*? cannot be instantiated\."):
        Pipeline(512, 44100, ap.IHTASimoVDL, FilterProcessor, ap.IHTAStatefulSmoothedGain)

    with pytest.raises(TypeError, match=r"The type .*? cannot be instantiated\."):
        Pipeline(512, 44100, ap.IHTASimoVDL, ap.IHTAFilterBank, GainProcessor)


def test_constructor_parameters_are_handled_correct():
    block_size = 512
    sample_rate = 44100

    pipeline = ap.Pipeline(
        block_size,
        sample_rate,
        ap.IHTASimoVDL,
        ap.IHTAFilterBank,
        ap.IHTAStatefulSmoothedGain,
    )

    assert pipeline._delay_processor_type == ap.IHTASimoVDL
    assert pipeline._filter_processor_type == ap.IHTAFilterBank
    assert pipeline._gain_processor_type == ap.IHTAStatefulSmoothedGain

    assert pipeline.block_size == block_size
    assert pipeline.sample_rate == sample_rate

    assert isinstance(pipeline._delay_processor, ap.IHTASimoVDL)


def test_aura_parameters_are_handled_correctly():
    block_size = 512
    sample_rate = 44100

    def compare_auralization_parameters(
        a: dict[str, ap.AuralizationParameters], b: dict[str, ap.AuralizationParameters]
    ) -> None:
        assert len(a) == len(b), f"Length mismatch: {len(a)} != {len(b)}"

        for key, a_value in a.items():
            assert key in b, f"Key {key} not found in second dictionary"
            assert a_value.delay == b[key].delay, f"Delay mismatch for key {key}: {a_value.delay} != {b[key].delay}"
            assert a_value.gain == b[key].gain, f"Gain mismatch for key {key}: {a_value.gain} != {b[key].gain}"
            assert np.array_equal(a_value.filter, b[key].filter), f"Filter mismatch for key {key}"

    pipeline = ap.Pipeline(
        block_size,
        sample_rate,
        ap.IHTASimoVDL,
        ap.IHTAFilterBank,
        ap.IHTAStatefulSmoothedGain,
    )

    parameters = {"path1": ap.AuralizationParameters(0.1, 1.0, np.ones(31))}

    pipeline.set_parameters(parameters)

    assert pipeline._prev_auralization_parameters == {}
    compare_auralization_parameters(pipeline._auralization_parameters, parameters)
    assert pipeline._path_order == ["path1"]
    assert pipeline._path_dsp_map != {}
    path_1_dsp = pipeline._path_dsp_map["path1"]
    assert isinstance(path_1_dsp[0], ap.IHTAFilterBank)
    assert isinstance(path_1_dsp[1], ap.IHTAStatefulSmoothedGain)

    prev_parameters = deepcopy(parameters)
    parameters["path2"] = ap.AuralizationParameters(2, 4, np.zeros(31))

    pipeline.set_parameters(parameters)

    compare_auralization_parameters(pipeline._prev_auralization_parameters, prev_parameters)
    compare_auralization_parameters(pipeline._auralization_parameters, parameters)
    assert pipeline._path_order == ["path1", "path2"]
    assert pipeline._path_dsp_map != {}
    path_2_dsp = pipeline._path_dsp_map["path2"]
    assert isinstance(path_2_dsp[0], ap.IHTAFilterBank)
    assert isinstance(path_2_dsp[1], ap.IHTAStatefulSmoothedGain)


def test_processing():
    block_size = 512
    sample_rate = 44100

    pipeline = ap.Pipeline(
        block_size,
        sample_rate,
        ap.IHTASimoVDL,
        ap.IHTAFilterBank,
        ap.IHTAStatefulSmoothedGain,
    )

    audio_input = np.zeros(block_size)
    audio_input[0] = 1.0

    parameters = {"path1": ap.AuralizationParameters(0, 1.0, np.ones(31))}
    pipeline.set_parameters(parameters)

    result = pipeline.process(audio_input, combine=False)
    assert result.shape == (1, block_size)

    parameters["path2"] = ap.AuralizationParameters(50 / sample_rate, 0.5, np.ones(31))
    pipeline.set_parameters(parameters)

    result = pipeline.process(audio_input, combine=False)
    assert result.shape == (2, block_size)

    result = pipeline.process(audio_input, combine=False)
    assert result.shape == (2, block_size)

    result = np.abs(result)
    max_value = np.max(result, axis=1)
    max_index = np.argmax(result, axis=1)

    assert max_value[0] > max_value[1]
    assert max_index[0] < max_index[1]

    result = pipeline.process(audio_input, combine=True)

    assert result.shape == (block_size,)


def test_pipeline_pass_kwargs(mocker):
    block_size = 512
    sample_rate = 44100

    mocker.patch("dovelet.audio_processor.ihta_simovdl.IHTASimoVDL.__init__", return_value=None, autospec=True)
    mocker.patch(
        "dovelet.audio_processor.ihta_stateful_gain.IHTAStatefulSmoothedGain.__init__", return_value=None, autospec=True
    )
    mocker.patch("dovelet.audio_processor.ihta_filter_bank.IHTAFilterBank.__init__", return_value=None, autospec=True)

    pipeline = ap.Pipeline(
        block_size,
        sample_rate,
        ap.IHTASimoVDL,
        ap.IHTAFilterBank,
        ap.IHTAStatefulSmoothedGain,
        delay_processor_kwargs={"algorithm": "sinc"},
        filter_processor_kwargs={"filter_realization": "FIR"},
        gain_processor_kwargs={"fading_mode": "linear"},
    )

    assert pipeline._delay_processor_kwargs == {"algorithm": "sinc"}
    assert pipeline._filter_processor_kwargs == {"filter_realization": "FIR"}
    assert pipeline._gain_processor_kwargs == {"fading_mode": "linear"}

    ap.IHTASimoVDL.__init__.assert_called_with(mocker.ANY, block_size, sample_rate=sample_rate, algorithm="sinc")
    ap.IHTAFilterBank.__init__.assert_called_with(mocker.ANY, block_size, sample_rate, filter_realization="FIR")
    ap.IHTAStatefulSmoothedGain.__init__.assert_called_with(mocker.ANY, block_size, fading_mode="linear")


def test_processing_gain_via_filter():
    block_size = 16
    filter_length = 8
    sample_rate = 44100

    # create mock classes for delay, filter, and gain processors
    class MockDelayProcessor(DelayProcessor):
        def __init__(self, block_size: int, sample_rate: int) -> None:
            super().__init__(block_size, sample_rate)

        def process(self, audio: np.ndarray) -> np.ndarray:
            return audio

    class MockFilterProcessor(FilterProcessor):
        def __init__(self, block_size: int, sample_rate: int) -> None:
            super().__init__(block_size, sample_rate)

        def process(self, audio: np.ndarray) -> np.ndarray:
            return audio

    class MockGainProcessor(GainProcessor):
        def __init__(self, block_size: int) -> None:
            super().__init__(block_size)

        def process(self, audio: np.ndarray) -> np.ndarray:
            return audio

    pipeline = ap.Pipeline(
        block_size,
        sample_rate,
        MockDelayProcessor,
        MockFilterProcessor,
        MockGainProcessor,
        gain_via_filter=True,
    )

    assert pipeline._gain_via_filter is True

    parameters = {"path1": ap.AuralizationParameters(0, 0.5, np.ones(filter_length))}
    pipeline.set_parameters(parameters)

    pipeline._apply_parameters()

    path_dsp = pipeline._path_dsp_map["path1"]
    filter_processor = path_dsp[0]
    gain_processor = path_dsp[1]

    assert np.allclose(filter_processor.filter_spec, np.ones(filter_length) * 0.5)
    assert gain_processor.gain == 1.0

    parameters = {"path1": ap.AuralizationParameters(0, np.nan, np.ones(filter_length))}
    pipeline.set_parameters(parameters)

    pipeline._apply_parameters()

    path_dsp = pipeline._path_dsp_map["path1"]
    filter_processor = path_dsp[0]
    gain_processor = path_dsp[1]

    assert np.allclose(filter_processor.filter_spec, np.zeros(filter_length))
    assert gain_processor.gain == 1.0
