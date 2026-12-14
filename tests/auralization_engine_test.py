# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pyfar as pf
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import dovelet.audio_processor as ap
from dovelet.auralization_engine import AuralizationEngine, AuralizationEngineConfig


def test_auralization_engine_config_errors():
    config = AuralizationEngineConfig(
        delay_processor_type="This does not exist",
        filter_processor_type="",
        gain_processor_type="",
    )
    with pytest.raises(ValueError, match=r"Class 'This does not exist' not found in dovelet\.audio_processor"):
        AuralizationEngine(config)

    config.delay_processor_type = "IHTASimoVDL"

    with pytest.raises(ValueError, match=r"Class '' not found in dovelet\.audio_processor"):
        AuralizationEngine(config)


def test_auralization_engine_config_find_class_case_insensitive():
    config = AuralizationEngineConfig(
        delay_processor_type="ihtasimovdl",
        filter_processor_type="IHTAFILTERBANK",
        gain_processor_type="iHtAsTaTeFuLsMoOtHeDgAiN",
    )
    engine = AuralizationEngine(config)  # noqa F841
    assert True


def test_auralization_engine_warnings_and_errors(dummy_dataset):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    input_signal = pf.Signal(np.zeros((3, 3, 100)), 44100)

    with (
        pytest.warns(UserWarning, match=r"Input audio must have a cdim of 1\. Reshaping\."),
        pytest.raises(
            ValueError,
            match=r"Number of sound sources does not match the number of input channels\.",
        ),
    ):
        engine.auralize(input_signal, dummy_dataset, 256, 44100)

    input_signal = pf.Signal(np.zeros((4, 100)), 44100)
    with pytest.raises(
        ValueError,
        match=r"Number of sound sources does not match the number of input channels\.",
    ):
        engine.auralize(input_signal, dummy_dataset, 256, 44100)


def test_auralization_engine_auralize_calls_correct(dummy_dataset, mocker):
    block_size = 256
    vdl_pre_fill = 2
    output_length = 4 * block_size
    input_length = output_length + vdl_pre_fill * block_size
    sample_rate = 44100

    mocker.patch("dovelet.auralization_engine.ap.Pipeline.set_parameters")
    mocker.patch(
        "dovelet.auralization_engine.ap.Pipeline.process",
        return_value=np.zeros(block_size),
    )

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    input_signal = pf.Signal(np.zeros((1, input_length)), sample_rate)

    output = engine.auralize(input_signal, dummy_dataset, block_size, sample_rate, vdl_pre_fill_blocks=vdl_pre_fill)

    assert output.cshape == (2, 1)
    assert output.n_samples == output_length

    ap.Pipeline.set_parameters.assert_called()
    assert ap.Pipeline.set_parameters.call_count == 8  # 4 blocks * 2 sr_pairs
    ap.Pipeline.process.assert_called()
    assert ap.Pipeline.process.call_count == 12  # (4 blocks plus vdl_pre_fill) * 2 sr_pairs


def test_auralization_engine_auralize(dummy_dataset, mocker):
    block_size = 256
    length = 4 * block_size
    input_length = length + 2 * block_size
    sample_rate = 44100

    def vdl_process(self, x):
        if len(self.delays) == 0:
            return np.repeat(x, 2).reshape((2, -1))
        return np.repeat(x, len(self.delays)).reshape((len(self.delays), -1))

    mocker.patch("dovelet.auralization_engine.ap.IHTASimoVDL.process", vdl_process)
    mocker.patch(
        "dovelet.auralization_engine.ap.IHTAFilterBank.process",
        lambda s, x: x,  # noqa ARG005
    )
    mocker.patch(
        "dovelet.auralization_engine.ap.IHTAStatefulSmoothedGain.process",
        lambda s, x: s.gain * x,
    )

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    input_signal = pf.Signal(np.ones((1, input_length)), sample_rate)

    output = engine.auralize(input_signal, dummy_dataset, block_size, sample_rate, vdl_pre_fill_blocks=2)

    assert output.cshape == (2, 1)
    assert output.n_samples == length

    expected_gains_full = np.divide(np.arange(16), 8).reshape((4, 4))

    # sum the first two rows and the second two rows
    expected_gains_channel = np.array(
        [
            np.sum(expected_gains_full[:2], axis=0),
            np.sum(expected_gains_full[2:], axis=0),
        ]
    )

    # repeat the gains for each block
    expected_output = np.repeat(expected_gains_channel, block_size, axis=1)
    expected_output = expected_output.reshape((2, 1, length))

    assert_allclose(output.time, expected_output)


def test_auralization_engine_auralize_no_combine(dummy_dataset, mocker):
    block_size = 256
    length = 4 * block_size
    input_length = length + 2 * block_size
    sample_rate = 44100

    def vdl_process(self, x):
        if len(self.delays) == 0:
            return np.repeat(x, 2).reshape((2, -1))
        return np.repeat(x, len(self.delays)).reshape((len(self.delays), -1))

    mocker.patch("dovelet.auralization_engine.ap.IHTASimoVDL.process", vdl_process)
    mocker.patch(
        "dovelet.auralization_engine.ap.IHTAFilterBank.process",
        lambda s, x: x,  # noqa ARG005
    )
    mocker.patch(
        "dovelet.auralization_engine.ap.IHTAStatefulSmoothedGain.process",
        lambda s, x: s.gain * x,
    )

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
        combine_paths=False,
    )
    engine = AuralizationEngine(config)

    input_signal = pf.Signal(np.ones((1, input_length)), sample_rate)

    output = engine.auralize(input_signal, dummy_dataset, block_size, sample_rate, vdl_pre_fill_blocks=2)

    assert output.cshape == (2, 1, 2)  # two s-r-pairs, one channel spatialization, two paths per s-r-pair
    assert output.n_samples == length

    expected_gains_full = np.divide(np.arange(16), 8).reshape((4, 4))

    # # repeat the gains for each block
    expected_output = np.repeat(expected_gains_full, block_size, axis=1)
    expected_output = expected_output.reshape((2, 1, 2, length))

    assert_allclose(output.time, expected_output)


def test_pipeline_pass_kwargs(dummy_dataset, mocker):
    block_size = 256
    length = 4 * block_size
    sample_rate = 44100

    mocker.patch(
        "dovelet.audio_processor.ihta_simovdl.IHTASimoVDL.__init__",
        return_value=None,
        autospec=True,
    )
    mocker.patch(
        "dovelet.audio_processor.ihta_stateful_gain.IHTAStatefulSmoothedGain.__init__",
        return_value=None,
        autospec=True,
    )
    mocker.patch(
        "dovelet.audio_processor.ihta_filter_bank.IHTAFilterBank.__init__",
        return_value=None,
        autospec=True,
    )

    mocker.patch(
        "dovelet.auralization_engine.ap.IHTASimoVDL.process",
        lambda s, x: np.repeat(x, len(s.delays)).reshape((len(s.delays), -1)),
    )
    mocker.patch(
        "dovelet.auralization_engine.ap.IHTAFilterBank.process",
        lambda s, x: x,  # noqa ARG005
    )
    mocker.patch(
        "dovelet.auralization_engine.ap.IHTAStatefulSmoothedGain.process",
        lambda s, x: s.gain * x,
    )

    mocker.patch(
        "dovelet.audio_processor.ihta_simovdl.IHTASimoVDL.delays",
        new_callable=mocker.PropertyMock,
        return_value=np.zeros((2,)),
    )

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
        delay_processor_kwargs={"algorithm": "sinc"},
        filter_processor_kwargs={"filter_realization": "FIR"},
        gain_processor_kwargs={"fading_mode": "linear"},
    )
    engine = AuralizationEngine(config)

    input_signal = pf.Signal(np.ones((1, length)), sample_rate)

    engine.auralize(input_signal, dummy_dataset, block_size, sample_rate, vdl_pre_fill_blocks=0)

    assert engine._config == config

    ap.IHTASimoVDL.__init__.assert_called_with(mocker.ANY, block_size, sample_rate=sample_rate, algorithm="sinc")
    ap.IHTAFilterBank.__init__.assert_called_with(mocker.ANY, block_size, sample_rate, filter_realization="FIR")
    ap.IHTAStatefulSmoothedGain.__init__.assert_called_with(mocker.ANY, block_size, fading_mode="linear")


def test_dataset_access_with_mapping(dummy_dataset):
    dummy_dataset = dummy_dataset.rename({"sound_source_id": "FOO", "sound_receiver_id": "BAR"})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    with pytest.raises(
        ValueError,
        match=r"Variable 'sound_source_id' not found in dataset\. Consider using `dataset_variable_mapping`\.",
    ):
        engine._access_dataset_variable(dummy_dataset, "sound_source_id")

    sample_rate = 44100
    block_size = 256
    input_signal = pf.Signal(np.ones((1, block_size)), sample_rate)

    with pytest.raises(
        ValueError,
        match=r"Variable 'sound_source_id' not found in dataset\. Consider using `dataset_variable_mapping`\.",
    ):
        engine.auralize(input_signal, dummy_dataset, block_size, sample_rate)

    engine._config.dataset_variable_mapping["sound_source_id"] = ["FOO"]

    da = engine._access_dataset_variable(dummy_dataset, "sound_source_id")
    assert da.equals(dummy_dataset["FOO"])

    da = engine._access_dataset_variable(dummy_dataset, "FOO")
    assert da.equals(dummy_dataset["FOO"])


def test_dataset_variable_check_with_mapping(dummy_dataset):
    dummy_dataset = dummy_dataset.rename({"sound_source_id": "FOO", "sound_receiver_id": "BAR"})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
        dataset_variable_mapping={"sound_receiver_id": ["BAR"]},
    )
    engine = AuralizationEngine(config)

    assert not engine._has_dataset_variable(dummy_dataset, "sound_source_id")
    assert engine._has_dataset_variable(dummy_dataset, "FOO")
    assert engine._has_dataset_variable(dummy_dataset, "sound_receiver_id")


def test_freq_input_data_with_phase_and_not_oct(mocker, plt):
    plt.saveas = "aura_engine_update_pipeline_parameters_complex.svg"
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="IHTAStatefulSmoothedGain",
        filter_processor_kwargs={"input_data_domain": "time"},
    )
    engine = AuralizationEngine(config)

    pipeline_mock = mocker.patch("dovelet.auralization_engine.ap.Pipeline", autospec=True)

    # create the desired frequency domain dataset
    impulse = pf.signals.impulse(128)
    shelf = pf.dsp.filter.low_shelf(impulse, 3e3, -6, 2, "II")
    shelf = pf.dsp.minimum_phase(shelf, truncate=False)

    bandpass: pf.Signal = pf.dsp.filter.butterworth(impulse, 8, [2e3, 8e3], btype="bandpass")  # type: ignore

    desired: pf.Signal = shelf * bandpass  # type: ignore

    ds = xr.Dataset(
        {
            "sound_source_id": (["paths", "block"], np.ones((1, 1))),
            "sound_receiver_id": (
                ["paths", "block"],
                np.ones((1, 1)),
            ),
            "diffraction_gain": (["paths", "block"], np.ones((1, 1))),
            "spreading_loss": (
                ["paths", "block"],
                np.ones((1, 1)),
            ),
            "propagation_delay": (["paths", "block"], np.ones((1, 1))),
            "air_attenuation": (
                ["paths", "block", "frequency"],
                np.expand_dims(np.abs(shelf.freq), axis=0),
            ),
            "object_interaction": (
                ["paths", "block", "frequency"],
                np.expand_dims(np.abs(bandpass.freq), axis=0),
            ),
            "object_interaction_phase": (
                ["paths", "block", "frequency"],
                np.expand_dims(np.angle(bandpass.freq), axis=0),
            ),
        },
        coords={
            "frequency": np.linspace(0, 22050, 65),
            "vector": ["x", "y", "z"],
            "paths": ["s1r1_1"],
        },
    )

    engine.input_data_domain = "frequency"

    engine._update_pipeline_parameters(pipeline_mock, ds, 44100)

    assert pipeline_mock.set_parameters.call_count == 1

    args_call, _ = pipeline_mock.set_parameters.call_args
    args_call = args_call[0]

    fig, ax = plt.subplots(1, 3)
    fig.set_size_inches(20, 6)

    actual = pf.Signal(data=args_call["s1r1_1"].filter, domain="time", sampling_rate=44100)

    ax[0].plot(actual.time[0], label="actual")
    ax[0].plot(desired.time[0], label="desired")
    ax[0].legend()
    ax[0].grid()
    ax[0].set_xlabel("Sample [1]")
    ax[0].set_ylabel("Amplitude [1]")

    ax[1].plot(20 * np.log10(np.abs(actual.freq[0])), label="actual")
    ax[1].plot(20 * np.log10(np.abs(desired.freq[0])), label="desired")
    ax[1].legend()
    ax[1].grid()
    ax[1].set_xlabel("Frequency [1]")
    ax[1].set_ylabel("Amplitude [1]")
    ax[1].set_xscale("log")

    ax[2].plot(np.unwrap(np.angle(actual.freq[0])), label="actual")
    ax[2].plot(np.unwrap(np.angle(desired.freq[0])), label="desired")
    ax[2].legend()
    ax[2].grid()
    ax[2].set_xlabel("Frequency [1]")
    ax[2].set_ylabel("Angle [rad]")
    ax[2].set_xscale("log")

    np.allclose(actual.time[0], desired.time[0])


def test_determine_input_data_domain_time():
    ds = xr.Dataset(None, coords={"time": np.linspace(0, 1, 100)})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    assert engine._determine_input_data_domain(ds) == "time"


def test_determine_input_data_domain_sample():
    ds = xr.Dataset(None, coords={"sample": np.linspace(0, 1, 100)})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    assert engine._determine_input_data_domain(ds) == "time"


def test_determine_input_data_domain_frequency():
    ds = xr.Dataset(None, coords={"frequency": np.linspace(0, 20000, 128)})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    assert engine._determine_input_data_domain(ds) == "frequency"


def test_determine_input_data_domain_frequency_with_alias():
    ds = xr.Dataset(None, coords={"freq": np.linspace(0, 20000, 128)})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
        dataset_variable_mapping={"frequency": ["freq"]},
    )
    engine = AuralizationEngine(config)

    assert engine._determine_input_data_domain(ds) == "frequency"


def test_determine_input_data_domain_third_octave():
    center_nominal, _ = pf.dsp.filter.fractional_octave_frequencies(  # type: ignore
        num_fractions=3, frequency_range=(20, 20e3)
    )
    center_nominal = np.insert(center_nominal, 0, 20, axis=0)  # type: ignore
    ds = xr.Dataset(None, coords={"frequency": center_nominal})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    assert engine._determine_input_data_domain(ds) == "third_octave"


def test_determine_input_data_domain_invalid_frequency():
    ds = xr.Dataset(None, coords={"frequency": np.array([10, 30, 40, 50, 60, 70, 80, 90, 100])})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    with pytest.raises(
        ValueError,
        match=r"The input data domain is not valid\. Found a frequency domain, however, the frequency values are not linearly spaced or do not match the third-octave bands\.",
    ):
        engine._determine_input_data_domain(ds)


def test_determine_input_data_domain_third_octave_missing_band():
    center_nominal, _ = pf.dsp.filter.fractional_octave_frequencies(  # type: ignore
        num_fractions=3, frequency_range=(20, 20e3)
    )
    ds = xr.Dataset(None, coords={"frequency": center_nominal})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    with pytest.raises(
        ValueError,
        match=r"The input data domain is not valid\. Found a frequency domain, however, the frequency values are not linearly spaced or do not match the third-octave bands\.",
    ):
        engine._determine_input_data_domain(ds)


def test_determine_input_data_domain_invalid_no_dimension():
    ds = xr.Dataset(None, coords={"foo": np.linspace(0, 1, 100)})

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)

    with pytest.raises(
        ValueError, match=r"The input data domain is not valid\. No dimension with a suitable name was found\."
    ):
        engine._determine_input_data_domain(ds)


def test_auralization_engine_ctor_filter_cannot_be_instantiated(mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )

    mocker.patch("dovelet.auralization_engine.ap.IHTAFilterBank.__init__", side_effect=TypeError)

    with pytest.raises(TypeError, match=r"The type 'IHTAFilterBank' cannot be instantiated\."):
        AuralizationEngine(config)


def test_auralization_engine_unsupported_input_domains(dummy_dataset):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="IHTAStatefulSmoothedGain",
        filter_processor_kwargs={"input_data_domain": "time"},
    )

    engine = AuralizationEngine(config)

    with pytest.raises(
        NotImplementedError,
        match=r"The combination of supplied input data domain and required filter processor input data domain is not supported\.",
    ):
        engine.auralize(pf.Signal(np.ones((1, 1024)), 44100), dummy_dataset, 256, 44100, vdl_pre_fill_blocks=0)


def test_auralization_engine_sample_rate_change(dummy_dataset, mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )

    engine = AuralizationEngine(config)

    setter_mock = mocker.patch("dovelet.haiopy.buffer.SignalBuffer.sampling_rate", new_callable=mocker.PropertyMock)

    engine.auralize(pf.Signal(np.ones((1, 1024)), 44100), dummy_dataset, 256, 48000, vdl_pre_fill_blocks=0)

    setter_mock.assert_called_once_with(48000)


def test_create_auralization_parameters_third_octave(dummy_dataset, mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "third_octave"
    engine.filter_processor_input_data_domain = "third_octave"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=False)

    params = engine._create_auralization_parameters(path_slice, sample_rate)

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, np.ones((31,)))


def test_create_auralization_parameters_time(dummy_dataset, mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "time"
    engine.filter_processor_input_data_domain = "time"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=False)

    params = engine._create_auralization_parameters(path_slice, sample_rate)

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, np.linspace(1, 31, 31))


def test_create_auralization_parameters_time_freq_output(dummy_dataset, mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "time"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=False)

    params = engine._create_auralization_parameters(path_slice, sample_rate)

    expected = pf.Signal(data=np.linspace(1, 31, 31), domain="time", sampling_rate=44100)

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, expected.freq[0, :])  # type: ignore


def test_create_auralization_parameters_frequency(dummy_dataset, mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=False)

    params = engine._create_auralization_parameters(path_slice, sample_rate)

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, np.ones((31,)))


def test_create_auralization_parameters_frequency_with_phase(dummy_dataset, mocker):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    path_slice["object_interaction_phase"] = np.arange(31) * np.pi
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=True)

    params = engine._create_auralization_parameters(path_slice, sample_rate)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        air_attenuation_sig = pf.Signal(
            data=path_slice["air_attenuation_third_octaves"], domain="freq", sampling_rate=sample_rate
        )
        air_attenuation_sig = pf.dsp.minimum_phase(air_attenuation_sig, truncate=False)

        object_interaction_raw = path_slice["object_interaction_third_octaves"].values * np.exp(
            1j * path_slice["object_interaction_phase"].values
        )
        object_interaction_sig = pf.Signal(
            data=object_interaction_raw,
            domain="freq",
            sampling_rate=sample_rate,
        )
        filter_spec_sig = pf.multiply((air_attenuation_sig, object_interaction_sig))

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, filter_spec_sig.freq[0, :])  # type: ignore
    assert_allclose(params.filter, pf.signals.impulse(60, delay=30, sampling_rate=44100).freq[0, :])  # type: ignore


def test_create_auralization_parameters_with_directivity(dummy_dataset, mocker):
    directivity_function = mocker.patch("dovelet.auralization_engine.get_directivity_from_orientation")

    directivity = pf.signals.impulse(60, delay=5, amplitude=0.6)  # type: ignore
    directivity_function.return_value = directivity
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    path_slice["object_interaction_phase"] = np.arange(31) * np.pi
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=True)

    params = engine._create_auralization_parameters(path_slice, sample_rate, "test_directivity_1")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        air_attenuation_sig = pf.Signal(
            data=path_slice["air_attenuation_third_octaves"], domain="freq", sampling_rate=sample_rate
        )
        air_attenuation_sig = pf.dsp.minimum_phase(air_attenuation_sig, truncate=False)

        object_interaction_raw = path_slice["object_interaction_third_octaves"].values * np.exp(
            1j * path_slice["object_interaction_phase"].values
        )
        object_interaction_sig = pf.Signal(
            data=object_interaction_raw,
            domain="freq",
            sampling_rate=sample_rate,
        )
        filter_spec_sig = pf.multiply((air_attenuation_sig, object_interaction_sig, directivity))

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, filter_spec_sig.freq[0, :])  # type: ignore
    assert_allclose(params.filter, pf.signals.impulse(60, delay=35, sampling_rate=44100, amplitude=0.6).freq[0, :])  # type: ignore

    directivity_function.assert_called_once()
    arguments = directivity_function.call_args[0]
    assert len(arguments) == 2
    assert np.array_equal(arguments[0], np.array([1.0, 0.0, 0.0, 0.0]))
    assert arguments[1] == "test_directivity_1"


def test_create_auralization_parameters_with_directivity_too_little_samples(dummy_dataset, mocker):
    directivity_function = mocker.patch("dovelet.auralization_engine.get_directivity_from_orientation")

    directivity = pf.signals.impulse(20, delay=5, amplitude=0.6)  # type: ignore
    directivity_function.return_value = directivity
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    path_slice["object_interaction_phase"] = np.arange(31) * np.pi
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=True)

    params = engine._create_auralization_parameters(path_slice, sample_rate, "test_directivity_1")

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, pf.signals.impulse(60, delay=35, sampling_rate=44100, amplitude=0.6).freq[0, :])  # type: ignore

    directivity_function.assert_called_once()
    arguments = directivity_function.call_args[0]
    assert len(arguments) == 2
    assert np.array_equal(arguments[0], np.array([1.0, 0.0, 0.0, 0.0]))
    assert arguments[1] == "test_directivity_1"


def test_create_auralization_parameters_with_directivity_freq_data(dummy_dataset, mocker):
    directivity_function = mocker.patch("dovelet.auralization_engine.get_directivity_from_orientation")

    scale_factor = 0.3
    directivity = pf.FrequencyData(
        scale_factor * np.ones((1, 31)), np.insert(pf.dsp.filter.fractional_octave_frequencies(3)[1], 0, 20, axis=0)
    )
    directivity_function.return_value = directivity
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    path_slice["object_interaction_phase"] = np.arange(31) * np.pi
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=True)

    params = engine._create_auralization_parameters(path_slice, sample_rate, "test_directivity_1")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        air_attenuation_sig = pf.Signal(
            data=path_slice["air_attenuation_third_octaves"], domain="freq", sampling_rate=sample_rate
        )
        air_attenuation_sig = pf.dsp.minimum_phase(air_attenuation_sig, truncate=False)

        object_interaction_raw = path_slice["object_interaction_third_octaves"].values * np.exp(
            1j * path_slice["object_interaction_phase"].values
        )
        object_interaction_sig = pf.Signal(
            data=object_interaction_raw,
            domain="freq",
            sampling_rate=sample_rate,
        )
        filter_spec_sig = scale_factor * pf.multiply((air_attenuation_sig, object_interaction_sig))

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(params.filter, filter_spec_sig.freq[0, :])  # type: ignore
    assert_allclose(
        params.filter,
        pf.signals.impulse(60, delay=30, sampling_rate=44100, amplitude=scale_factor).freq[0, :],  # type: ignore
    )  # type: ignore

    directivity_function.assert_called_once()
    arguments = directivity_function.call_args[0]
    assert len(arguments) == 2
    assert np.array_equal(arguments[0], np.array([1.0, 0.0, 0.0, 0.0]))
    assert arguments[1] == "test_directivity_1"


def test_create_auralization_parameters_with_directivity_different_sampling_rate(dummy_dataset, mocker):
    directivity_function = mocker.patch("dovelet.auralization_engine.get_directivity_from_orientation")

    directivity = pf.signals.impulse(60, delay=0, amplitude=0.6, sampling_rate=48000)  # type: ignore
    directivity_function.return_value = directivity
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    path_slice = dummy_dataset.sel(paths="s1r1_1", block=0)
    path_slice["object_interaction_phase"] = np.arange(31) * np.pi
    sample_rate = 44100

    mocker.patch.object(engine, "_has_dataset_variable", return_value=True)

    params = engine._create_auralization_parameters(path_slice, sample_rate, "test_directivity_1")

    assert params.delay == float(path_slice["propagation_delay"])
    assert params.gain == float(path_slice["spreading_loss"] * path_slice["diffraction_gain"])
    assert_allclose(
        params.filter,
        pf.signals.impulse(60, delay=30, sampling_rate=44100, amplitude=0.6).freq[0, :],  # type: ignore
        atol=1e-3,
    )

    directivity_function.assert_called_once()
    arguments = directivity_function.call_args[0]
    assert len(arguments) == 2
    assert np.array_equal(arguments[0], np.array([1.0, 0.0, 0.0, 0.0]))
    assert arguments[1] == "test_directivity_1"


def test_auralization_engine_spatialization_instantiation_error(mocker, dummy_dataset):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
        spatialization_type="FAIL",
    )

    with pytest.raises(ValueError, match=r"Class 'FAIL' not found in dovelet\.spatialization\."):
        AuralizationEngine(config)

    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAFilterBank",
        gain_processor_type="IHTAStatefulSmoothedGain",
        spatialization_type="PassThrough",
    )

    mocker.patch("dovelet.auralization_engine.sp.PassThrough.__init__", side_effect=TypeError)
    engine = AuralizationEngine(config)

    with pytest.raises(TypeError, match=r"The type 'PassThrough' cannot be instantiated\."):
        engine.auralize(pf.Signal(np.ones((1, 1024)), 44100), dummy_dataset, 256, 44100, vdl_pre_fill_blocks=0)


def test_auralization_engine_directivity_is_selected_correctly(mocker, dummy_dataset):
    config = AuralizationEngineConfig(
        delay_processor_type="IHTASimoVDL",
        filter_processor_type="IHTAConvolver",
        gain_processor_type="DoveletGain",
        source_directivity_mapping={
            1: "source_directivity_1",
            2: "source_directivity_2",
        },
    )
    engine = AuralizationEngine(config)
    engine.input_data_domain = "frequency"
    engine.filter_processor_input_data_domain = "frequency"

    create_func = mocker.patch.object(engine, "_create_auralization_parameters")
    create_func.return_value = ap.AuralizationParameters(
        delay=0.1,
        gain=0.5,
        filter=pf.signals.impulse(60, delay=30, sampling_rate=44100, amplitude=0.6).freq[0, :],  # type: ignore
    )

    engine.auralize(pf.Signal(np.ones((1, 1024)), 44100), dummy_dataset, 256, 44100, vdl_pre_fill_blocks=0)

    # assert that create_func was called at least once
    create_func.assert_called()
    # and that in all calls the last argument was "source_directivity_1"
    for call in create_func.call_args_list:
        assert call.args[-1] == "source_directivity_1"
