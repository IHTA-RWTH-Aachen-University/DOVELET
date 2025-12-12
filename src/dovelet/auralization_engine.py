from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path  # noqa: TCH003
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyfar as pf

if TYPE_CHECKING:
    import xarray as xr

    from dovelet.audio_processor.base import FilterProcessor

from tqdm import tqdm

import dovelet.audio_processor as ap
import dovelet.spatialization as sp
from dovelet._helpers.directivity_functions import get_directivity_from_orientation, interpolate_directivity
from dovelet.haiopy.buffer import SignalBuffer

NUM_THIRD_OCTAVE_BANDS = 31


@dataclass
class AuralizationEngineConfig:
    """Configuration for the auralization engine."""

    delay_processor_type: str
    """The type of the delay processor."""
    filter_processor_type: str
    """The type of the filter processor."""
    gain_processor_type: str
    """The type of the gain processor."""
    spatialization_type: str = "PassThrough"
    """The type of the spatialization technique."""

    delay_processor_kwargs: dict[str, Any] | None = None
    """Keyword arguments to construct the delay processor with."""
    filter_processor_kwargs: dict[str, Any] | None = None
    """Keyword arguments to construct the filter processor with."""
    gain_processor_kwargs: dict[str, Any] | None = None
    """Keyword arguments to construct the gain processor with."""
    spatialization_kwargs: dict[str, Any] | None = None
    """Keyword arguments to construct the spatialization technique with."""

    dataset_variable_mapping: dict[str, list[str]] = field(
        default_factory=lambda: {
            "air_attenuation": ["air_attenuation_third_octaves"],
            "object_interaction": ["object_interaction_third_octaves"],
            "object_interaction_phase": ["object_interaction_third_octaves_phase"],
        }
    )
    """Mapping of variable names to alternative variable names in the dataset."""

    combine_paths: bool = True
    """If `True`, the processed signals from different paths are combined."""

    source_directivity_mapping: dict[int, str | Path] = field(default_factory=dict)
    """Mapping of source IDs to directivity files."""

    gain_via_filter: bool = False
    """If true, the gain is applied via the filter specification and the gain processor is set to unity gain."""


class AuralizationEngine:
    """Auralization engine of DOVELET.

    This class is intended to be the public interface for auralizations using DOVELET.
    It handles the auralization of a given (multi-channel) input audio signal based on a given dataset of auralization parameters.
    For this, it uses a [`Pipeline`][dovelet.audio_processor.Pipeline] for each source-receiver pair.

    The auralization parameters dataset is an xarray dataset with at least the following dimensions and variables:

    - Dimensions:
        - `block`: The block index.
        - `paths`: The paths index.
        - `frequency`: The frequency of frequency dependant parameters.
    - Variables:
        - `sound_source_id`: The ID of the sound source.
        - `sound_receiver_id`: The ID of the sound receiver.
        - `spreading_loss`: The spreading loss.
        - `diffraction_gain`: The diffraction gain.
        - `propagation_delay`: The propagation delay.
        - `air_attenuation`: The air attenuation.
        - `object_interaction`: The object interaction.
        - `object_interaction_phase`: The object interaction phase.

    Optionally, the dataset can contain the following variables and dimensions:

    - Dimensions:
        - `vector`: 3D Cartesian vector ('x', 'y', 'z').
    - Variables:
        - `reflection_order`: The reflection order.
        - `diffraction_order`: The diffraction order.
        - `source_wavefront_normal`: The normal vector of the source wavefront.
        - `receiver_wavefront_normal`: The normal vector of the receiver wavefront.
        - `position`: The position of the sound receiver.

    Args:
        config: Configuration for the auralization engine.
    """

    input_data_domain: Literal["time", "frequency", "third_octave"]
    """The data domain in which the frequency dependent parameters are given.

    This can be either 'time', 'frequency', or 'third_octave'.
    If 'time', the filter specification is given in the time domain as impulse responses.
    If 'frequency', the filter specification is given in the frequency domain as (complex) transfer functions with linear frequency supporting points.
    If 'third_octave', the filter specification is given as third-octave band filters and the support points are the center frequencies of the third-octave bands.
    This assumes that there will be 31 third-octave bands with center frequencies from 20 Hz to 20 kHz.

    Note, that the dimensions will be checked in the [`AuralizationEngine`][dovelet.auralization_engine.AuralizationEngine] class."""

    filter_processor_input_data_domain: Literal["time", "frequency", "third_octave"]
    """The data domain that the filter processor expects.

    This can be either 'time', 'frequency', or 'third_octave'.
    For further information, see the [`input_data_domain`][dovelet.auralization_engine.AuralizationEngine.input_data_domain] attribute."""

    def __init__(self, config: AuralizationEngineConfig) -> None:
        self._config = config

        def find_class(class_name: str, module: Any) -> type:
            """Find a class in the given module based on the class name."""
            for name, obj in vars(module).items():
                if name.lower() == class_name.lower():
                    return obj
            msg = f"Class '{class_name}' not found in {module.__name__}."
            raise ValueError(msg)

        self._delay_processor = find_class(config.delay_processor_type, ap)
        self._filter_processor = find_class(config.filter_processor_type, ap)
        self._gain_processor = find_class(config.gain_processor_type, ap)

        self._spatialization = find_class(config.spatialization_type, sp)

        try:
            dummy_filter_processor: FilterProcessor = self._filter_processor(
                512, 44100, **self._config.filter_processor_kwargs or {}
            )

            self.filter_processor_input_data_domain = dummy_filter_processor.input_data_domain
        except TypeError as e:
            msg = f"The type '{self._filter_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

    def auralize(
        self,
        input_audio: pf.Signal,
        auralization_parameters_dataset: xr.Dataset,
        block_size: int,
        sample_rate: int,
        *,
        vdl_pre_fill_blocks: int = 0,
        # TODO: add block skip rate from Joao
    ) -> pf.Signal:
        """
        Auralize the input audio signal based on the given dataset of auralization parameters.

        The auralization can also be spatialized using a spatialization technique.
        This is defined in the configuration of the auralization engine.
        Please note, that depending on the spatialization technique, the number of output channels can differ.
        The dimensions of the output audio signal will be `(sr_pairs, output_channels, paths, samples)`.
        If `combine_paths` is `True`, the output audio signal will be summed over the paths dimension.

        For auralizations with multiple sound sources and receivers, the input audio signal must have a `cshape` equal to the number of sound sources.
        Also note, that `cdim` should be 1.
        Otherwise, the input audio signal will be reshaped.

        The `vdl_pre_fill_blocks` parameter specifies the number of blocks to pre-fill the delay line with.
        This can be useful to avoid artifacts at the beginning of the auralization.
        For example, if the source already emits sound before the first block of auralization parameters.
        The pre-filled blocks are not included in the output audio signal.

        Args:
            input_audio: The (multi-channel) input audio signal.
            auralization_parameters_dataset: The dataset of auralization parameters as described above.
            block_size: The block size. This must match the block size of the auralization parameters dataset.
            sample_rate: The sample rate of the final auralization.
            vdl_pre_fill_blocks: The number of blocks to pre-fill the delay line with.

        Returns:
            The auralized output audio signal.

        Raises:
            ValueError: If the number of sound sources does not match the number of input channels.
        """
        if input_audio.cdim > 1:
            msg = "Input audio must have a cdim of 1. Reshaping."
            warnings.warn(msg, stacklevel=2)
            input_audio = input_audio.reshape(-1)

        self.input_data_domain = self._determine_input_data_domain(auralization_parameters_dataset)

        source_ids = self._access_dataset_variable(auralization_parameters_dataset, "sound_source_id")
        unique_source_ids = np.unique(source_ids)
        unique_source_ids = unique_source_ids[~np.isnan(unique_source_ids)]

        receiver_ids = self._access_dataset_variable(auralization_parameters_dataset, "sound_receiver_id")
        unique_receiver_ids = np.unique(receiver_ids)
        unique_receiver_ids = unique_receiver_ids[~np.isnan(unique_receiver_ids)]

        if len(unique_source_ids) != input_audio.cshape[0]:
            msg = "Number of sound sources does not match the number of input channels."
            raise ValueError(msg)

        sr_pairs = [(s, r) for s in unique_source_ids for r in unique_receiver_ids]

        source_id_input_channel_map = {source_id: i for i, source_id in enumerate(sorted(unique_source_ids))}

        num_paths = auralization_parameters_dataset["paths"].size
        path_source_receiver_ids = np.empty((num_paths, 2))
        for i, path in enumerate(auralization_parameters_dataset["paths"]):
            path_source_id = np.unique(source_ids.sel(paths=path).values)
            path_receiver_id = np.unique(receiver_ids.sel(paths=path).values)
            path_source_id = path_source_id[~np.isnan(path_source_id)]
            path_receiver_id = path_receiver_id[~np.isnan(path_receiver_id)]

            if path_source_id.size == 1 and path_receiver_id.size == 1:
                path_source_receiver_ids[i, 0] = path_source_id[0]
                path_source_receiver_ids[i, 1] = path_receiver_id[0]
            elif path_source_id.size == 0 or path_receiver_id.size == 0:
                path_source_receiver_ids[i, 0] = np.nan
                path_source_receiver_ids[i, 1] = np.nan
            else:
                msg = f"Path {path.values} is not uniquely assigned to a source-receiver pair."
                raise ValueError(msg)

        num_sr_pairs = len(sr_pairs)
        auralization_pipelines = [
            ap.Pipeline(
                block_size,
                sample_rate,
                self._delay_processor,
                self._filter_processor,
                self._gain_processor,
                self._config.delay_processor_kwargs,
                self._config.filter_processor_kwargs,
                self._config.gain_processor_kwargs,
                gain_via_filter=self._config.gain_via_filter,
            )
            for _ in range(num_sr_pairs)
        ]

        try:
            spatialization: sp.SpatializationBase = self._spatialization(**self._config.spatialization_kwargs or {})
        except TypeError as e:
            msg = f"The type '{self._spatialization.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        input_buffer = SignalBuffer(block_size, input_audio)
        if input_audio.sampling_rate != sample_rate:
            input_buffer.sampling_rate = sample_rate

        max_num_paths = max(self._determine_num_paths_per_sr_pairs(auralization_parameters_dataset, sr_pairs).values())

        output_audio = pf.Signal(
            np.zeros(
                (
                    num_sr_pairs,
                    spatialization.output_channels or 1,
                    max_num_paths,
                    (auralization_parameters_dataset["block"].size + vdl_pre_fill_blocks) * block_size,
                )
            ),
            sample_rate,
        )
        output_buffer = SignalBuffer(block_size, output_audio)

        for _ in range(vdl_pre_fill_blocks):
            input_block = next(input_buffer)
            output_block = next(output_buffer)

            for pipeline, sr_pair in zip(auralization_pipelines, sr_pairs):
                pipeline.process(input_block[source_id_input_channel_map[sr_pair[0]], :])

        sound_started=False

        with tqdm(total=auralization_parameters_dataset["block"].size, desc="Auralization", leave=False) as pbar:
            for input_block, output_block, block_index in zip(
                input_buffer, output_buffer, auralization_parameters_dataset["block"]
            ):
                block_slice = auralization_parameters_dataset.sel(block=block_index)

                for sr_index, (pipeline, sr_pair) in enumerate(zip(auralization_pipelines, sr_pairs)):
                    path_selection = (path_source_receiver_ids[:, 0] == sr_pair[0]) & (
                        path_source_receiver_ids[:, 1] == sr_pair[1]
                    )
                    sr_block_slice = block_slice.isel(
                        paths=path_selection,
                        drop=True,
                    )
                    
                    if np.isnan(sr_block_slice["propagation_delay"].data[0]).any() and sound_started:
                        print(f"\ninterpolating path {sr_pair} in block {int(block_index.data)}")
                        bip = block_index
                        bip.data = block_index.data-1
                        bif = block_index
                        bif.data = block_index.data+1
                        p = auralization_parameters_dataset.sel(block=bip)
                        f = auralization_parameters_dataset.sel(block=bif)
                        past = p.isel(
                                    paths=path_selection,
                                    drop=True,
                                )
                        future = f.isel(
                                    paths=path_selection,
                                    drop=True,
                                )
                        for key in list(sr_block_slice.keys()):
                            where = np.isnan(sr_block_slice[key])
                            sr_block_slice[key][where] = (past[key][where]+future[key][where])/2
                            
                    elif (not sound_started and not np.isnan(sr_block_slice["propagation_delay"].data).any()):
                        sound_started=True
                    
                    source_directivity = self._config.source_directivity_mapping.get(int(sr_pair[0]), None)
                    self._update_pipeline_parameters(pipeline, sr_block_slice, sample_rate, source_directivity)

                    temp_result = pipeline.process(
                        input_block[source_id_input_channel_map[sr_pair[0]], :], combine=False
                    )

                    temp_result = spatialization.process(temp_result, sr_block_slice)

                    # index is: sr_index, spatialization_output_channel, path_index, sample
                    output_block[sr_index] = temp_result[np.newaxis]
                pbar.update()

        output_audio.time = output_audio.time[..., vdl_pre_fill_blocks * block_size :]

        if self._config.combine_paths:
            output_audio.time = output_audio.time.sum(axis=-2)

        return output_audio

    def _update_pipeline_parameters(
        self,
        pipeline: ap.Pipeline,
        block_slice: xr.Dataset,
        sample_rate: int,
        source_directivity: str | Path | None = None,
    ) -> None:
        """
        Update the parameters of the given pipeline based on the given block slice of auralization parameters.

        This method assembles an auralization update with [`AuralizationParameters`][dovelet.audio_processor.pipeline.AuralizationParameters] for each path in the block slice.

        Note:
            In its current implementation, if the auralization dataset does not contain third-octave bands and has phase information, the method assumes the filter specification to be a time-domain signal.

        Args:
            pipeline: The pipeline to update.
            block_slice: The block slice of auralization parameters.
            sample_rate: The sample rate of the auralization.
            source_directivity: Optional path to the source directivity file.

        Todo:
            - check if non third octave bands without phase are handled correctly
        """
        auralization_update: dict[str, ap.AuralizationParameters] = {}

        for paths_id in block_slice["paths"]:
            path_slice = block_slice.sel(paths=paths_id)

            auralization_update[str(paths_id.values)] = self._create_auralization_parameters(
                path_slice, sample_rate, source_directivity
            )

        pipeline.set_parameters(auralization_update)

    def _create_auralization_parameters(
        self, path_slice: xr.Dataset, sample_rate: int, source_directivity: str | Path | None = None
    ) -> ap.AuralizationParameters:
        """
        Create a [`AuralizationParameters`][dovelet.audio_processor.pipeline.AuralizationParameters] object based on the given path slice of auralization parameters.

        Args:
            path_slice: The path slice of auralization parameters.
            sample_rate: The sample rate of the auralization.
            source_directivity: Optional path to the source directivity file.

        Returns:
            The auralization parameters.
        """
        if np.any(np.isnan(self._access_dataset_variable(path_slice, "sound_source_id").values)):
            # The path does not exist in the current block

            if self.filter_processor_input_data_domain == "frequency":
                filter_spec = np.zeros((1,), dtype=np.complex64)
            elif self.filter_processor_input_data_domain in "time":
                filter_spec = np.zeros((1,), dtype=np.float32)
            elif self.filter_processor_input_data_domain == "third_octave":
                filter_spec = np.zeros((1, NUM_THIRD_OCTAVE_BANDS), dtype=np.float32)
            else:
                msg = f"The filter processor input data domain '{self.filter_processor_input_data_domain}' is not supported."
                raise NotImplementedError(msg)

            return ap.AuralizationParameters(delay=np.nan, gain=np.nan, filter=filter_spec)

        delay = float(self._access_dataset_variable(path_slice, "propagation_delay"))
        gain = float(
            self._access_dataset_variable(path_slice, "spreading_loss")
            * self._access_dataset_variable(path_slice, "diffraction_gain")
        )

        air_attenuation = self._access_dataset_variable(path_slice, "air_attenuation").values
        object_interaction = self._access_dataset_variable(path_slice, "object_interaction").values

        phase_is_given = self._has_dataset_variable(path_slice, "object_interaction_phase")
        object_interaction_phase = (
            self._access_dataset_variable(path_slice, "object_interaction_phase").values if phase_is_given else None
        )

        if self.input_data_domain == "third_octave" and self.filter_processor_input_data_domain == "third_octave":
            filter_spec = air_attenuation * object_interaction

        elif self.input_data_domain in ["time", "frequency"] and self.filter_processor_input_data_domain in [
            "time",
            "frequency",
        ]:
            if self.input_data_domain == "time":
                air_attenuation_sig = pf.Signal(data=air_attenuation, domain="time", sampling_rate=sample_rate)
                object_interaction_sig = pf.Signal(data=object_interaction, domain="time", sampling_rate=sample_rate)
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", category=UserWarning, message="Number of samples not given, assuming"
                    )
                    air_attenuation_sig = pf.Signal(data=air_attenuation, domain="freq", sampling_rate=sample_rate)
                    air_attenuation_sig = pf.dsp.minimum_phase(air_attenuation_sig, truncate=False)

                    if object_interaction_phase is not None:
                        object_interaction_sig = pf.Signal(
                            data=object_interaction * np.exp(1j * object_interaction_phase),
                            domain="freq",
                            sampling_rate=sample_rate,
                        )
                    else:
                        object_interaction_sig = pf.Signal(
                            data=object_interaction, domain="freq", sampling_rate=sample_rate
                        )
                        object_interaction_sig = pf.dsp.minimum_phase(object_interaction_sig, truncate=False)

            filter_spec_sig: pf.Signal = pf.dsp.convolve(
                air_attenuation_sig, object_interaction_sig, mode="cut", method="fft"
            )  # type: ignore

            if source_directivity is not None:
                source_wavefront_orientation = self._access_dataset_variable(
                    path_slice, "source_wavefront_rotation"
                ).values
                directivity_data = get_directivity_from_orientation(source_wavefront_orientation, source_directivity)

                num_samples = air_attenuation_sig.n_samples

                if not isinstance(directivity_data, pf.Signal):
                    directivity_sig = interpolate_directivity(directivity_data, num_samples, sample_rate)
                else:
                    directivity_sig = directivity_data
                    if directivity_sig.sampling_rate != sample_rate:
                        directivity_sig: pf.Signal = pf.dsp.resample(directivity_sig, sample_rate)  # type: ignore

                    if directivity_sig.n_samples < num_samples:
                        directivity_sig = pf.dsp.pad_zeros(directivity_sig, num_samples - directivity_sig.n_samples)
                    else:
                        directivity_sig.time = directivity_data.time[..., :num_samples]

                filter_spec_sig = pf.dsp.convolve(filter_spec_sig, directivity_sig, mode="cut", method="fft")  # type: ignore

            if self.filter_processor_input_data_domain == "time":
                filter_spec = filter_spec_sig.time[0, :]
            else:
                filter_spec = filter_spec_sig.freq[0, :]

        else:
            msg = f"""The combination of supplied input data domain and required filter processor input data domain is not supported.
            Input data domain: {self.input_data_domain}
            Filter processor input data domain: {self.filter_processor_input_data_domain}"""
            raise NotImplementedError(msg)

        return ap.AuralizationParameters(
            delay=delay,
            gain=gain,
            filter=filter_spec,
        )

    def _access_dataset_variable(self, dataset: xr.Dataset | xr.Coordinates, variable_name: str) -> xr.DataArray:
        """
        Access a variable in the dataset based on the variable name.

        This method first tries to access the variable directly.
        If the variable is not found, it tries to access the variable based on the mapping in the configuration.

        Args:
            dataset: The dataset to access the variable from.
            variable_name: The name of the variable to access.

        Returns:
            The accessed variable.

        Raises:
            ValueError: If the variable is not found in the dataset.
        """
        if variable_name in dataset:
            return dataset[variable_name]

        if self._config.dataset_variable_mapping:
            mapping = self._config.dataset_variable_mapping.get(variable_name, [])
            for key in mapping:
                if key in dataset:
                    return dataset[key]

        msg = f"Variable '{variable_name}' not found in dataset. Consider using `dataset_variable_mapping`."
        raise ValueError(msg)

    def _has_dataset_variable(self, dataset: xr.Dataset | xr.Coordinates, variable_name: str) -> bool:
        """
        Check if a variable is in the dataset based on the variable name.

        This method first checks if the variable is in the dataset.
        If the variable is not found, it checks if the variable is in the dataset based on the mapping in the configuration.

        Args:
            dataset: The dataset to check the variable in.
            variable_name: The name of the variable to check.

        Returns:
            True if the variable is in the dataset, False otherwise.
        """
        if variable_name in dataset:
            return True

        if self._config.dataset_variable_mapping:
            mapping = self._config.dataset_variable_mapping.get(variable_name, [])
            for key in mapping:
                if key in dataset:
                    return True

        return False

    def _determine_input_data_domain(self, ds: xr.Dataset) -> Literal["time", "frequency", "third_octave"]:
        """
        Determine the input data domain of the dataset.

        This method checks what the input data domain of the dataset is.
        The input data domain can be either 'time', 'frequency', or 'third_octave'.
        If 'time', the filter specification is given in the time domain as impulse responses.
        If 'frequency', the filter specification is given in the frequency domain as (complex) transfer functions with linear frequency supporting points.
        If 'third_octave', the filter specification is given as third-octave band filters and the support points are the center frequencies of the third-octave bands.
        This assumes that there will be 31 third-octave bands with center frequencies from 20 Hz to 20 kHz.

        Args:
            ds: The dataset to validate.

        Raises:
            ValueError: If the input data domain is not valid.
        """

        coordinates = ds.coords

        if self._has_dataset_variable(coordinates, "frequency"):
            freq = self._access_dataset_variable(coordinates, "frequency").values

            if not np.allclose(np.diff(freq), np.diff(freq)[0]):
                if freq.size == NUM_THIRD_OCTAVE_BANDS and freq[0] > 0:
                    center_nominal, _ = pf.dsp.filter.fractional_octave_frequencies(  # type: ignore
                        num_fractions=3, frequency_range=(20, 20e3)
                    )
                    center_nominal = np.insert(center_nominal, 0, 20, axis=0)  # type: ignore

                    if np.allclose(freq, center_nominal, rtol=0.05):
                        return "third_octave"

                msg = "The input data domain is not valid. Found a frequency domain, however, the frequency values are not linearly spaced or do not match the third-octave bands."
                raise ValueError(msg)

            return "frequency"

        if self._has_dataset_variable(coordinates, "sample") or self._has_dataset_variable(coordinates, "time"):
            return "time"

        msg = "The input data domain is not valid. No dimension with a suitable name was found."
        raise ValueError(msg)

    def _determine_num_paths_per_sr_pairs(
        self, ds: xr.Dataset, sr_pairs: list[tuple[int, int]]
    ) -> dict[tuple[int, int], int]:
        """
        Determine the number of paths for each source-receiver pair.

        Args:
            ds: The dataset to validate.
            sr_pairs: The source-receiver pairs to validate.

        Returns:
            A dictionary with the number of paths for each source-receiver pair.
        """
        num_paths_per_sr_pairs = {}

        for sr_pair in sr_pairs:
            num_paths_per_sr_pairs[sr_pair] = ds.where(
                (ds.sound_source_id == sr_pair[0]) & (ds.sound_receiver_id == sr_pair[1]), drop=True
            )["paths"].size

        return num_paths_per_sr_pairs
