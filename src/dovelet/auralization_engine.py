from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pyfar as pf

if TYPE_CHECKING:
    import xarray as xr

from tqdm import tqdm

import dovelet.audio_processor as ap
from dovelet.haiopy.buffer import SignalBuffer

NUM_THIRD_OCTAVE_BANDS = 31


@dataclass
class AuralizationEngineConfig:
    delay_processor_type: str
    filter_processor_type: str
    gain_processor_type: str
    delay_processor_kwargs: dict[str, Any] | None = None
    filter_processor_kwargs: dict[str, Any] | None = None
    gain_processor_kwargs: dict[str, Any] | None = None

    dataset_variable_mapping: dict[str, list[str]] = field(
        default_factory=lambda: {
            "air_attenuation": ["air_attenuation_third_octaves"],
            "object_interaction": ["object_interaction_third_octaves"],
            "object_interaction_phase": ["object_interaction_third_octaves_phase"],
        }
    )


class AuralizationEngine:
    def __init__(self, config: AuralizationEngineConfig) -> None:
        self._config = config

        def find_class(class_name: str) -> type:
            for name, obj in vars(ap).items():
                if name.lower() == class_name.lower():
                    return obj
            msg = f"Class '{class_name}' not found in audio_processor"
            raise ValueError(msg)

        self._delay_processor = find_class(config.delay_processor_type)
        self._filter_processor = find_class(config.filter_processor_type)
        self._gain_processor = find_class(config.gain_processor_type)

    def auralize(
        self,
        input_audio: pf.Signal,
        auralization_parameters_dataset: xr.Dataset,
        block_size: int,
        sample_rate: int,
        *,
        vdl_pre_fill_blocks: int = 10,
        # TODO: add block skip rate from Joao
    ) -> pf.Signal:
        if input_audio.cdim > 1:
            msg = "Input audio must have a cdim of 1. Reshaping."
            warnings.warn(msg, stacklevel=2)
            input_audio = input_audio.reshape(-1)

        source_ids = np.unique(self._access_dataset_variable(auralization_parameters_dataset, "sound_source_id"))
        source_ids = source_ids[~np.isnan(source_ids)]
        receiver_ids = np.unique(self._access_dataset_variable(auralization_parameters_dataset, "sound_receiver_id"))
        receiver_ids = receiver_ids[~np.isnan(receiver_ids)]

        if len(source_ids) != input_audio.cshape[0]:
            msg = "Number of sound sources does not match the number of input channels."
            raise ValueError(msg)

        sr_pairs = [(s, r) for s in source_ids for r in receiver_ids]

        source_id_input_channel_map = {source_id: i for i, source_id in enumerate(sorted(source_ids))}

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
            )
            for _ in range(num_sr_pairs)
        ]

        input_buffer = SignalBuffer(block_size, input_audio)
        if input_audio.sampling_rate != sample_rate:
            input_buffer.sampling_rate = sample_rate

        output_audio = pf.Signal(
            np.zeros(
                (
                    num_sr_pairs,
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

        with tqdm(total=auralization_parameters_dataset["block"].size) as pbar:
            for input_block, output_block, block_index in zip(
                input_buffer, output_buffer, auralization_parameters_dataset["block"]
            ):
                block_slice = auralization_parameters_dataset.sel(block=block_index)

                for i, (pipeline, sr_pair) in enumerate(zip(auralization_pipelines, sr_pairs)):
                    sr_block_slice = block_slice.where(
                        (block_slice.sound_source_id == sr_pair[0]) & (block_slice.sound_receiver_id == sr_pair[1]),
                        drop=True,
                    )
                    self._update_pipeline_parameters(pipeline, sr_block_slice, sample_rate)

                    output_block[i, :] = pipeline.process(input_block[source_id_input_channel_map[sr_pair[0]], :])

                pbar.update()

        output_audio.time = output_audio.time[..., vdl_pre_fill_blocks * block_size :]

        return output_audio

    def _update_pipeline_parameters(self, pipeline: ap.Pipeline, block_slice: xr.Dataset, sample_rate: int) -> None:
        auralization_update: dict[str, ap.AuralizationParameters] = {}

        freq_vector = block_slice["frequency"].values
        third_octaves = freq_vector.size == NUM_THIRD_OCTAVE_BANDS and freq_vector[0] > 0

        for paths_id in block_slice["paths"]:
            path_slice = block_slice.sel(paths=paths_id)

            delay = float(self._access_dataset_variable(path_slice, "propagation_delay"))
            gain = float(
                self._access_dataset_variable(path_slice, "spreading_loss")
                * self._access_dataset_variable(path_slice, "diffraction_gain")
            )

            if third_octaves and not self._has_dataset_variable(path_slice, "object_interaction_phase"):
                air_attenuation = self._access_dataset_variable(path_slice, "air_attenuation").values
                object_interaction = self._access_dataset_variable(path_slice, "object_interaction").values

                filter_spec = air_attenuation * object_interaction
            else:
                air_attenuation = self._access_dataset_variable(path_slice, "air_attenuation")
                object_interaction = self._access_dataset_variable(path_slice, "object_interaction")
                object_interaction_phase = self._access_dataset_variable(path_slice, "object_interaction_phase")

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    air_attenuation_sig = pf.Signal(data=air_attenuation, domain="freq", sampling_rate=sample_rate)
                    air_attenuation_sig = pf.dsp.minimum_phase(air_attenuation_sig, truncate=False)

                    object_interaction_sig = pf.Signal(
                        data=object_interaction * np.exp(1j * object_interaction_phase),
                        domain="freq",
                        sampling_rate=sample_rate,
                    )

                filter_spec = (air_attenuation_sig * object_interaction_sig).time[0, :]  # type: ignore

            auralization_update[str(paths_id.values)] = ap.AuralizationParameters(
                delay=delay,
                gain=gain,
                filter=filter_spec,
            )
            # TODO: adapt to different filter representations

        pipeline.set_parameters(auralization_update)

    def _access_dataset_variable(self, dataset: xr.Dataset, variable_name: str) -> xr.DataArray:
        if variable_name in dataset:
            return dataset[variable_name]

        if self._config.dataset_variable_mapping:
            mapping = self._config.dataset_variable_mapping.get(variable_name, [])
            for key in mapping:
                if key in dataset:
                    return dataset[key]

        msg = f"Variable '{variable_name}' not found in dataset. Consider using `dataset_variable_mapping`."
        raise ValueError(msg)

    def _has_dataset_variable(self, dataset: xr.Dataset, variable_name: str) -> bool:
        if variable_name in dataset:
            return True

        if self._config.dataset_variable_mapping:
            mapping = self._config.dataset_variable_mapping.get(variable_name, [])
            for key in mapping:
                if key in dataset:
                    return True

        return False
