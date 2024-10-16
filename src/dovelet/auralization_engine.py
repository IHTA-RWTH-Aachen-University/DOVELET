import pyfar as pf
import numpy as np
import xarray as xr

import dovelet.audio_processor as ap
from dovelet.haiopy.buffer import SignalBuffer

import warnings


class AuralizationEngine:
    def __init__(self):
        pass

    def auralize(
        self,
        input_audio: pf.Signal,
        auralization_parameters_dataset: xr.Dataset,
        block_size: int,
        sample_rate: int,
        # TODO add block skip rate from Joao
    ) -> pf.Signal:
        if input_audio.cdim > 1:
            msg = "Input audio must have a cdim of 1. Reshaping."
            warnings.warn(msg, stacklevel=2)
            input_audio = input_audio.reshape(-1)

        num_channels = input_audio.cshape[0]
        auralization_pipelines = [
            ap.Pipeline(
                block_size,
                sample_rate,
                ap.IHTASimoVDL,
                ap.IHTAFilterBank,
                ap.IHTAStatefulSmoothedGain,
            )
            for _ in range(num_channels)
        ]

        input_buffer = SignalBuffer(block_size, input_audio)
        input_buffer.sampling_rate = sample_rate

        output_audio = pf.Signal(
            np.zeros((num_channels, auralization_parameters_dataset["block"].size)),
            sample_rate,
        )  # TODO: add initial vdl filler blocks
        output_buffer = SignalBuffer(block_size, output_audio)

        # TODO: tqdm?
        for input_block, output_block, block_index in zip(
            input_buffer, output_buffer, auralization_parameters_dataset["block"]
        ):
            block_slice = auralization_parameters_dataset.sel(block=block_index)

            for i, pipeline in enumerate(auralization_pipelines):

                self._update_pipeline_parameters(pipeline, block_slice)

                output_block[i] = pipeline.process(input_block[i])

        return output_audio

    def _update_pipeline_parameters(
        self, pipeline: ap.Pipeline, block_slice: xr.Dataset
    ) -> None:
        
