# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np

from dovelet.audio_processor.base import DelayProcessor
from dovelet_core import SIMOVDL, VDLAlgorithm


class IHTASimoVDL(DelayProcessor):
    """
    Audio processor implementing a variable delay line.

    This audio processor wraps the `SIMOVDL` class from the `dovelet_core` package from ITADSP.

    This is a single-input, multiple-output variable delay line. This means, that a single input stream can be delayed by multiple different delays at the same time.
    As such, the output of [`process`][dovelet.audio_processor.ihta_simovdl.IHTASimoVDL.process] is a numpy array with the same length as the input, but with multiple channels.
    The allocation of the delays to the channels is equal to the order of the delays in the [`delays`][dovelet.audio_processor.ihta_simovdl.IHTASimoVDL.delays] attribute.

    Due to the interpolation of the audio data on a block-wise basis, this processor also applies Doppler effects to the audio data.

    Note:
        The `DelayProcessor` is the only audio processor that changes the number of channels of the audio data.

    Args:
        block_size: The size of the audio block to be processed.
        sample_rate: The sample rate of the audio data.
        algorithm: The algorithm to be used for the interpolation. Must be one of 'crossfade', 'linear', 'sinc', 'spline'.
    """

    def __init__(
        self,
        block_size: int,
        sample_rate: int,
        algorithm: Literal["crossfade", "linear", "sinc", "spline"] = "spline",
    ):
        super().__init__(block_size, sample_rate)

        if algorithm == "crossfade":
            _algorithm = VDLAlgorithm.CROSSFADE
        elif algorithm == "linear":
            _algorithm = VDLAlgorithm.LINEAR_INTERPOLATION
        elif algorithm == "sinc":
            _algorithm = VDLAlgorithm.WINDOWED_SINC_INTERPOLATION
        elif algorithm == "spline":
            _algorithm = VDLAlgorithm.CUBIC_SPLINE_INTERPOLATION
        else:
            msg = f"Invalid algorithm '{algorithm}', must be one of 'crossfade', 'linear', 'sinc', 'spline'."
            raise ValueError(msg)

        self.vdl = SIMOVDL(
            sample_rate=sample_rate,
            block_size=block_size,
            max_delay_samples=5 * sample_rate,  # aka 5 seconds
            vdl_algorithm=_algorithm,
        )
        self.read_heads: list[int] = []

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process the audio data with variable delay line.

        Args:
            audio: The audio data to be processed. Must be a 1D numpy array.

        Returns:
            The processed audio data.

        Raises:
            ValueError: If the audio data has more than one channel.
        """
        if audio.ndim != 1 and audio.shape[0] != 1:
            msg = "Audio input must have exactly one channel."
            raise ValueError(msg)
        if audio.ndim == 2 and audio.shape[0] == 1:  # noqa: PLR2004
            audio = audio[0]

        self.vdl.write_block(audio)

        if len(self.read_heads) != len(self.delays):
            self.read_heads.extend([self.vdl.add_cursor() for _ in range(len(self.delays) - len(self.read_heads))])

        for i, delay in enumerate(self.delays):
            self.vdl.set_delay_time(self.read_heads[i], delay)

        return self.vdl.read_block_and_increment()  # type: ignore
