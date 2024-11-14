# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np

from dovelet.audio_processor.base import GainProcessor
from dovelet_core import StatefulSmoothedGain


class IHTAStatefulSmoothedGain(GainProcessor):
    """
    Audio processor implementing a stateful smoothed gain.

    This audio processor wraps the `StatefulSmoothedGain` class from the `dovelet_core` package from ITADSP.

    The gain can be set via the [`gain`][dovelet.audio_processor.ihta_stateful_gain.IHTAStatefulSmoothedGain.gain] attribute.
    The stateful and smoothed part of the name means, that the gain is not applied immediately, but is smoothed over one audio block.

    Args:
        block_size: The size of the audio block to be processed.
        fading_mode: The fading mode to be used. Must be one of 'linear', 'cosine_square'.
    """

    def __init__(
        self,
        block_size: int,
        fading_mode: Literal["linear", "cosine_square"] = "cosine_square",
    ):
        super().__init__(block_size)
        if fading_mode not in ["linear", "cosine_square"]:
            msg = f"Invalid fading mode '{fading_mode}', must be one of 'linear' or 'cosine_square'."
            raise ValueError(msg)

        fading = (
            StatefulSmoothedGain.FadingMode.LINEAR
            if fading_mode == "linear"
            else StatefulSmoothedGain.FadingMode.COSINE_SQUARE
        )
        self.gain_processor = StatefulSmoothedGain(fading_mode=fading)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process the audio data with the gain processor.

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

        actual_gain = self.gain
        if actual_gain is np.nan:
            actual_gain = 0.0

        self.gain_processor.set_gain(actual_gain)

        return self.gain_processor.process(audio)  # type: ignore
