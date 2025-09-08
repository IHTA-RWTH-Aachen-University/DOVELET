# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from dovelet.audio_processor.base import GainProcessor

if TYPE_CHECKING:
    import numpy as np


class UnityGain(GainProcessor):
    """
    Gain processor that applies no gain to the audio signal.

    Args:
        block_size: Number of samples per block.
    """

    def __init__(
        self,
        block_size: int,
    ):
        super().__init__(block_size)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process the audio data with and just pass it through.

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

        return audio.copy()
