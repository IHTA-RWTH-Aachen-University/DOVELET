# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

import numpy as np

from dovelet.audio_processor.base import GainProcessor
from dovelet_core import FadingDirection, FadingFunction, fading_function


class DoveletGain(GainProcessor):
    """
    Gain processor that applies a gain to the audio signal.

    Args:
        block_size: Number of samples per block.
        fading_function: Fading mode to be used for the gain application.
    """

    _fading_function: FadingFunction
    """The fading function to be used for the gain application."""
    _prev_gain: float
    """The previous gain value."""
    _nan_switch: bool
    """Switch to enable or disable the NaN gain handling."""
    _fading_length: int | None
    """The size of the fading window, if applicable."""

    def __init__(
        self,
        block_size: int,
        *,
        fading_function: Literal[
            "linear", "cosine", "cosine_square", "quadratic", "cubic", "square_root", "exponential", "logarithmic"
        ] = "cosine_square",
        nan_switch: bool = False,
        fading_length: int | None = None,
    ):
        super().__init__(block_size)
        if fading_function not in [
            "linear",
            "cosine",
            "cosine_square",
            "quadratic",
            "cubic",
            "square_root",
            "exponential",
            "logarithmic",
        ]:
            msg = f"Invalid fading function '{fading_function}', must be one of 'linear', 'cosine', 'cosine_square', 'quadratic', 'cubic', 'square_root', 'exponential', or 'logarithmic'."
            raise ValueError(msg)

        if fading_function == "linear":
            self._fading_function = FadingFunction.LINEAR
        elif fading_function == "cosine":
            self._fading_function = FadingFunction.COSINE
        elif fading_function == "cosine_square":
            self._fading_function = FadingFunction.COSINE_SQUARE
        elif fading_function == "quadratic":
            self._fading_function = FadingFunction.QUADRATIC
        elif fading_function == "cubic":
            self._fading_function = FadingFunction.CUBIC
        elif fading_function == "square_root":
            self._fading_function = FadingFunction.SQUARE_ROOT
        elif fading_function == "exponential":
            self._fading_function = FadingFunction.EXPONENTIAL
        elif fading_function == "logarithmic":
            self._fading_function = FadingFunction.LOGARITHMIC

        self._prev_gain = np.nan
        self._nan_switch = nan_switch
        self._fading_length = fading_length

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process the audio data with gain processor.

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

        output = audio.copy()

        actual_gain = self.gain

        if actual_gain is np.nan and self._nan_switch:
            output *= 0.0
        elif self._prev_gain is np.nan and self._nan_switch:
            output *= actual_gain
        else:
            if self._prev_gain is np.nan:
                self._prev_gain = 0.0
            if actual_gain is np.nan:
                actual_gain = 0.0

            fade = np.array(
                [
                    self._prev_gain * fading_function(i, FadingDirection.FADE_OUT, self._fading_function)
                    + actual_gain * fading_function(i, FadingDirection.FADE_IN, self._fading_function)
                    for i in np.linspace(0, 1, self._fading_length or self.block_size)
                ]
            )
            fade = np.pad(
                fade,
                (0, max(0, len(output) - len(fade))),
                mode="edge",
            )[: len(output)]

            output *= fade

        self._prev_gain = self.gain

        return output
