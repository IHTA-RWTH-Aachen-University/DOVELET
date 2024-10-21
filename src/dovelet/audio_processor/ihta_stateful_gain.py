# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np

from dovelet.audio_processor.base import GainProcessor
from dovelet_core import StatefulSmoothedGain


class IHTAStatefulSmoothedGain(GainProcessor):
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
        if audio.ndim != 1 and audio.shape[0] != 1:
            msg = "Audio input must have exactly one channel."
            raise ValueError(msg)
        if audio.ndim == 2 and audio.shape[0] == 1:  # noqa: PLR2004
            audio = audio[0]

        self.gain_processor.set_gain(self.gain)

        return self.gain_processor.process(audio)  # type: ignore
