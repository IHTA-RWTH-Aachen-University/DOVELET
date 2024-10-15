# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from dovelet.audio_processor.base import DelayProcessor
from dovelet_core import SIMOVDL, VDLAlgorithm


class IHTASimoVDL(DelayProcessor):
    def __init__(self, block_size: int, sample_rate: int):
        super().__init__(block_size)
        self.vdl = SIMOVDL(
            sample_rate=sample_rate,
            block_size=block_size,
            max_delay_samples=5 * sample_rate,  # aka 5 seconds
            vdl_algorithm=VDLAlgorithm.CUBIC_SPLINE_INTERPOLATION,
        )
        self.read_heads: list[int] = []

    def process(self, audio: np.ndarray) -> np.ndarray:
        self.vdl.write_block(audio[0])

        if len(self.read_heads) != len(self.delays):
            self.read_heads.extend(
                [
                    self.vdl.add_cursor()
                    for _ in range(len(self.delays) - len(self.read_heads))
                ]
            )

        for i, delay in enumerate(self.delays):
            self.vdl.set_delay_time(self.read_heads[i], delay)

        return self.vdl.read_block_and_increment() # type: ignore
