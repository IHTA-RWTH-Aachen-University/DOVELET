# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class AudioProcessor(ABC):
    def __init__(self, block_size: int):
        self.block_size = block_size

    @abstractmethod
    def process(self, audio: np.ndarray) -> np.ndarray:
        pass


class DelayProcessor(AudioProcessor):
    def __init__(self, block_size: int):
        super().__init__(block_size)

    @abstractmethod
    def set_delay(self, delay: float):
        pass


class FilterProcessor(AudioProcessor):
    def __init__(self, block_size: int):
        super().__init__(block_size)

    @abstractmethod
    def set_filter(self, filter_specification: dict[str, Any]):
        pass


class GainProcessor(AudioProcessor):
    def __init__(self, block_size: int):
        super().__init__(block_size)

    @abstractmethod
    def set_gain(self, gain: float):
        pass
