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
    def __init__(self, block_size: int, sample_rate: int):
        super().__init__(block_size)
        self.sample_rate: int = sample_rate
        self._delays: np.ndarray = np.empty(0)

    @property
    def delays(self) -> np.ndarray:
        return self._delays

    @delays.setter
    def delays(self, delays: np.ndarray):
        if len(delays) > len(self._delays):
            self._delays = np.append(self._delays, np.zeros(len(delays) - len(self._delays)))

        # when delays contains nans, don't update the previously set delays
        self._delays[~np.isnan(delays)] = delays[~np.isnan(delays)]


class FilterProcessor(AudioProcessor):
    def __init__(self, block_size: int, sample_rate: int):
        super().__init__(block_size)
        self.sample_rate: int = sample_rate
        self._filter: Any = None

    @property
    def filter_spec(self) -> float:
        return self._filter

    @filter_spec.setter
    def filter_spec(self, filter_spec: Any):
        self._filter = filter_spec


class GainProcessor(AudioProcessor):
    def __init__(self, block_size: int):
        super().__init__(block_size)
        self._gain: float = 0

    @property
    def gain(self) -> float:
        return self._gain

    @gain.setter
    def gain(self, gains: float):
        self._gain = gains
