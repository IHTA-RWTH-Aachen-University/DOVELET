# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from typing import Any, Literal

import numpy as np


class AudioProcessor(ABC):
    """
    Abstract base class for audio processors for dovelet.

    Args:
        block_size: The size of the audio block to be processed.
    """

    block_size: int
    """The size of the audio block to be processed."""

    def __init__(self, block_size: int):
        self.block_size = block_size

    @abstractmethod
    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Abstract method to process audio data.

        This is where the actual processing of the audio data happens.
        Depending on the type of processor, different processing steps can be applied.
        Must be implemented by subclasses.
        """


class DelayProcessor(AudioProcessor):
    """
    Audio processor for applying a delay to audio data.

    This processor is intended to apply multiple delays to a single input audio stream.
    This is a Single Input Multiple Output (SIMO) processor.

    This processor can also be used to apply Doppler shifts.

    Note:
        This is the only processor, that is intended to work in a SIMO configuration.

    Args:
        block_size: The size of the audio block to be processed.
        sample_rate: The sample rate of the audio data.
    """

    sample_rate: int
    """The sample rate of the audio data."""

    def __init__(self, block_size: int, sample_rate: int):
        super().__init__(block_size)
        self.sample_rate: int = sample_rate
        self._delays: np.ndarray = np.empty(0)

    @property
    def delays(self) -> np.ndarray:
        """
        The delays to be applied to the audio data.
        """
        return self._delays

    @delays.setter
    def delays(self, delays: np.ndarray):
        if len(delays) > len(self._delays):
            self._delays = np.append(self._delays, np.zeros(len(delays) - len(self._delays)))

        # when delays contains nans, don't update the previously set delays
        self._delays[~np.isnan(delays)] = delays[~np.isnan(delays)]


class FilterProcessor(AudioProcessor):
    """
    Audio processor for applying a filter to audio data.

    This processor is intended to apply filters/frequency dependent gains to audio data.

    Args:
        block_size: The size of the audio block to be processed.
        sample_rate: The sample rate of the audio data.
    """

    sample_rate: int
    """The sample rate of the audio data."""

    _input_data_domain: Literal["time", "frequency", "third_octave"]
    """The domain of the input data.

    See [`input_data_domain`][dovelet.auralization_engine.AuralizationEngine.input_data_domain] of the `AuralizationEngine` for more information."""

    def __init__(self, block_size: int, sample_rate: int):
        super().__init__(block_size)
        self.sample_rate: int = sample_rate
        self._filter: Any = None

    @property
    def filter_spec(self) -> float:
        """
        The filter specification to be applied to the audio data.

        The filter specification can be passed in different ways, depending on the concrete implementation.
        Usually, a numpy array is used to represent the filter specification.
        """
        return self._filter

    @filter_spec.setter
    def filter_spec(self, filter_spec: Any):
        self._filter = filter_spec

    @property
    def input_data_domain(self) -> Literal["time", "frequency", "third_octave"]:
        """
        The domain of the input data.
        """
        return self._input_data_domain


class GainProcessor(AudioProcessor):
    """
    Audio processor for applying a gain to audio data.

    Args:
        block_size: The size of the audio block to be processed.
    """

    def __init__(self, block_size: int):
        super().__init__(block_size)
        self._gain: float = 0

    @property
    def gain(self) -> float:
        """
        The gain to be applied to the audio data.
        """
        return self._gain

    @gain.setter
    def gain(self, gains: float):
        self._gain = gains
