from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np

from dovelet.audio_processor.base import (
    AudioProcessor,
    DelayProcessor,
    FilterProcessor,
    GainProcessor,
)


@dataclass
class AuralizationParameters:
    """
    Datastructure representing the auralization parameters of a single path.
    """

    delay: float
    """Delay of the path in seconds."""
    gain: float
    """Gain of the path."""
    filter: np.ndarray
    """Filter specification of the path."""


class Pipeline(AudioProcessor):
    """
    Auralization pipeline that processes audio signals with multiple paths.

    The pipeline consists of a delay processor, a filter processor, and a gain processor.
    The processors are configurable and can be set to different types via the constructor.
    The available types can be found [here](../audio_processors/#concrete-classes).

    In theory, the pipeline is a single-input, multiple-output system.
    Meaning, that a single audio signal is processed via multiple paths, each with its own delay, filter, and gain, to a single receiver.
    By default however, all paths are combined into a single channel.
    However, the [`process`][dovelet.audio_processor.pipeline.Pipeline.process] method has the option to disable this.

    With this, the pipeline effectively simulates the sound propagation from a single source to a single receiver via multiple paths.

    Args:
        block_size: Block size for processing audio signals.
        sample_rate: Sample rate of the audio signals.
        delay_processor: Type of the delay processor.
        filter_processor: Type of the filter processor.
        gain_processor: Type of the gain processor.
        delay_processor_kwargs: Keyword arguments for the delay processor.
        filter_processor_kwargs: Keyword arguments for the filter processor.
        gain_processor_kwargs: Keyword arguments for the gain processor.
        gain_via_filter: If True, the gain is applied via the filter processor by multiplying the filter specification with the gain value.
    """

    sample_rate: int
    """Sample rate of the audio signals."""

    def __init__(
        self,
        block_size: int,
        sample_rate: int,
        delay_processor: type[DelayProcessor],
        filter_processor: type[FilterProcessor],
        gain_processor: type[GainProcessor],
        delay_processor_kwargs: dict[str, Any] | None = None,
        filter_processor_kwargs: dict[str, Any] | None = None,
        gain_processor_kwargs: dict[str, Any] | None = None,
        *,
        gain_via_filter: bool = False,
    ):
        super().__init__(block_size)

        self.__delay_processor_kwargs = delay_processor_kwargs
        self.__filter_processor_kwargs = filter_processor_kwargs
        self.__gain_processor_kwargs = gain_processor_kwargs

        if not issubclass(delay_processor, DelayProcessor):
            msg = "delay_processor must be a subclass of DelayProcessor"
            raise TypeError(msg)

        if not issubclass(filter_processor, FilterProcessor):
            msg = "filter_processor must be a subclass of FilterProcessor"
            raise TypeError(msg)

        if not issubclass(gain_processor, GainProcessor):
            msg = "gain_processor must be a subclass of GainProcessor"
            raise TypeError(msg)

        try:
            delay_processor(block_size, sample_rate, **self._delay_processor_kwargs)
        except TypeError as e:
            msg = f"The type '{delay_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        try:
            filter_processor(block_size, sample_rate, **self._filter_processor_kwargs)
        except TypeError as e:
            msg = f"The type '{filter_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        try:
            gain_processor(block_size, **self._gain_processor_kwargs)
        except TypeError as e:
            msg = f"The type '{gain_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        self._delay_processor_type = delay_processor
        self._filter_processor_type = filter_processor
        self._gain_processor_type = gain_processor

        self.sample_rate = sample_rate

        self._delay_processor = delay_processor(block_size, sample_rate, **self._delay_processor_kwargs)
        self._auralization_parameters: dict[str, AuralizationParameters] = {}
        self._prev_auralization_parameters: dict[str, AuralizationParameters] = {}
        self._path_order: list[str] = []
        self._path_dsp_map: dict[str, tuple[FilterProcessor, GainProcessor]] = {}

        self._gain_via_filter = gain_via_filter

    def set_parameters(self, parameters: dict[str, AuralizationParameters]):
        """
        Set the auralization parameters for the pipeline.

        The [`AuralizationParameters`][dovelet.audio_processor.pipeline.AuralizationParameters] are passed as a dictionary with the path name as the key.
        This allows the pipeline to keep track of the paths and their parameters.

        In case a new path is added, the pipeline will create new filter and gain processors for the path.

        Args:
            parameters: Auralization parameters for each path.
        """
        self._prev_auralization_parameters = self._auralization_parameters
        self._auralization_parameters = deepcopy(parameters)

        for path in parameters:
            if path not in self._path_order:
                self._path_order.append(path)
                self._path_dsp_map[path] = (
                    self._filter_processor_type(
                        self.block_size,
                        self.sample_rate,
                        **self._filter_processor_kwargs,
                    ),
                    self._gain_processor_type(self.block_size, **self._gain_processor_kwargs),
                )

    def process(self, audio: np.ndarray, *, combine: bool = True) -> np.ndarray:
        """
        Process audio signals with the auralization pipeline.

        The audio signals are processed with the delay processor, filter processor, and gain processor.
        The delay processor returns multiple signals, each representing a different path.
        The filter and gain processors are then applied to each path with their own processors.
        Last, the processed signals are combined into a single channel if combine is True.

        Args:
            audio: Audio signals to be processed.
            combine: Whether to combine the processed signals from different paths.

        Returns:
            Processed audio signals.
            If combine is True, the signals are combined into a single channel.
        """
        self._apply_parameters()

        result = self._delay_processor.process(audio)

        for i, path in enumerate(self._path_order):
            filter_processor, gain_processor = self._path_dsp_map[path]
            result[i] = filter_processor.process(result[i])
            result[i] = gain_processor.process(result[i])

        if combine:
            result = np.sum(result, axis=0)

        return result

    def _apply_parameters(self):
        """
        Apply the auralization parameters to the delay, filter, and gain processors.

        If a path is not in the auralization parameters, the gain processor is set to 0, thus muting the path.
        """
        delays = np.zeros(len(self._path_order))

        for i, path in enumerate(self._path_order):
            filter_processor, gain_processor = self._path_dsp_map[path]
            if path in self._auralization_parameters:
                delays[i] = self._auralization_parameters[path].delay

                if self._gain_via_filter:
                    self._auralization_parameters[path].filter *= (
                        self._auralization_parameters[path].gain
                        if self._auralization_parameters[path].gain is not np.nan
                        else 0.0
                    )
                    self._auralization_parameters[path].gain = 1.0

                filter_processor.filter_spec = self._auralization_parameters[path].filter
                gain_processor.gain = self._auralization_parameters[path].gain
            else:
                delays[i] = np.nan
                # don't update filter_processor to keep the prev filter
                gain_processor.gain = np.nan

        self._delay_processor.delays = delays

    @property
    def _delay_processor_kwargs(self) -> dict[str, Any]:
        """
        Keyword arguments for the delay processor.
        """
        if self.__delay_processor_kwargs is None:
            return {}
        return self.__delay_processor_kwargs

    @property
    def _filter_processor_kwargs(self) -> dict[str, Any]:
        """
        Keyword arguments for the filter processor.
        """
        if self.__filter_processor_kwargs is None:
            return {}
        return self.__filter_processor_kwargs

    @property
    def _gain_processor_kwargs(self) -> dict[str, Any]:
        """
        Keyword arguments for the gain processor.
        """
        if self.__gain_processor_kwargs is None:
            return {}
        return self.__gain_processor_kwargs
