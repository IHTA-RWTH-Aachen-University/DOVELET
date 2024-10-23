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
    delay: float
    gain: float
    filter: np.ndarray


class Pipeline(AudioProcessor):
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

    def set_parameters(self, parameters: dict[str, AuralizationParameters]):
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
        delays = np.zeros(len(self._path_order))

        for i, path in enumerate(self._path_order):
            filter_processor, gain_processor = self._path_dsp_map[path]
            if path in self._auralization_parameters:
                delays[i] = self._auralization_parameters[path].delay
                filter_processor.filter_spec = self._auralization_parameters[path].filter
                gain_processor.gain = self._auralization_parameters[path].gain
            else:
                delays[i] = np.nan
                # don't update filter_processor to keep the prev filter
                gain_processor.gain = 0

        self._delay_processor.delays = delays

    @property
    def _delay_processor_kwargs(self) -> dict[str, Any]:
        if self.__delay_processor_kwargs is None:
            return {}
        return self.__delay_processor_kwargs

    @property
    def _filter_processor_kwargs(self) -> dict[str, Any]:
        if self.__filter_processor_kwargs is None:
            return {}
        return self.__filter_processor_kwargs

    @property
    def _gain_processor_kwargs(self) -> dict[str, Any]:
        if self.__gain_processor_kwargs is None:
            return {}
        return self.__gain_processor_kwargs
