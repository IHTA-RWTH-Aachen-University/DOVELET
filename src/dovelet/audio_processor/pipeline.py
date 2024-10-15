import numpy as np
from dovelet.audio_processor.base import (
    AudioProcessor,
    DelayProcessor,
    FilterProcessor,
    GainProcessor,
)
from dataclasses import dataclass
from copy import deepcopy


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
    ):
        super().__init__(block_size)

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
            delay_processor(block_size, sample_rate)
        except TypeError as e:
            msg = f"The type '{delay_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        try:
            filter_processor(block_size, sample_rate)
        except TypeError as e:
            msg = f"The type '{filter_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        try:
            gain_processor(block_size)
        except TypeError as e:
            msg = f"The type '{gain_processor.__name__}' cannot be instantiated."
            raise TypeError(msg) from e

        self._delay_processor_type = delay_processor
        self._filter_processor_type = filter_processor
        self._gain_processor_type = gain_processor

        self.sample_rate = sample_rate

        self._delay_processor = delay_processor(block_size, sample_rate)
        self._auralization_parameters: dict[str, AuralizationParameters] = {}
        self._prev_auralization_parameters: dict[str, AuralizationParameters] = {}
        self._path_order: list[str] = []
        self._path_dsp_map: dict[str, tuple[FilterProcessor, GainProcessor]] = {}

    def set_parameters(self, parameters: dict[str, AuralizationParameters]):
        self._prev_auralization_parameters = self._auralization_parameters
        self._auralization_parameters = deepcopy(parameters)

        for path in parameters.keys():
            if path not in self._path_order:
                self._path_order.append(path)
                self._path_dsp_map[path] = (
                    self._filter_processor_type(self.block_size, self.sample_rate),
                    self._gain_processor_type(self.block_size),
                )

    def process(self, audio: np.ndarray) -> np.ndarray:
        return audio
