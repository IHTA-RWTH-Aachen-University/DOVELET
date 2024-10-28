# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np

from dovelet.audio_processor.base import FilterProcessor
from dovelet_core import UPConvolution


class IHTAConvolver(FilterProcessor):
    def __init__(
        self,
        block_size: int,
        sample_rate: int,
        *,
        max_filter_length: int = 256,
        fading_length: int | None = None,
        exchange_function: Literal[
            "switch", "linear", "cosine_square"
        ] = "cosine_square",
        input_data_domain: Literal["time", "frequency", "third_octave"] = "third_octave",
    ):
        super().__init__(block_size, sample_rate)

        exchange_func = None
        if exchange_function.lower() == "switch":
            exchange_func = UPConvolution.ExchangeFunction.SWITCH
        elif exchange_function.lower() == "linear":
            exchange_func = UPConvolution.ExchangeFunction.LINEAR
        elif exchange_function.lower() == "cosine_square":
            exchange_func = UPConvolution.ExchangeFunction.COSINE_SQUARE
        else:
            msg = f"Invalid exchange function '{exchange_function}', must be one of 'switch', 'linear', 'cosine_square'."
            raise ValueError(msg)

        if fading_length is None:
            fading_length = block_size

        self.convolver = UPConvolution(
            block_size=block_size, max_filter_length=max_filter_length
        )
        self.convolver.filter_exchange_function = exchange_func
        self.convolver.fading_length = fading_length

        self.input_data_domain = input_data_domain

    def process(self, audio: np.ndarray) -> np.ndarray:
        if audio.ndim != 1 and audio.shape[0] != 1:
            msg = "Audio input must have exactly one channel."
            raise ValueError(msg)
        if audio.ndim == 2 and audio.shape[0] == 1:  # noqa: PLR2004
            audio = audio[0]

        self._update_filter()

        return self.convolver.process(audio)  # type: ignore
    
    @property
    def fading_length(self) -> int:
        return self.convolver.fading_length
    
    @property
    def exchange_function(self) -> Literal["switch", "linear", "cosine_square"]:
        exchange_func = self.convolver.filter_exchange_function
        if exchange_func == UPConvolution.ExchangeFunction.SWITCH:
            return "switch"
        elif exchange_func == UPConvolution.ExchangeFunction.LINEAR:
            return "linear"
        elif exchange_func == UPConvolution.ExchangeFunction.COSINE_SQUARE:
            return "cosine_square"
        else:
            msg = f"Unknown exchange function '{exchange_func}'."
            raise ValueError(msg)

    def _update_filter(self):
        if self.filter_spec is None:
            msg = "Filter must be set before processing."
            raise ValueError(msg)

        if not isinstance(self.filter_spec, np.ndarray):
            msg = "Filter representations other than numpy arrays are not supported yet."
            raise NotImplementedError(msg)

        if self.input_data_domain == "time":
            impulse_response = np.zeros((self.block_size, self.filter_spec.shape[1]))

            self.convolver.set_impulse_response(impulse_response=impulse_response)

        elif self.input_data_domain == "frequency":
            msg = "Frequency domain filter spec is not supported yet."
            raise NotImplementedError(msg)
        elif self.input_data_domain == "third_octave":
            if self.filter_spec.shape == (31,):
                self.filter_spec = np.array([self.filter_spec])

            if self.filter_spec.shape != (1, 31):
                msg = "Filter arrays must have shape (1, 31)."
                raise ValueError(msg)

        else:
            msg = f"Unknown input data domain '{self.input_data_domain}'."
            raise ValueError(msg)
