# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Literal

import numpy as np
import pyfar as pf
from scipy.interpolate import PchipInterpolator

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
        exchange_function: Literal["switch", "linear", "cosine_square"] = "cosine_square",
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
            msg = (
                f"Invalid exchange function '{exchange_function}', must be one of 'switch', 'linear', 'cosine_square'."
            )
            raise ValueError(msg)

        if fading_length is None:
            fading_length = block_size

        self.convolver = UPConvolution(block_size=block_size, max_filter_length=max_filter_length)
        self.convolver.filter_exchange_function = exchange_func
        self.convolver.fading_length = fading_length

        self.input_data_domain = input_data_domain
        self._max_filter_length = max_filter_length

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
        if exchange_func == UPConvolution.ExchangeFunction.LINEAR:
            return "linear"
        if exchange_func == UPConvolution.ExchangeFunction.COSINE_SQUARE:
            return "cosine_square"

        msg = f"Unknown exchange function '{exchange_func}'."
        raise ValueError(msg)

    def _update_filter(self):
        # TODO: test if something changed to safe on resources
        if self.filter_spec is None:
            msg = "Filter must be set before processing."
            raise ValueError(msg)

        if not isinstance(self.filter_spec, np.ndarray):
            msg = "Filter representations other than numpy arrays are not supported yet."
            raise NotImplementedError(msg)

        if self.input_data_domain == "time":
            self.convolver.set_impulse_response(impulse_response=self.filter_spec)

        elif self.input_data_domain == "frequency":
            if not np.iscomplexobj(self.filter_spec):
                msg = "Filter arrays must be complex-valued."
                raise ValueError(msg)

            if self.filter_spec.ndim != 1:
                msg = "Filter arrays must be 1D."
                raise ValueError(msg)

            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                filter_spec = pf.Signal(
                    data=self.filter_spec,
                    sampling_rate=self.sample_rate,
                    domain="freq",
                    n_samples=None,
                )

            self.convolver.set_impulse_response(filter_spec.time[0, :])
        elif self.input_data_domain == "third_octave":
            if self.filter_spec.shape == (31,):
                self.filter_spec = np.array([self.filter_spec])

            if self.filter_spec.shape != (1, 31):
                msg = "Filter arrays must have shape (1, 31)."
                raise ValueError(msg)

            filter_has_phase = np.iscomplexobj(self.filter_spec)

            center_nominal, _ = pf.dsp.filter.fractional_octave_frequencies(num_fractions=3, frequency_range=(20, 20e3))  # type: ignore
            center_nominal = np.insert(center_nominal, 0, 20, axis=0)  # type: ignore

            freqs = np.linspace(0, self.sample_rate / 2, self._max_filter_length // 2 + 1)

            # TODO: use pf.dsp.InterpolateSpectrum?
            if filter_has_phase:
                magnitude = np.abs(self.filter_spec).T
                phase = np.unwrap(np.angle(self.filter_spec)).T

                magnitude_interpolator = PchipInterpolator(center_nominal, magnitude, extrapolate=True)
                phase_interpolator = PchipInterpolator(center_nominal, phase, extrapolate=True)

                filter_spec = pf.Signal(
                    data=magnitude_interpolator(freqs).T * np.exp(1j * phase_interpolator(freqs).T),
                    sampling_rate=self.sample_rate,
                    domain="freq",
                    n_samples=self._max_filter_length,
                )
            else:
                interpolator = PchipInterpolator(center_nominal, self.filter_spec.T, extrapolate=True)

                filter_spec = pf.Signal(
                    data=interpolator(freqs).T,
                    sampling_rate=self.sample_rate,
                    domain="freq",
                    n_samples=self._max_filter_length,
                )

                filter_spec = pf.dsp.minimum_phase(filter_spec, truncate=False)

            self.convolver.set_impulse_response(filter_spec.time[0, :])

        else:
            msg = f"Unknown input data domain '{self.input_data_domain}'."
            raise ValueError(msg)
