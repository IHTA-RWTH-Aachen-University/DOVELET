# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from typing import Literal

import numpy as np

from dovelet.audio_processor.base import FilterProcessor
from dovelet_core import MagnitudeFilterBank, ThirdOctFilterBankRealization


class IHTAFilterBank(FilterProcessor):
    """
    Audio processor implementing a third-octave filter bank.

    This audio processor wraps the `MagnitudeFilterBank` class from the `dovelet_core` package from ITADSP.

    The filter can be given as a third-octave band filter via the [`filter_spec`][dovelet.audio_processor.ihta_filter_bank.IHTAFilterBank.filter_spec].
    This cannot include the phase information, only the magnitude information.

    Args:
        block_size: The size of the audio block to be processed.
        sample_rate: The sample rate of the audio data.
        filter_realization: The realization of the filter bank to be used. Must be one of 'IIR', 'FIR', 'Burg4', 'Burg10'.
    """

    def __init__(
        self,
        block_size: int,
        sample_rate: int,
        filter_realization: Literal["IIR", "FIR", "Burg4", "Burg10"] = "IIR",
    ):
        super().__init__(block_size, sample_rate)

        realization = None
        if filter_realization == "IIR":
            realization = ThirdOctFilterBankRealization.IIR_BIQUADS_ORDER10
        elif filter_realization == "FIR":
            realization = ThirdOctFilterBankRealization.FIR_SPLINE_LINEAR_PHASE
        elif filter_realization == "Burg4":
            realization = ThirdOctFilterBankRealization.IIR_BURG_ORDER4
        elif filter_realization == "Burg10":
            realization = ThirdOctFilterBankRealization.IIR_BURG_ORDER10
        else:
            msg = f"Invalid filter realization '{filter_realization}', must be one of 'IIR', 'FIR', 'Burg4', 'Burg10'."
            raise ValueError(msg)

        self.filter_processor = MagnitudeFilterBank(sample_rate=sample_rate, block_size=block_size, method=realization)

        self._input_data_domain = "third_octave"

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Process the audio data with the filter bank.

        Args:
            audio: The audio data to be processed. Must be a 1D numpy array.

        Returns:
            The processed audio data.

        Raises:
            ValueError: If the audio data has more than one channel.
            NotImplementedError: If the filter representation is not a numpy array.
            NotImplementedError: If the filter array has an invalid shape.
        """
        if audio.ndim != 1 and audio.shape[0] != 1:
            msg = "Audio input must have exactly one channel."
            raise ValueError(msg)
        if audio.ndim == 2 and audio.shape[0] == 1:  # noqa: PLR2004
            audio = audio[0]

        if self.filter_spec is None:
            msg = "Filter must be set before processing."
            raise ValueError(msg)

        if not isinstance(self.filter_spec, np.ndarray):
            msg = "Filter representations other than numpy arrays are not supported yet."
            raise NotImplementedError(msg)

        if self.filter_spec.shape == (31,):
            self.filter_spec = np.array([self.filter_spec])

        if self.filter_spec.shape != (1, 31):
            msg = "Filter arrays must have shape (1, 31)."
            raise NotImplementedError(msg)

        self.filter_processor.set_magnitudes(self.filter_spec)

        return self.filter_processor.process(audio)  # type: ignore
