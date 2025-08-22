# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr


class SpatializationBase(ABC):
    """
    Abstract base class for spatialization techniques.
    """

    output_channels: int | None = None
    """Number of output channels of the spatialization technique."""

    block_size: int
    """Size of the audio blocks to be processed."""

    sample_rate: int
    """Sampling rate of the audio blocks to be processed."""

    def __init__(self, block_size: int, sample_rate: int):
        self.block_size = block_size
        self.sample_rate = sample_rate

    @abstractmethod
    def process(self, input_block: np.ndarray, block_slice: xr.Dataset) -> np.ndarray:
        """
        Abstract method to apply a spatialization to an input audio block.

        Args:
            input_block: Input audio block to be spatialized.
            block_slice: The xarray dataset slice containing the relevant parameters for the current block.
        """
