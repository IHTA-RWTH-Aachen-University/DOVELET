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

    @abstractmethod
    def process(self, input_block: np.ndarray, wavefront_normal: xr.Dataset) -> np.ndarray:
        """
        Abstract method to apply a spatialization to an input audio block.

        Args:
            input_block: Input audio block to be spatialized.
        """
