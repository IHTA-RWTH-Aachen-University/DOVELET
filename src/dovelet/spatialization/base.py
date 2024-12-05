# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod

import numpy as np
import xarray as xr


class SpatializationBase(ABC):
    """
    Abstract base class for spatialization techniques.
    """

    @abstractmethod
    def process(self, input_block: np.ndarray, wavefront_normal: xr.Dataset) -> np.ndarray:
        """
        Abstract method to apply a spatialization to an input audio block.

        Args:
            input_block: Input audio block to be spatialized.
        """
