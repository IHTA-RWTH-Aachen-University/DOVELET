# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import xarray as xr

from dovelet.spatialization.base import SpatializationBase


class PassThrough(SpatializationBase):
    """
    Pass-through spatialization technique.

    This spatialization technique does not apply any spatialization to the input audio block.
    The input audio block is returned as is.
    """

    def __init__(self):
        self.output_channels = 1

    def process(self, input_block: np.ndarray, block_slice: xr.Dataset) -> np.ndarray:  # noqa: ARG002
        """
        Apply a pass-through spatialization to an input audio block.

        Args:
            input_block: Input audio block to be spatialized.
            block_slice: The xarray dataset slice containing the relevant parameters for the current block.
        """
        return input_block[np.newaxis, :]
