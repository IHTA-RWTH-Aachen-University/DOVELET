# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import xarray as xr

from dovelet.spatialization.base import SpatializationBase


class PassThrough(SpatializationBase):
    def __init__(self):
        self.output_channels = 1

    def process(self, input_block: np.ndarray, wavefront_normal: xr.Dataset) -> np.ndarray:  # noqa: ARG002
        return input_block[np.newaxis, :]
