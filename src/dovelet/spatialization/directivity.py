# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyfar as pf

if TYPE_CHECKING:
    import xarray as xr

from dovelet._helpers.directivity_functions import get_directivity_from_orientation, interpolate_directivity
from dovelet.spatialization.base import SpatializationBase


class CustomDirectivity(SpatializationBase):
    """
    Spatialization class that can apply directivities to the paths signal.

    The class will broadcast a single path signal to all directivity channels.
    As a result, this can be used to create a binaural synthesis or add a microphone directivity.

    Args:
        block_size: The block size for processing.
        sampling_rate: The sampling rate of the audio signal.
        directivity_file: The path to the directivity file.

    Raises:
        ValueError: If the directivity file is not provided.
    """

    def __init__(
        self,
        block_size: int,
        sampling_rate: int,
        directivity_file: Path | str | None = None,
    ):
        super().__init__(block_size, sampling_rate)

        if directivity_file is None:
            msg = "Directivity file must be provided for Directivity spatialization."
            raise ValueError(msg)

        dummy_directivity = get_directivity_from_orientation(
            np.array([1, 0, 0, 0]), directivity_file, directivity_type="receiver"
        )
        self.output_channels = dummy_directivity.cshape[0]
        self.directivity_file = Path(directivity_file)

        if not isinstance(dummy_directivity, pf.Signal):
            dummy_directivity = interpolate_directivity(
                dummy_directivity, num_samples=block_size, sampling_rate=sampling_rate
            )
        self.filter = pf.FilterFIR(dummy_directivity.time, sampling_rate=sampling_rate)
        self.prev_filter = None
        self.filter_initialized = None
        self.veryend = None

    def process(self, input_block: np.ndarray, block_slice: xr.Dataset) -> np.ndarray:
        """
        Apply a directivity filter to an input audio block.

        Args:
            input_block: Input audio block to be spatialized.
            block_slice: The xarray dataset slice containing the relevant parameters for the current block.
        """
        if "receiver_wavefront_rotation" in block_slice:
            orientation_quaternion = block_slice["receiver_wavefront_rotation"].values
        else:
            msg = "Currently `receiver_wavefront_rotation` must be provided in the block slice."
            raise NotImplementedError(msg)

        if self.prev_filter is None:
            self.prev_filter=np.repeat(self.filter.coefficients[np.newaxis,...],
                                       orientation_quaternion.shape[0], axis=0)
            
        if self.veryend is None:
            self.veryend = np.zeros(((orientation_quaternion.shape[0],)+(self.filter.coefficients.shape[-1],)))

        
        if self.filter_initialized is None:
            self.filter_initialized = np.zeros((orientation_quaternion.shape[0],),dtype=bool)
        
        dummydir = get_directivity_from_orientation(np.array([0,0,0,1]), self.directivity_file, directivity_type="receiver")

        out = np.zeros((dummydir.cshape[0],) + input_block.shape)

        for i,ori in enumerate(orientation_quaternion):
            if not np.isnan(ori).any():
                directivity = get_directivity_from_orientation(
                        ori, self.directivity_file, directivity_type="receiver"
                    )

                #if not isinstance(directivity, pf.Signal):
                directivity = interpolate_directivity(
                    directivity, num_samples=directivity.n_samples, sampling_rate=self.sample_rate
                )

                if not self.filter_initialized[i]:
                    self.filter.init_state(input_block.shape[:-2]+(1,), "zeros")
                    self.filter_initialized[i] = True

                self.filter.coefficients = directivity.time
                
                self.prev_filter[i,...] = self.filter.coefficients
 
            else:
                self.filter.coefficients = self.prev_filter[i,...]
            
            buffer = np.append(self.veryend[i],
                               input_block[i])
            
            out[:,i,:] = self.filter.process(pf.Signal(buffer, sampling_rate=self.sample_rate)).time[...,0,self.veryend.shape[-1]:]

            self.veryend[i]=input_block[i,...,input_block.shape[-1]-self.veryend.shape[-1]:]
        
        return out
