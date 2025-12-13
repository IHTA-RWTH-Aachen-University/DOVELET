# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pyfar as pf
import scipy.spatial.transform as spt

DIRECTIVITY_CACHE: dict[Path, tuple[pf.Signal | pf.FrequencyData, pf.Coordinates, pf.Coordinates]] = {}


def interpolate_directivity(
    frequency_data: pf.FrequencyData, num_samples: int, sampling_rate: int, *, over_sampling_factor: int = 1
) -> pf.Signal:
    """
    Interpolate the directivity data to a higher resolution and apply minimum phase.

    As there can be the case where the low frequency content is not sampled sufficiently high, an over-sampling factor can be applied.
    This will interpolate the data to a higher frequency resolution.
    And then truncates the time samples to the originally requested number of samples.

    Args:
        frequency_data: The frequency data to interpolate.
        num_samples: The number of samples to generate.
        sampling_rate: The sampling rate of the original signal.
        over_sampling_factor: The factor by which to over-sample the signal.

    Returns:
        The interpolated signal.
    """
    num_samples_over_sampled = num_samples * over_sampling_factor

    interpolation = pf.dsp.InterpolateSpectrum(
        frequency_data, method="magnitude", kind=("next", "quadratic", "previous"), fscale="linear"
    )
    signal_interpolated = interpolation(num_samples_over_sampled, sampling_rate)

    signal_interpolated = pf.dsp.minimum_phase(signal_interpolated, truncate=False)

    signal_interpolated.time = signal_interpolated.time[..., :num_samples]

    return signal_interpolated


def get_directivity_from_orientation(
    orientation_quaternion: np.ndarray,
    directivity_file: Path | str,
    *,
    directivity_type: Literal["source", "receiver"] = "source",
    forward_direction: np.ndarray | None = None,
    scalar_first: bool = True,
) -> pf.Signal | pf.FrequencyData:
    """
    Get the directivity data for a given orientation from a directivity file.

    This method retrieves the directivity data corresponding to the specified orientation quaternion.
    In order to speed up the retrieval process, the directivity data is cached after the first access.

    Args:
        orientation_quaternion: A 1D numpy array of length 4 representing the orientation as a quaternion.
        directivity_file: The path to the directivity file (SOFA format).
        directivity_type: The type of directivity to retrieve (source or receiver).
        forward_direction: The forward direction vector (optional).
        scalar_first: Whether the quaternion is in scalar-first format (optional).

    Raises:
        ValueError: If the orientation quaternion is not a 1D array of length 4, or if an invalid directivity type is specified.
        FileNotFoundError: If the specified directivity file does not exist.

    Returns:
        The directivity data for the specified orientation.
    """
    if orientation_quaternion.shape != (4,):
        msg = "Orientation quaternion must be a 1D array of length 4."
        raise ValueError(msg)

    if not isinstance(directivity_file, Path):
        directivity_file = Path(directivity_file)

    if not directivity_file.exists():
        msg = f"Directivity file '{directivity_file}' does not exist."
        raise FileNotFoundError(msg)

    if directivity_type not in ["source", "receiver"]:
        msg = f"Invalid type '{directivity_type}'. Must be 'source' or 'receiver'."
        raise ValueError(msg)

    if directivity_file not in DIRECTIVITY_CACHE:
        data, source_coords, receiver_coords = pf.io.read_sofa(directivity_file)

        first_dim_size = -1
        if directivity_type == "source" and receiver_coords.csize <= 1:
            msg = "Directivity for the source only defines a single receiver point."
            warnings.warn(msg, stacklevel=2)

        if directivity_type == "receiver" and source_coords.csize <= 1:
            msg = "Directivity for the receiver only defines a single source point."
            warnings.warn(msg, stacklevel=2)

        first_dim_size = receiver_coords.csize if directivity_type == "source" else source_coords.csize

        while data.cdim > 1 and data.cshape[0] != first_dim_size and data.cshape[0] == 1:
            # remove the singleton dimension
            data.freq = data.freq.squeeze(axis=0)

        if data.cshape[0] != first_dim_size:
            msg = "Directivity data shape does not match expected shape."
            raise ValueError(msg)

        DIRECTIVITY_CACHE[directivity_file] = (data, source_coords, receiver_coords)

    directivity_data, source_coords, receiver_coords = DIRECTIVITY_CACHE[directivity_file]

    requested_direction = get_direction_from_orientation(
            orientation_quaternion, forward_direction=forward_direction, scalar_first=scalar_first
        )

    requested_direction.radius = source_coords.radius[0]
    if directivity_type == "source":
        idx, _ = receiver_coords.find_nearest(requested_direction)
        dir = directivity_data[idx]
    else:
        idx, dist = source_coords.find_nearest(requested_direction, k=3)
        if (dist==0).any():
            dir = directivity_data[idx[dist==0][0]]
        else:
            idx = np.array([ii[0] for ii in idx])
            d = 2*np.arctan(dist/2)
            dd = np.sum(d**2)/d**2
            ddd = dd/np.sum(dd)
            dir_select = directivity_data[idx,:]
            dir = directivity_data[0,:]
            dir.time = np.sum((dir_select.time.T*ddd).T, axis=0)
            
    return dir


def get_direction_from_orientation(
    orientation_quaternion: np.ndarray,
    *,
    forward_direction: np.ndarray | None = None,
    scalar_first: bool = True,
) -> pf.Coordinates:
    """
    Retrieves the direction vector corresponding to the specified orientation quaternion.

    Args:
        orientation_quaternion: A 1D numpy array of length 4 representing the orientation as a quaternion.
        forward_direction: A 1D numpy array of length 3 representing the forward direction (optional).
        scalar_first: Whether the quaternion is in scalar-first format (optional).

    Returns:
        The direction vector corresponding to the specified orientation quaternion.
    """
    if orientation_quaternion.shape != (4,):
        msg = "Orientation quaternion must be a 1D array of length 4."
        raise ValueError(msg)

    if forward_direction is not None and forward_direction.shape != (3,):
        msg = "Forward direction must be a 1D array of length 3."
        raise ValueError(msg)

    if forward_direction is None:
        forward_direction = np.array([1, 0, 0])

    # Convert quaternion to rotation matrix
    rotation = spt.Rotation.from_quat(orientation_quaternion, scalar_first=scalar_first)

    direction = rotation.apply(forward_direction)
    return pf.Coordinates.from_cartesian(direction[0], direction[1], direction[2])
