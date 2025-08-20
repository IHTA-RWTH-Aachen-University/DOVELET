# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pyfar as pf
import scipy.spatial.transform as spt


def get_direction_from_orientation(
    orientation_quaternion: np.ndarray,
    *,
    forward_direction: np.ndarray | None = None,
    scalar_first: bool = True,
) -> pf.Coordinates:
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
