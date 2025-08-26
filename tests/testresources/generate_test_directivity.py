import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyfar as pf
import sofar as sf


def angles_to_r(azimuth, elevation, az_step=1.0, el_step=1.0):
    """
    Maps azimuth [0, 360) and elevation [-90, 90] to a unique scalar r in [0, 1].

    Args:
        azimuth (float or np.ndarray): Azimuth angle(s) in degrees, in [0, 360).
        elevation (float or np.ndarray): Elevation angle(s) in degrees, in [-90, 90].
        az_step (float, optional): Resolution step for azimuth in degrees. Defaults to 1.0.
        el_step (float, optional): Resolution step for elevation in degrees. Defaults to 1.0.

    Returns:
        float or np.ndarray: Encoded scalar(s) in [0, 1].
    """
    m = int(np.floor(360.0 / az_step))  # azimuth bins
    n = int(np.floor(180.0 / el_step))  # elevation bins

    i = np.round(azimuth / az_step).astype(int) % m
    j = np.round((elevation + 90.0) / el_step).astype(int)

    r_int = i + m * j
    return r_int / float(m * (n + 1) - 1)  # normalize to [0,1]


def r_to_angles(r, az_step=1.0, el_step=1.0):
    """
    Inverse mapping: recover azimuth and elevation from r in [0, 1].

    Args:
        r (float or np.ndarray): Encoded scalar(s) in [0, 1].
        az_step (float): Resolution step for azimuth in degrees.
        el_step (float): Resolution step for elevation in degrees.

    Returns:
        Tuple[float or np.ndarray, float or np.ndarray]:
            - azimuth: Recovered azimuth angle(s) in degrees.
            - elevation: Recovered elevation angle(s) in degrees.
    """
    m = int(np.floor(360.0 / az_step))
    n = int(np.floor(180.0 / el_step))

    r_int = np.round(r * (m * (n + 1) - 1)).astype(int)

    j = np.floor_divide(r_int, m)
    i = r_int - m * j

    azimuth = i * az_step
    elevation = j * el_step - 90.0
    return azimuth, elevation


def main():
    parser = argparse.ArgumentParser(description="Generate a test directivity file.")
    parser.add_argument("--step_size", type=float, default=5.0, help="Step size for azimuth and elevation angles.")
    parser.add_argument("--num_freq_bins", type=int, default=17, help="Number of frequency bins.")
    parser.add_argument("--show", action="store_true", help="Show the generated directivity plot.")
    args = parser.parse_args()

    step_size = args.step_size
    num_freq_bins = args.num_freq_bins
    azimuth = np.linspace(0, 360, int(360 / step_size), endpoint=False)
    elevation = np.linspace(-90, 90, int(180 / step_size))

    angle_grid = np.meshgrid(azimuth, elevation, indexing="ij")

    r = angles_to_r(angle_grid[0], angle_grid[1], az_step=step_size, el_step=step_size)

    # repeat r for each frequency bin
    r = np.repeat(r[:, :, np.newaxis], num_freq_bins, axis=2)

    # flatten the first two dimensions
    r = r.reshape(-1, num_freq_bins)

    r = r[np.newaxis, ...]  # add an empty first dimension for the measurements

    receiver_radius = 2 * np.ones_like(angle_grid[0])

    angle_grid_with_radius = np.concatenate(
        (angle_grid[0][..., np.newaxis], angle_grid[1][..., np.newaxis], receiver_radius[..., np.newaxis]), axis=-1
    )

    angle_grid_with_radius = angle_grid_with_radius.reshape(-1, 3)

    sofa = sf.Sofa("FreeFieldDirectivityTF")
    sofa.GLOBAL_Description = "Directivity for testing with unique values for each direction"
    sofa.delete("Description")
    sofa.SourcePosition = [0, 0, 0]
    sofa.ReceiverPosition = angle_grid_with_radius
    sofa.N = np.linspace(20, 20e3, num_freq_bins)
    sofa.Data_Real = r
    sofa.Data_Imag = np.zeros_like(r)

    file_dir = Path(__file__).parent

    sf.write_sofa(str(file_dir / "test_directivity.sofa"), sofa)

    if args.show:
        data, sources, receivers = pf.io.read_sofa(str(file_dir / "test_directivity.sofa"))

        sources.show(label="Source Position", color="blue")
        receivers.show(label="Receiver Position", color="red")

        plt.figure(figsize=(10, 5))
        pf.plot.freq(data)

        plt.show()
