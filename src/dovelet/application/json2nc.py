# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyfar as pf
import xarray as xr


def read_prop_parameters(auralization_path: Path) -> xr.Dataset:
    """Read propagation parameters from JSON files in a directory.

    This function reads propagation parameters from JSON files in a directory
    and returns them as an xarray dataset. The JSON files must contain
    propagation parameters for auralization updates.

    The structure of the JSON files is as follows:
    ```json
    {
        "sound_source_id": 0,
        "sound_receiver_id": 0,
        "freq_vec": [ ... ], # optional
        "path_id_0": {
            "reflection_order": 0,
            "diffraction_order": 0,
            "spreading_loss": 0.0,
            "diffraction_gain": 0.0,
            "propagation_delay": 0.0,
            "air_attenuation_third_octaves": [ ... ], # list of floats, size of freq_vec or 31 for 1/3-octave bands
            "object_interaction_third_octaves": [ ... ], # as "air_attenuation_third_octaves"
            "object_interaction_third_octaves_phase": [ ... ], # optional, as "air_attenuation_third_octaves"
            "source_wavefront_normal": [ ... ], # 3D vector
            "receiver_wavefront_normal": [ ... ], # 3D vector
            "position": [ ... ] # 3D vector
        },
        "path_id_1": {
            ...
        },
        ...
    }
    ```
    The `freq_vec` key is optional and contains the frequency vector for the frequency dependent parameters.
    If not present, the frequency vector is generated from the 1/3-octave bands.
    Despite their name, the `air_attenuation_third_octaves` and `object_interaction_third_octaves` keys can also contain
    non 1/3-octave band data. The size of the list must match the size of the `freq_vec` key or be 31 for 1/3-octave bands.
    Furthermore, the `object_interaction_third_octaves_phase` key is optional and contains the phase information for the
    object interaction.
    This structure is repeated for each path in the auralization update.
    It also has to be noted, that the structure of the JSON files is still under development and subject to change.

    Args:
        auralization_path: Path to the directory containing the JSON files.

    Returns:
        xarray.Dataset: The propagation parameters as an xarray dataset, useable for auralization updates in dovelet.
    """
    if not isinstance(auralization_path, Path):
        auralization_path = Path(auralization_path)

    if not auralization_path.is_dir():
        msg = f"auralization_path must be a directory, not a file: {auralization_path}"
        raise ValueError(msg)

    json_files = list(auralization_path.glob("*.json"))

    prop_params_single_value: list[xr.DataArray] = []
    prop_params_third_oct: list[xr.DataArray] = []
    prop_params_vector: list[xr.DataArray] = []

    for json_file in json_files:
        with open(json_file) as f:
            data = json.load(f)

        if "freq_vec" in data:
            freq_vector = np.array(data["freq_vec"])
            data.pop("freq_vec")
        else:
            freq_vector: np.array = pf.dsp.filter.fractional_octave_frequencies(num_fractions=3)[0]  # type: ignore
            freq_vector = np.append(20, freq_vector)

        df = pd.DataFrame(data)

        df.drop(columns=["sound_receiver_id", "sound_source_id"], inplace=True)
        df.index.name = "propagation_parameter"

        df = df.transpose()
        df.index.name = "paths"

        df_single_value = df[
            [
                "sound_source_id",
                "sound_receiver_id",
                "reflection_order",
                "diffraction_order",
                "spreading_loss",
                "diffraction_gain",
                "propagation_delay",
            ]
        ]

        df_single_value = df_single_value.astype("float64")
        prop_params_single_value.append(df_single_value.to_xarray().to_dataarray(dim="propagation_parameter"))

        df_third_oct = df[
            [
                "air_attenuation_third_octaves",
                "object_interaction_third_octaves",
                "object_interaction_third_octaves_phase",
            ]
        ]

        third_oct_raw_values = df_third_oct.to_numpy()
        third_oct_result_shape = (*third_oct_raw_values.shape, freq_vector.size)

        result_array = np.full(third_oct_result_shape, dtype=float, fill_value=np.nan)

        for i in range(third_oct_raw_values.shape[0]):
            for j in range(third_oct_raw_values.shape[1]):
                octave_values = third_oct_raw_values[i, j]
                arr = np.array(octave_values)
                result_array[i, j, : arr.size] = arr

        da_third_oct = xr.DataArray(
            result_array,
            coords=[
                df_third_oct.index.values,
                df_third_oct.columns.values,
                freq_vector,
            ],  # type: ignore
            dims=["paths", "propagation_parameter", "frequency"],
        )

        prop_params_third_oct.append(da_third_oct)

        df_vector = df[
            [
                "source_wavefront_normal",
                "receiver_wavefront_normal",
                "position",
            ]
        ]

        num_vec_dim = 3
        vec_raw_values = df_vector.to_numpy()
        vec_result_shape = (*vec_raw_values.shape, num_vec_dim)

        result_array = np.full(vec_result_shape, dtype=float, fill_value=np.nan)

        for i in range(vec_raw_values.shape[0]):
            for j in range(vec_raw_values.shape[1]):
                vec_values = vec_raw_values[i, j]
                arr = np.array(vec_values)
                result_array[i, j, : arr.size] = arr

        da_vector = xr.DataArray(
            result_array,
            coords=[
                df_vector.index.values,
                df_vector.columns.values,
                ["x", "y", "z"],
            ],  # type: ignore
            dims=["paths", "propagation_parameter", "vector"],
        )

        prop_params_vector.append(da_vector)

    ds_single_value = xr.concat(prop_params_single_value, dim="block").to_dataset(dim="propagation_parameter")
    ds_third_oct = xr.concat(prop_params_third_oct, dim="block").to_dataset(dim="propagation_parameter")
    ds_vector = xr.concat(prop_params_vector, dim="block").to_dataset(dim="propagation_parameter")

    ds = xr.merge([ds_single_value, ds_third_oct, ds_vector])

    return ds.rename(
        {
            "air_attenuation_third_octaves": "air_attenuation",
            "object_interaction_third_octaves": "object_interaction",
            "object_interaction_third_octaves_phase": "object_interaction_phase",
        }
    )


def json2nc(auralization_path: Path, output_path: Path) -> None:
    """Convert JSON auralization update files to a NetCDF form.

    The primary logic is implemented in [`read_prop_parameters`][dovelet.application.json2nc.read_prop_parameters].

    Args:
        auralization_path: Path to the directory containing the JSON files.
        output_path: Output NetCDF file path to store to.
    """
    ds = read_prop_parameters(auralization_path)
    ds.to_netcdf(output_path)


def main():
    """Command line interface for json2nc."""
    parser = argparse.ArgumentParser(description="Convert JSON auralization update files to a NetCDF form.")
    parser.add_argument(
        "-i", "--input", type=Path, help="Path to the directory containing the JSON files.", required=True
    )
    parser.add_argument("-o", "--output", type=Path, help="Output NetCDF file.", default="propagation_parameters.nc")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite the output file if it exists.")
    args = parser.parse_args()

    if args.output.is_dir():
        msg = f"Output must be a file, not a directory: {args.output}"
        raise ValueError(msg)

    if args.output.suffix != ".nc":
        args.output = args.output.with_suffix(".nc")

    if not args.output.parent.exists():
        args.output.parent.mkdir(parents=True)

    if not args.input.is_dir():
        msg = f"Input must be a directory, not a file: {args.input}"
        raise ValueError(msg)

    if args.output.exists() and not args.force:
        msg = f"Output file already exists: {args.output}. Use -f to overwrite."
        raise FileExistsError(msg)

    json2nc(args.input, args.output)


if __name__ == "__main__":
    main()
