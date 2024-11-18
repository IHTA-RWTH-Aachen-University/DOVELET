# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

from dovelet.application.json2nc import json2nc


def paths2nc(input_dir: Path, output_file: Path, parameter_dir: Path | None = None):
    """
    Convert JSON path lists to an auralization parameter NetCDF form.

    Currently, the JSON files must follow the outdated path list format as returned by [`pigeon`](https://www.virtualacoustics.de/GA/iem/#pigeon)
    The paths are read using Matlab and the auralization parameters are calculated using the [`ITA toolbox`](https://git.rwth-aachen.de/ita/toolbox).
    As such, make sure both Matlab and the ITA toolbox are available on the system.
    The resulting propagation parameters are stored in JSON files in a temporary directory and then converted to a NetCDF file via [`json2nc`][dovelet.application.json2nc.json2nc].

    Args:
        input_dir: Path to the directory containing the JSON files.
        output_file: Output NetCDF file path to store to.
        parameter_dir: Directory to store the intermediate JSON files. If not given, a temporary directory is used.
    """
    matlab_exe = shutil.which("matlab")

    if not parameter_dir:
        temp_dir = Path(tempfile.gettempdir()) / "dovelet-path2nc"
    else:
        temp_dir = parameter_dir
        temp_dir = temp_dir.resolve()

    temp_dir.mkdir(exist_ok=True)

    if not matlab_exe:
        warnings.warn(
            "Matlab is not available on the path; no filter will be created",
            stacklevel=2,
        )
        return

    script_dir = Path(__file__).parent.resolve()
    matlab_script_file = script_dir / "paths2param.m"
    combined_order = 2

    matlab_batch = f"""
    input_dir = '{input_dir}';
    output_dir = '{temp_dir}';
    combined_order = {combined_order};
    run('{matlab_script_file}')"""

    result = subprocess.run([matlab_exe, "-batch", matlab_batch], capture_output=True, check=False)

    if result.returncode != 0:
        msg = f"Matlab error: {result.stderr.decode()}"
        raise RuntimeError(msg)

    json2nc(temp_dir, output_file)

    if not parameter_dir:
        shutil.rmtree(temp_dir)


def main():
    """Command line interface for paths2nc."""
    parser = argparse.ArgumentParser(description="Convert JSON path lists to an auralization parameter NetCDF form.")
    parser.add_argument(
        "-i", "--input", type=Path, help="Path to the directory containing the JSON files.", required=True
    )
    parser.add_argument("-o", "--output", type=Path, help="Output NetCDF file.", default="propagation_parameters.nc")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite the output file if it exists.")
    parser.add_argument(
        "-p",
        "--parameter-dir",
        type=Path,
        help="Directory to store the intermediate JSON files.",
        default=None,
    )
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

    paths2nc(args.input, args.output, args.parameter_dir)


if __name__ == "__main__":
    main()
