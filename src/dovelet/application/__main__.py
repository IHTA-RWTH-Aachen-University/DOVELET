# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import pyfar as pf
import xarray as xr
from hydra.core.config_store import ConfigStore
from hydra.utils import get_original_cwd, instantiate
from omegaconf import MISSING, OmegaConf

from dovelet._helpers.diffraction_fading import block_diffraction_fading
from dovelet._helpers.order_functions import limit_order
from dovelet._helpers.paths_functions import exclude_path_duration_limit, exclude_path_with_holes, exclude_paths
from dovelet.application.json2nc import json2nc
from dovelet.application.paths2nc import paths2nc
from dovelet.auralization_engine import AuralizationEngine, AuralizationEngineConfig

log = logging.getLogger("dovelet-app")

resolver_name = "file_print"
if not OmegaConf.has_resolver(resolver_name):
    OmegaConf.register_new_resolver(resolver_name, lambda x, n=-1: Path(Path(x).parts[n]).stem)
    """Register a new resolver to print the filename of a path.

    This resolver can be used to print the filename of a path in the configuration.
    The resolver takes an optional argument to specify the depth of the path.
    The default value is -1, which prints the last part of the path.

    Args:
        x: The path to print.
        n: The depth of the path to print.
    """

propagation_parameter_dataset_cache: dict[Path, Path] = {}


def convert_to_nc(input_path: Path, working_dir: Path, store_raw) -> Path:
    """Convert a directory of json files to a NetCDF file.

    This function reads the files in the input directory and converts them to a NetCDF file.
    Depending on the content of the files, the function uses either [`json2nc`][dovelet.application.json2nc.json2nc] or [`paths2nc`][dovelet.application.paths2nc.paths2nc] to convert the files.
    The check is done by reading the first file in the directory, which is assumed to be representative for all other files.
    If the file contains "propagation_paths", the function assumes that the files contain sound paths and calls [`paths2nc`][dovelet.application.paths2nc.paths2nc].

    Args:
        input_path: Path to the directory containing the json files.
        working_dir: Working directory to store additional files in.
        store_raw: Store the raw auralization parameters in the working directory.
    """
    if input_path in propagation_parameter_dataset_cache:
        log.info("Using cached propagation parameters.")
        return propagation_parameter_dataset_cache[input_path]

    with open(sorted(input_path.glob("*.json"))[0]) as f:
        data = json.load(f)

    output_file = working_dir / "propagation_parameters.nc"

    if "propagation_paths" in data:
        log.info("Converting propagation paths to NetCDF.")
        paths2nc(input_path, output_file, working_dir / "aura_updates" if store_raw else None)
    else:
        log.info("Converting auralization parameters to NetCDF.")
        json2nc(input_path, output_file)

    propagation_parameter_dataset_cache[input_path] = output_file

    return output_file


def write_output_audio(output_audio: pf.Signal, output_file: Path, *, separate_sr_pairs: bool) -> None:
    """Write the output audio to a file.

    This function writes the output audio to a file. If the output file format is not supported, a ValueError is raised.
    If `separate_sr_pairs` is set to `True`, the output audio is written to separate files for each source and receiver pair.
    If `separate_sr_pairs` is set to `False`, the output audio is flatten and written to a single file.

    Args:
        output_audio: The output audio to write.
        output_file: The path to the output file.
        separate_sr_pairs: Separate source and receiver pairs into different files.

    Raises:
        ValueError: If the output file format is not supported
    """
    output_channel_shape = output_audio.cshape

    if available_formats_dict := pf.io.audio_formats():
        available_formats = available_formats_dict.keys()

    if output_file.suffix[1:].upper() in available_formats:
        if separate_sr_pairs and output_channel_shape[0] > 1:
            for i in range(output_channel_shape[0]):
                pf.io.write_audio(
                    output_audio[i], output_file.with_name(f"{output_file.stem}_sr-{i}{output_file.suffix}"), "FLOAT"
                )
        else:
            pf.io.write_audio(output_audio.flatten(), output_file, "FLOAT")
    else:
        msg = f"Output format '{output_file.suffix[1:].upper()}' not supported."
        raise ValueError(msg)


@dataclass
class DoveletConfig:
    """Configuration for the dovelet application."""

    name: str
    """Name of the configuration."""
    input_audio: Path
    """Path to the input audio file."""
    output_audio: Path
    """Path to the output audio file."""
    block_size: int
    """Block size for the auralization in samples, musst align with the block size of the auralization parameters."""
    sample_rate: int
    """Sample rate of the audio files, must align with the sample rate of the auralization parameters."""
    auralization_parameter_dataset: Path
    """Path to the auralization parameters dataset.

    This can either be a NetCDF file or a directory containing json files.
    If a directory is provided, the application checks if the files contain sound paths or auralization parameters.
    The files are then loaded accordingly and converted to a NetCDF file using [`json2nc`][dovelet.application.json2nc.json2nc] or [`paths2nc`][dovelet.application.paths2nc.paths2nc].
    """
    engine_config: AuralizationEngineConfig
    """Configuration for the auralization engine."""
    vdl_pre_fill_blocks: int
    """Number of blocks to pre-fill the VDL with, see [`AuralizationEngine.auralize`][dovelet.auralization_engine.AuralizationEngine.auralize]."""
    working_dir: Path | None
    """Working directory for the auralization engine. Any additional files will be placed here."""
    store_raw_auralization_parameters: bool
    """Store the raw auralization parameters in the working directory."""

    reflection_order: int | None
    """The maximum reflection order to consider."""
    diffraction_order: int | None
    """The maximum diffraction order to consider."""
    combined_order: int | None
    """The maximum combined order to consider."""

    path_exclusion_regex: list[str] | None
    """List of regular expressions to exclude paths based on their name."""

    diffraction_fading_blocks: int
    """Number of blocks to fade diffraction gains."""

    separate_output_sr_pairs: bool = False
    """Separate source and receiver pairs into different files."""

    minimum_block_duration: int = 2
    """Minimum consecutive duration of a path in number of blocks.

    Paths are excluded if they contain sections of duration smaller or equal to the minimum block duration.
    A section is determined by counting the number of consecutive non-nan blocks in the path.

    This can be used to exclude paths that exist only for a short duration.
    These can be considered as artifacts and might not be relevant for the auralization.

    Note:
        This is a simple heuristic to exclude paths based on their duration.
        It does not consider the actual content of the paths and might exclude relevant paths and thus lead to artefacts.
    """

    min_hole_duration: int = 2
    """Minimum duration for a hole in the path to be excluded.

    Paths are excluded if they contain holes, i.e. sections where the path is not defined, that are smaller or equal to the minimum hole duration.
    A hole is determined by counting the number of consecutive nan blocks in the path.

    This can be used to exclude paths that drop out for a short duration.

    Note:
        This is a simple heuristic to exclude paths based on their duration.
        It does not consider the actual content of the paths and might exclude relevant paths and thus lead to artefacts.
    """


@dataclass
class BaseConfig:
    """Hydra base configuration for the dovelet application.

    The ``experiment`` field is used to store the actual configuration for the application.
    Using this, the configuration can be easily changed via the command line.

    ```
    dovelet-app +experiment=experiment_name
    ```
    """

    experiment: DoveletConfig = MISSING
    """The actual configuration for the auralization."""

    post_processing: dict[str, Any] | None = None
    """Optional post-processing steps to apply to the output audio."""


cs = ConfigStore.instance()
cs.store(name="dovelet_config_schema", node=DoveletConfig, group="experiment")
cs.store(name="base_config", node=BaseConfig)


@hydra.main(
    version_base=None,
    config_name="config",
    config_path="conf",
)
def hydra_main(cfg: BaseConfig) -> None:
    """Main function for the dovelet application.

    This function sets up the application and runs the main function with the provided configuration from hydra.

    Args:
        cfg: The hydra configuration for the application.
    """
    OmegaConf.to_object(cfg)
    output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)  # type: ignore

    config = cfg.experiment

    if not config.auralization_parameter_dataset.is_absolute():
        log.info("Converting relative paths to absolute paths.")
        config.auralization_parameter_dataset = get_original_cwd() / config.auralization_parameter_dataset

    config.output_audio = output_dir / config.output_audio
    if not config.working_dir:
        config.working_dir = output_dir

    log.debug("Setup complete. Running main with config")

    main(config=config)

    if cfg.post_processing:
        log.info("Running post processing steps.")

        auralization = pf.io.read_audio(config.output_audio)

        for step in cfg.post_processing:
            log.debug("Running post processing step %s", step)

            post_processing = instantiate(cfg.post_processing[step])

            post_processing.process(auralization, config)  # type: ignore


def main(config: DoveletConfig) -> None:
    """Main function for the dovelet application.

    This function reads the input audio file, the auralization parameters, and performs the auralization.
    The output audio is written to the specified output file.

    Args:
        config: A dataclass containing the configuration for the auralization.
    """
    engine = AuralizationEngine(config.engine_config)

    input_audio = pf.io.read_audio(config.input_audio)

    if not input_audio:
        msg = f"Could not read audio file '{config.input_audio}'."
        raise ValueError(msg)

    log.debug("Read input audio file.")

    if not config.working_dir:
        msg = "Working directory must be specified."
        raise ValueError(msg)

    if config.auralization_parameter_dataset.is_dir():
        log.debug("Got directory as auralization parameters. Converting to NetCDF.")
        config.auralization_parameter_dataset = convert_to_nc(
            config.auralization_parameter_dataset, config.working_dir, config.store_raw_auralization_parameters
        )

    auralization_parameters_dataset = xr.open_dataset(config.auralization_parameter_dataset)

    log.info(
        "Propagation parameter dataset loaded with %s paths.", len(auralization_parameters_dataset.coords["paths"])
    )

    log.debug("Read auralization parameters dataset.")

    auralization_parameters_dataset = exclude_path_duration_limit(
        auralization_parameters_dataset, min_block_duration=config.minimum_block_duration
    )

    auralization_parameters_dataset = exclude_path_with_holes(
        auralization_parameters_dataset, min_hole_duration=config.min_hole_duration
    )

    log.debug("Excluded paths based on duration.")

    auralization_parameters_dataset = limit_order(
        auralization_parameters_dataset,
        reflection_order=config.reflection_order,
        diffraction_order=config.diffraction_order,
        combined_order=config.combined_order,
    )

    log.info(
        "Limited order of auralization parameters. Now contains %s paths.",
        len(auralization_parameters_dataset.coords["paths"]),
    )

    if config.path_exclusion_regex:
        auralization_parameters_dataset = exclude_paths(
            auralization_parameters_dataset, exclude_regex=config.path_exclusion_regex
        )

        log.info(
            "Excluded paths from auralization parameters. Now contains %s paths.",
            len(auralization_parameters_dataset.coords["paths"]),
        )

    if config.diffraction_fading_blocks > 0:
        log.info("Apply diffraction fading.")
        auralization_parameters_dataset = block_diffraction_fading(
            auralization_parameters_dataset, fading_blocks=config.diffraction_fading_blocks
        )

    log.debug("Starting auralization.")

    output_audio = engine.auralize(
        input_audio=input_audio,
        auralization_parameters_dataset=auralization_parameters_dataset,
        block_size=config.block_size,
        sample_rate=config.sample_rate,
        vdl_pre_fill_blocks=config.vdl_pre_fill_blocks,
    )

    log.debug("Auralization complete. Writing output audio.")

    write_output_audio(output_audio, config.output_audio, separate_sr_pairs=config.separate_output_sr_pairs)

    log.info("Output audio written to %s", config.output_audio)


if __name__ == "__main__":
    hydra_main()
