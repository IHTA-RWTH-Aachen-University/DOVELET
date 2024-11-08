# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import logging
from dataclasses import dataclass
from pathlib import Path

import hydra
import pyfar as pf
import xarray as xr
from hydra.core.config_store import ConfigStore
from hydra.utils import get_original_cwd
from omegaconf import MISSING, OmegaConf

from dovelet.auralization_engine import AuralizationEngine, AuralizationEngineConfig

log = logging.getLogger("dovelet-app")


@dataclass
class DoveletConfig:
    name: str
    input_audio: Path
    output_audio: Path
    block_size: int
    sample_rate: int
    auralization_parameter_dataset: Path
    engine_config: AuralizationEngineConfig
    vdl_pre_fill_blocks: int


@dataclass
class BaseConfig:
    experiment: DoveletConfig = MISSING


cs = ConfigStore.instance()
cs.store(name="dovelet_config_schema", node=DoveletConfig, group="experiment")
cs.store(name="base_config", node=BaseConfig)


@hydra.main(
    version_base=None,
    config_name="config",
    config_path="conf",
)
def hydra_main(cfg: BaseConfig) -> None:
    OmegaConf.to_object(cfg)
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir  # type: ignore

    config = cfg.experiment

    config.auralization_parameter_dataset = get_original_cwd() / config.auralization_parameter_dataset
    config.output_audio = output_dir / config.output_audio

    log.debug("Setup complete. Running main with config")

    main(config=config)


def main(config: DoveletConfig) -> None:
    engine = AuralizationEngine(config.engine_config)

    input_audio = pf.io.read_audio(config.input_audio)

    if not input_audio:
        msg = f"Could not read audio file '{config.input_audio}'."
        raise ValueError(msg)

    log.debug("Read input audio file.")

    auralization_parameters_dataset = xr.open_dataset(config.auralization_parameter_dataset)

    log.debug("Read auralization parameters. Starting auralization.")

    output_audio = engine.auralize(
        input_audio=input_audio,
        auralization_parameters_dataset=auralization_parameters_dataset,
        block_size=config.block_size,
        sample_rate=config.sample_rate,
        vdl_pre_fill_blocks=config.vdl_pre_fill_blocks,
    )

    log.debug("Auralization complete. Writing output audio.")

    pf.io.write_audio(output_audio, config.output_audio, "FLOAT")

    log.info("Output audio written to %s", config.output_audio)


if __name__ == "__main__":
    hydra_main()
