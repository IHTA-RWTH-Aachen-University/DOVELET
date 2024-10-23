# SPDX-FileCopyrightText: 2024-present Pascal Palenda <ppa@akustik.rwth-aachen.de>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from dovelet.auralization_engine import AuralizationEngineConfig
from dovelet.application.__main__ import main, DoveletConfig, BaseConfig
from pathlib import Path
from omegaconf import OmegaConf
from hydra import initialize, compose


def test_main_app(resource_path, tmp_path):
    # engine_config = AuralizationEngineConfig(
    #     delay_processor_type="IHTASimoVDL",
    #     filter_processor_type="IHTAFilterBank",
    #     gain_processor_type="IHTAStatefulSmoothedGain",
    # )
    # dovelet_config = DoveletConfig(
    #     name="test_run",
    #     input_audio=resource_path / "triangle_wave.wav",
    #     output_audio=Path("auralization.wav"),
    #     block_size=256,
    #     sample_rate=44100,
    #     auralization_parameter_dataset=resource_path / "pynamic_test_scene.nc",
    #     engine_config=engine_config,
    # )
    # cfg = OmegaConf.create(BaseConfig(experiment=dovelet_config))

    input_audio = resource_path / "triangle_wave.wav"
    aura_params = resource_path / "pynamic_test_scene.nc"

    with initialize(version_base=None, config_path="conf"):
        cfg = compose(
            config_name="test_main_app",
            overrides=[
                f"+experiment.input_audio={input_audio}",
                f"+experiment.auralization_parameter_dataset={aura_params}",
            ],
        )
        print(OmegaConf.to_yaml(cfg))
        # main(cfg)
