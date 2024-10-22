from dataclasses import dataclass, field

from dovelet.auralization_engine import AuralizationEngine, AuralizationEngineConfig
from pathlib import Path
import hydra
from hydra.core.config_store import ConfigStore
import pyfar as pf
import xarray as xr
from typing import Any
from hydra.utils import get_original_cwd
from omegaconf import MISSING
from omegaconf import OmegaConf

# https://github.com/facebookresearch/hydra/issues/386#issuecomment-616127618

@dataclass
class DoveletConfig:
    input_audio: Path
    output_audio: Path
    block_size: int
    sample_rate: int
    auralization_parameter_dataset: Path
    engine_config: AuralizationEngineConfig
    user_config: Path | None = None

cs = ConfigStore.instance()
cs.store(name="dovelet_config_schema", node=DoveletConfig)


@hydra.main(
    version_base=None,
    config_name="config",
    config_path="conf",
)
def main(cfg: DoveletConfig) -> None:

    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir

    if cfg.user_config is not None:
        print("User config found. Merging with default config.")
        user_config = OmegaConf.load(cfg.user_config)
        cfg = OmegaConf.merge(cfg, user_config)

    print(OmegaConf.to_yaml(cfg))

    # engine = AuralizationEngine(cfg.engine_config)

    # input_audio = pf.io.read_audio(cfg.input_audio)

    # if not input_audio:
    #     msg = f"Could not read audio file '{cfg.input_audio}'."
    #     raise ValueError(msg)

    # auralization_parameters_dataset = xr.open_dataset(
    #     get_original_cwd() / cfg.auralization_parameter_dataset
    # )

    # print(auralization_parameters_dataset)

    # output_audio = engine.auralize(
    #     input_audio=input_audio,
    #     auralization_parameters_dataset=auralization_parameters_dataset,
    #     block_size=cfg.block_size,
    #     sample_rate=cfg.sample_rate,
    # )

    # pf.io.write_audio(output_audio, output_dir / cfg.output_audio)


if __name__ == "__main__":
    main()
