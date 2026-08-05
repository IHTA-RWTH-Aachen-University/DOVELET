# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Change executable entrypoint to `hydra_main()` (!40)
- Add empty `dovelet.application.conf.__init__` file to fix `hydra.missing_init_py` error (!40)

## [0.3.1] - 2025-09-19

### Fixed

- Disable free threading python

## [0.3.0] - 2025-09-18

### Added

- Support invalidation of VDL read heads to support better auralization (!30)
- Directivity support, includes binaural synthesis support (!33)
- Gain fading can handle variable (number of samples) fading length (!34)
- vdl pipeline can hold the last block for variable number of blocks when NaN block arrives (!34)
- UnityGain audio processor that just passes the input to the output (!36)
- Option to apply gain via the filter bank (!36)

### Changed

- Minor improvements to the console output during auralizations (!31)
- Gain and convolver fading can handle NaN blocks (!34)
- Fix to correctly pass all paths to the pipeline, caused by incorrect handling of NaN/non-existent paths (!35)
- dovelet_core: set fixed CMake version to fix issues with newer CMake versions in third party dependencies (!37)
- Release to IHTA Package Registry (!39)
- Update submodules (!39)

### Fixed

- path-source-receiver-mapping fails with order limiting due to only NaN data (!38)

## [0.2.0] - 2025-02-26

### Added

- `OmegaConf` file printing resolver (!23)
- Add caching for auralization parameter calculation (!24)
- `IHTAConvolver` add option to not fade the initial impulse response (!25)
- Add the basis for spatialization in the auralization engine (!26)
- Add the option to return all paths separately in the auralization engine (!26)
- Configure `cibuildwheel` for dovelet-code (!27)
- Add a heuristic path duration exclude method to the main app (!28)
- Miscelanous improvements (!29)
    - Improve the log output for the considered paths
    - Add a diffraction fading function

### Changed

- Only run CI preparation job when needed (!22)
- `IHTAConvolver` change the default value of the `exchange_function` to `switch` (!25)
- Adapt the main application to the new auralization engine (!26)

## [0.1.0] - 2024-11-28

### Added

- Initial project setup with OSS files
- Add python bindings from IHTA C++ code to Python in `dovelet_core` (!1, !3)
    - `SIMOVDL`
    - `fading_function`
    - `MagnitudeFilterBank`
    - `StatefulSmoothedGain`
- Add pipeline badge to `README.md` (!2, !3)
- Add `dovelet` implementation (!4)
- Pass kwargs to processors in pipeline (!5)
- Implement the auralization engine for creating auralizations from propagation parameters (NetCDF) (!6)
- Coverage config (!7)
- Continuous integration (!7)
- Main application based on hydra (!8)
- Auralization engine: VDL prefill (!9)
- `dovelet_core` ITAConvolver (!9)
- Add possibility to include phase in the auralization (!10)
- MISC todos (!11, #1)
- Documentation (!12)
- Native python gain with `nan_switch` (!13)
- Supply auralization parameters as path lists or propagation updates (!14)
- Add `mypy` type checking (!15)
- Option to limit the order of the paths in the auralization (!16)
- Option to exclude paths from the auralization (!17)
- Add post-processing pipeline with plotting (!18)
- Improve the input data domain handling (!19)
- Make some release preparations (!20)
    - prepare for distribution
    - version bumping
    - CHANGELOG update
    - Doc improvements
    - `hydra` config improvements
- Add CI job to check if the CHANGELOG was updated in a merge request (!21)
