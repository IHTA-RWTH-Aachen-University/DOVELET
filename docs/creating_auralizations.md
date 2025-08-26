# Creating Auralizations

The main purpose of DOVELET is to create auralizations.
For this, DOVELET offers the `dovelet-app` application.
This is a [`hydra`](https://hydra.cc/){target="_blank"} based application that can be supplied with the necessary input parameters to create a finished auralization.
`hydra` is a powerful configuration system that allows for complex configurations to be defined in a structured way.
Furthermore, `hydra` uses a well-defined output directory structure that makes it easy to find the results of the auralization.
`dovelet-app` extends this system by also storing the current git commit hash as well as any un-committed changes in the repository.

## Running the Application

In order to run an auralization, the following files are required:

1. A NetCDF dataset containing the auralization parameters. See [Auralization Parameters](auralization_param_dataset.md) for more information.
2. An audio file containing the signal to be auralized.
   This file should be longer than the auralization duration.
   Furthermore, the number of channels in the audio file should match the number of sound sources in the auralization parameters.
3. A configuration file for the auralization. In a specific folder, see below for more information.

The configuration file is a YAML file that contains the necessary parameters for the auralization.
An example configuration file can be found in the `examples` directory of the repository.
The configuration file must contain the following parameters:

```yaml
input_audio: data/pink_noise.wav
auralization_parameter_dataset: data/pynamic_test_scene.nc
block_size: 256
sample_rate: 44100
```

Please note, that the `block_size` as well as the `sample_rate` should match the values used in the auralization parameters dataset.
Furthermore, it is recommended to set the `name` parameter in the configuration file.
This will influence the output directory structure.

The full list of parameters that can be set in the configuration file can be found in the API documentation of the [application](api/applications.md/#dovelet.application.__main__.DoveletConfig) as well as the [auralization engine](api/auralization_engine.md/#dovelet.auralization_engine.AuralizationEngineConfig).

With a valid configuration file, the auralization can be started using the following command:

```bash
dovelet-app +experiment=<name of the experiment config>
```

!!! warning
    When developing DOVELET, `hatch` should be used to call the `dovelet-app` application.
    As such, the command should be:

    ```bash
    hatch run dovelet-app +experiment=<name of the experiment config>
    ```

This is the basic usage of the `dovelet-app` application where the entire configuration is supplied via the command line.
In this case an experiment is intended to be a single auralization.

The experiment config must be in a specific folder structure inside one of `hydra`s search paths.
The current search paths can be found using the following command:

```bash
dovelet-app --info searchpath
```

Additional search paths can be added via

```bash
dovelet-app hydra.searchpath="extend_list(file://foo)"
```

Note, that this feature seems to need `hydra` version 2.0.0 or higher which is not yet released at the time of writing.

### Running experiments

In addition to the examples, the repository also contains a `user_configs` directory.
This directory can be used to store custom configurations and experiments of the user.
An example configuration that tests different auralization engine configs is included for reference.

The command is the same as for the basic usage, so for the example configuration in the `user_configs` directory:

```bash
dovelet-app +experiment=user_experiment_example
```

### Useful command examples

Below are some commands that can be useful when working with the `dovelet-app` application.

Sweep different pipeline configurations with the same auralization parameters:

```bash
dovelet-app --multirun +experiment=dovelet_gain_no_nan-tri,dovelet_gain-tri,ihta_gain-tri +experiment.auralization_parameter_dataset=dataset.nc
```

#### Overwriting syntax

When overwriting a configuration parameter, the syntax is as follows:

```raw
+experiment.<parameter>=<value>
```

When overwriting a default list, for example the `engine_config`, the syntax is as follows:

```raw
+experiment/engine_config=dovelet_sota
```

Note the difference between the two syntaxes, one uses a dot and the other a slash.
Also refer to the [hydra documentation](https://hydra.cc/docs/advanced/override_grammar/basic/#basic-examples) for more information.

## Adding directivities

Please note, that currently in order to utilize directivities, the propagation parameterset has to contain `receiver_wavefront_rotation` and `source_wavefront_rotation` quaternions.

### Source directivities

Source directivities can be configured via the [`DoveletConfig.source_directivity_mapping`](../api/auralization_engine/#dovelet.auralization_engine.AuralizationEngineConfig.source_directivity_mapping).
This parameter maps the sound source IDs that are defined in the propagation parameter dataset to directivity `SOFA` files.
Currently, only `SOFA` files (with Convention `FreeFieldDirectivityTF`) are tested for directivities.
The mapping is a dictionary where the keys are the sound source IDs and the values are the paths to the `SOFA` files.
Note, that the source IDs must match for the directivities to be applied correctly.
If the `SOFA` file is not an absolute path, it will be resolved relative to the current working directory.

### Receiver directivities

Receiver directivities are applied in the spatialization step.
Within the context of DOVELET, head related transfer-functions are also considered as directivities.
With it we can generate binaural auralizations.
To configure the directivities, the  [`DoveletConfig.spatialization_type`](../api/auralization_engine/#dovelet.auralization_engine.AuralizationEngineConfig.spatialization_type) and [`DoveletConfig.spatialization_kwargs`](../api/auralization_engine/#dovelet.auralization_engine.AuralizationEngineConfig.spatialization_kwargs) have to be adapted.
First, the `spatialization_type` has to be set to [`"Directivity"`](../api/spatialization/#dovelet.spatialization.directivity.Directivity).
Using the `spatialization_kwargs`, the utilized directivity can be defined.
For example:

```yaml
spatialization_kwargs:
  directivity_file: <path to SOFA file>
```

Here, `SOFA` files with the `FreeFieldDirectivityTF`, `SimpleFreeFieldHRIR` and `FreeFieldHRIR` convention can be used to define the directivity characteristics of the receiver.
