# Auralization Parameter Dataset

The auralization parameters for DOVELET are supplied via a NetCDF dataset.
The dataset is loaded using [`xarray`](http://xarray.pydata.org/en/stable/){target="_blank"}.
The expected structure of the dataset (as loaded by `xarray`) is as follows:

- Dimensions:
    - `block`: The block index.
    - `paths`: The paths index.
    - `frequency`: The frequency of frequency dependant parameters.
- Variables:
    - `sound_source_id`: The ID of the sound source. `Scalar`.
    - `sound_receiver_id`: The ID of the sound receiver. `Scalar`.
    - `spreading_loss`: The spreading loss. `Scalar`.
    - `diffraction_gain`: The diffraction gain. `Scalar`.
    - `propagation_delay`: The propagation delay. `Scalar`.
    - `air_attenuation`: The air attenuation. `N-D array`.
    - `object_interaction`: The object interaction. `N-D array`.
    - `object_interaction_phase`: The object interaction phase. `N-D array`. Depending on the configuration, this is also optional.

Optionally, the dataset can contain the following variables and dimensions:

- Dimensions:
    - `vector`: 3D Cartesian vector ('x', 'y', 'z').
- Variables:
    - `reflection_order`: The reflection order. `Scalar`.
    - `diffraction_order`: The diffraction order. `Scalar`.
    - `source_wavefront_normal`: The normal vector of the source wavefront. `3D vector`.
    - `receiver_wavefront_normal`: The normal vector of the receiver wavefront. `3D vector`.
    - `position`: The position of the sound receiver. `3D vector`.

As DOVELET as well as any accompanying projects are still under development the dataset structure may change in the future.
At the time of writing, this is the expected structure of the dataset.

## Example Dataset

The git repository contains an example dataset in the `examples` directory.
The dataset is stored in the NetCDF format and can be loaded using `xarray`.

## Creating a Dataset

In theory, a fitting dataset can be created using many different tools.
For example, Matlab can be used to create a dataset and save it in the NetCDF format.
With the release of PELICAN in [ITAPropagationModels](https://git.rwth-aachen.de/ita/ITAPropagationModels) it is the recommended way to create a dataset.

### [Deprecated]

In order to simplify the creation of a dataset, this repository contains helper applications that can convert either a folder containing propagation update `.json` files or a folder containing propagation path list `.json` files to a NetCDF dataset.

Using `hatch` the following command can be used to convert a folder containing propagation update `.json` files to a NetCDF dataset:

```bash
dovelet-json2nc --input /path/to/propagation_updates --output /path/to/output.nc
```

The structure of the `.json` files is described [in the function documentation of `read_prop_parameters`](api/applications.md/#dovelet.application.json2nc.read_prop_parameters).
As with the dataset structure, the structure of the `.json` files is subject to change.

Similarly, using `hatch` the following command can be used to convert a folder containing propagation path list `.json` files to a NetCDF dataset:

```bash
dovelet-paths2nc --input /path/to/propagation_paths --output /path/to/output.nc
```

Both applications also support a `--force` flag that overwrites the output file if it already exists.

The API for the two applications can be found here:

- [dovelet-json2nc](api/applications.md#dovelet-json2nc)
- [dovelet-paths2nc](api/applications.md#dovelet-paths2nc)
