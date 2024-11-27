# DOVELET[^1]

**D**SP for **O**utdoor **V**irtual **E**nvironments: **L**ayout and **E**valuation **T**estbed

![pipeline](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/pipeline.svg)
![coverage](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/coverage.svg)
![doc-coverage](docstr_coverage_badge.svg)

---

DOVELET is a evaluation and testing project for dynamic urban/outdoor auralizations.
It bridges the C++ based DSP features at IHTA to Python where it is much easier to prototype and evaluate DSP layouts for urban/outdoor auralizations.
Furthermore, this allows for quicker iterations and more flexibility as other Python libraries can be used to enhance the DSP pipeline.

## Running DOVELET

The basic usage of DOVELET is to run the `dovelet-app` application.

```bash
dovelet-app +experiment=<name of the experiment config>
```

!!! warning
    When developing DOVELET, `hatch` should be used to call the `dovelet-app` application.
    As such, the command should be:

    ```bash
    hatch run dovelet-app +experiment=<name of the experiment config>
    ```

For more information on how to run DOVELET, see the [Creating Auralizations](creating_auralizations.md) documentation.

## API Documentation

The API documentation can be found [here](api/index.md).

[^1]: [Dovelet: A small or immature dove.](https://www.merriam-webster.com/dictionary/dovelet)
