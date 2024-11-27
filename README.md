# DOVELET[^1]

**D**SP for **O**utdoor **V**irtual **E**nvironments: **L**ayout and **E**valuation **T**estbed

![pipeline](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/pipeline.svg)
![coverage](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/coverage.svg)
![doc-coverage](https://ihta.pages.rwth-aachen.de/auralization/dovelet/docstr_coverage_badge.svg)

---

DOVELET is a evaluation and testing project for dynamic urban/outdoor auralizations.
It bridges the C++ based DSP features at IHTA to Python where it is much easier to prototype and evaluate DSP layouts for urban/outdoor auralizations.
Furthermore, this allows for quicker iterations and more flexibility as other Python libraries can be used to enhance the DSP pipeline.

The [documentation can be found here](https://ihta.pages.rwth-aachen.de/auralization/dovelet/).

## Running the tests

The included test suite has some options to tailor the tests.
The following options exist:

- **`--runslow`**: This will also run tests that are marked as slow.
- **`--plots`**: This will generate plots from the tests.

For `--runslow`, the hatch script `test_full` can be used.

Otherwise, the arguments can be passed to the `hatch` command as follows:

```bash
hatch run test --runslow --plots
```

## Pre-commit

This repository uses pre-commit to check that the code is formatted and linted correctly.
Make sure, that you have pre-commit installed and run the following command to install the hooks:

```bash
pre-commit install
```

[^1]: [Dovelet: A small or immature dove.](https://www.merriam-webster.com/dictionary/dovelet)
