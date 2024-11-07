# DOVELET[^1]

**D**SP for **O**utdoor **V**irtual **E**nvironments: **L**ayout and **E**valuation **T**estbed

![pipeline](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/pipeline.svg)
![coverage](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/coverage.svg)

---

DOVELET is a evaluation and testing project for dynamic urban/outdoor auralizations.
It bridges the C++ based DSP features at IHTA to Python where it is much easier to prototype and evaluate DSP layouts for urban/outdoor auralizations.
Furthermore, this allows for quicker iterations and more flexibility as other Python libraries can be used to enhance the DSP pipeline.

## Running an auralization

```bash
hatch run dovelet-app +experiment=override
```

## Running the tests

The included test suite has some options to tailor the tests.
The following options exist:

- **`--runslow`**: This will also run tests that are marked as slow.
- **`--plots`**: This will generate plots from the tests.

For `--runslow`, the hatch script `test_full` can be used.

Otherwise, the aruments can be passed to the `hatch` command as follows:

```bash
hatch run test --runslow --plots
```

[^1]: [Dovelet: A small or immature dove.](https://www.merriam-webster.com/dictionary/dovelet)
