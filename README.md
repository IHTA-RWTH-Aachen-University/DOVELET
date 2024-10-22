# DOVELET[^1]

**D**SP for **O**utdoor **V**irtual **E**nvironments: **L**ayout and **E**valuation **T**estbed

![pipeline](https://git.rwth-aachen.de/ihta/auralization/dovelet/badges/main/pipeline.svg)

---

DOVELET is a evaluation and testing project for dynamic urban/outdoor auralizations.
It bridges the C++ based DSP features at IHTA to Python where it is much easier to prototype and evaluate DSP layouts for urban/outdoor auralizations.
Furthermore, this allows for quicker iterations and more flexibility as other Python libraries can be used to enhance the DSP pipeline.

## Running an auralization

```
hatch run dovelet-app user_config=experiments/example_1.yaml
```

[^1]: [Dovelet: A small or immature dove.](https://www.merriam-webster.com/dictionary/dovelet)
