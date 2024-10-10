import numpy as np
from numpy.testing import assert_array_equal

import dovelet_core as core


def test_simovdl_zero_delay():
    stateful_gain = core.StatefulSmoothedGain(
        1.0, core.StatefulSmoothedGain.FadingMode.LINEAR
    )

    block = np.ones(8, dtype=np.float32)

    output = stateful_gain.process(block)

    assert_array_equal(output, block)

    new_gain = 0.5
    stateful_gain.set_gain(new_gain)

    output = stateful_gain.process(block)

    assert_array_equal(output, block * np.linspace(1.0, new_gain, 9)[:-1])
