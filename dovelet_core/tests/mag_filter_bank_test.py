import pytest

import dovelet_core as core
import numpy as np
from numpy.testing import assert_array_equal


@pytest.mark.parametrize(
    "realization",
    [
        pytest.param(
            core.ThirdOctFilterBankRealization.FIR_SPLINE_LINEAR_PHASE,
            marks=pytest.mark.xfail,
        ),
        pytest.param(
            core.ThirdOctFilterBankRealization.IIR_BIQUADS_ORDER10,
            marks=pytest.mark.xfail,
        ),
        core.ThirdOctFilterBankRealization.IIR_BURG_ORDER4,
        core.ThirdOctFilterBankRealization.IIR_BURG_ORDER10,
    ],
)
@pytest.mark.xfail(reason="IIR and FIR fails")
def test_mag_filter_bank_identiy(realization):
    block_size = 8

    filter_bank = core.MagnitudeFilterBank(
        44100,
        block_size,
        realization,
    )

    filter_bank.set_magnitudes(np.ones((1, 31)), True)

    input = 2 * (np.random.random_sample((block_size,)).astype(np.float32) - 0.5)

    result = filter_bank.process(input)

    assert_array_equal(result, input)
