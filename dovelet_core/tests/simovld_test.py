import dovelet_core as core
import numpy as np
from numpy.testing import assert_array_equal


def test_simovdl_zero_delay():
    vdl = core.SIMOVDL(sample_rate=16, block_size=8, max_delay_samples=32)

    block = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6], dtype=np.float32)

    vdl.write_block(block)

    cursor = vdl.add_cursor()

    data = vdl.read_block(cursor)

    assert_array_equal(data, block)


def test_simovdl_block_delay():
    vdl = core.SIMOVDL(sample_rate=16, block_size=8, max_delay_samples=32)

    block = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6], dtype=np.float32)

    vdl.write_block(block)

    cursor = vdl.add_cursor()

    vdl.set_delay(cursor, 8)

    data = vdl.read_block(cursor)
    assert_array_equal(data, np.zeros((8,)))

    data = vdl.read_block(cursor)
    assert_array_equal(data, np.zeros((8,)))

    vdl.increment()

    data = vdl.read_block_and_increment()
    assert_array_equal(data[0], block)

    data = vdl.read_block(cursor)
    assert_array_equal(data, np.zeros((8,)))


def test_simovld_mutli_cursor():
    vdl = core.SIMOVDL(sample_rate=16, block_size=8, max_delay_samples=32)

    block = np.random.random_sample((8,)).astype(np.float32)

    delayed_block = np.zeros((8,))
    delayed_block[4:] = block[:4]

    vdl.write_block(block)

    cursor1 = vdl.add_cursor()
    cursor2 = vdl.add_cursor()

    vdl.set_delay(cursor1, 8)
    vdl.set_delay(cursor2, 4)

    data = vdl.read_block_and_increment()

    assert data.shape == (2, 8)

    assert_array_equal(data[0], np.zeros((8,)))
    assert_array_equal(data[1], delayed_block)
