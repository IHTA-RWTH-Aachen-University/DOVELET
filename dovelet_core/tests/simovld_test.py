import numpy as np
from numpy.testing import assert_array_equal

import dovelet_core as core


def test_simovdl_zero_delay():
    vdl = core.SIMOVDL(sample_rate=16, block_size=8, max_delay_samples=32)

    block = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6], dtype=np.float32)

    vdl.write_block(block)

    cursor = vdl.add_cursor()

    vdl.set_delay(cursor, 0)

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


def test_simovdl_resampling():
    block_size = 16
    num_blocks = 8
    num_pi = 2 * 4
    sample_rate = 32
    channel = 2
    initial_delay_time = block_size / sample_rate

    resampling_delta = 0.5

    delay_delta_time_pitch_down = (1 - (1 - resampling_delta)) * block_size / sample_rate
    delay_delta_time_pitch_up = (1 - (1 + resampling_delta)) * block_size / sample_rate

    vdl = core.SIMOVDL(
        sample_rate=sample_rate,
        block_size=block_size,
        max_delay_samples=2**10,
        vdl_algorithm=core.VDLAlgorithm.CUBIC_SPLINE_INTERPOLATION,
    )

    cursor_pitch_down = vdl.add_cursor()
    cursor_pitch_up = vdl.add_cursor()

    input_data = np.linspace(0, num_pi * np.pi, block_size * num_blocks).astype(np.float32)
    input_data = np.sin(input_data)

    result_data = np.zeros((channel, num_blocks * block_size))

    for i in range(num_blocks):
        vdl.write_block(input_data[i * block_size : (i + 1) * block_size])

        vdl.set_delay_time(cursor_pitch_down, initial_delay_time + i * delay_delta_time_pitch_down)
        vdl.set_delay_time(cursor_pitch_up, 4 * initial_delay_time + i * delay_delta_time_pitch_up)

        data = vdl.read_block_and_increment()
        result_data[:, i * block_size : (i + 1) * block_size] = data

    result_data = result_data.T

    result_fft = np.fft.rfft(result_data, axis=0)
    input_fft = np.fft.rfft(input_data)

    result_fft_idx = np.argmax(np.abs(result_fft), axis=0)
    input_fft_idx = np.argmax(np.abs(input_fft))
    expected_result_fft_idx = (
        np.array(
            [
                1 - resampling_delta,
                1 + resampling_delta,
            ]
        )
        * input_fft_idx
    )

    assert_array_equal(result_fft_idx, expected_result_fft_idx)


def test_simovdl_invalidate_cursor_with_nan_delay():
    vdl = core.SIMOVDL(sample_rate=16, block_size=8, max_delay_samples=32)

    ones = np.ones(8, dtype=np.float32)

    cursor = vdl.add_cursor()

    vdl.set_delay_time(cursor, 0)

    vdl.write_block(ones / 10)
    data = vdl.read_block_and_increment()
    assert_array_equal(data[0], ones / 10)

    vdl.set_delay_time(cursor, np.nan)

    vdl.write_block(ones / 8)
    data = vdl.read_block_and_increment()
    assert_array_equal(data[0], np.zeros((8,), dtype=np.float32))

    vdl.set_delay(cursor, 8)

    vdl.write_block(ones / 5)
    data = vdl.read_block_and_increment()
    assert_array_equal(data[0], ones / 8)

    vdl.write_block(ones / 4)
    data = vdl.read_block_and_increment()
    assert_array_equal(data[0], ones / 5)
