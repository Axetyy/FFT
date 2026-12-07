import unittest

import numpy as np

from core.fft_at_home import (
    cooley_tukey_fft,
    cooley_tukey_ifft,
    fftfreq,
    fft2,
    ifft2,
    irfft2,
    rfft2,
)


def direct_dft(values, axis=-1, inverse=False):
    array = np.asarray(values, dtype=np.complex128)
    if axis < 0:
        axis += array.ndim
    length = array.shape[axis]
    samples = np.arange(length)
    frequencies = np.arange(length)
    sign = 1 if inverse else -1
    matrix = np.exp(sign * 2j * np.pi * np.outer(frequencies, samples) / length)
    if inverse:
        matrix /= length
    moved = np.moveaxis(array, axis, 0)
    transformed = np.tensordot(matrix, moved, axes=(1, 0))
    return np.moveaxis(transformed, 0, axis)


def direct_dft2(values, inverse=False):
    transformed = direct_dft(values, axis=1, inverse=inverse)
    return direct_dft(transformed, axis=0, inverse=inverse)


class CooleyTukeyTests(unittest.TestCase):
    def test_fft_matches_direct_dft_for_complex_and_real_inputs_without_mutating(self):
        rng = np.random.default_rng(42)
        for dtype in (np.float64, np.complex128):
            for length in (1, 2, 4, 8, 64):
                values = rng.normal(size=length).astype(dtype)
                if dtype is np.complex128:
                    values += 1j * rng.normal(size=length)
                original = values.copy()
                np.testing.assert_allclose(cooley_tukey_fft(values), direct_dft(values))
                np.testing.assert_array_equal(values, original)

    def test_ifft_matches_direct_dft_and_round_trips(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=32) + 1j * rng.normal(size=32)
        spectrum = direct_dft(values)
        np.testing.assert_allclose(cooley_tukey_ifft(spectrum), values)
        np.testing.assert_allclose(cooley_tukey_ifft(spectrum), direct_dft(spectrum, inverse=True))

    def test_invalid_lengths_and_dimensions_are_rejected(self):
        for values in ([], [1, 2, 3], [[1, 2], [3, 4]]):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    cooley_tukey_fft(values)

    def test_2d_transforms_match_numpy_for_power_of_two_shapes(self):
        rng = np.random.default_rng(99)
        for shape in ((1, 8), (4, 8), (16, 2)):
            values = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            transformed = fft2(values)
            np.testing.assert_allclose(transformed, direct_dft2(values))
            np.testing.assert_allclose(ifft2(transformed), values)

    def test_arbitrary_length_fft_and_frequency_bins(self):
        rng = np.random.default_rng(100)
        for length in (3, 5, 6, 17):
            values = rng.normal(size=length) + 1j * rng.normal(size=length)
            transformed = fft_any(values)
            np.testing.assert_allclose(transformed, direct_dft(values), atol=1e-12)
            np.testing.assert_allclose(ifft_any(transformed), values, atol=1e-12)
        np.testing.assert_allclose(fftfreq(6, d=1 / 6), [0, 1, 2, -3, -2, -1])

    def test_arbitrary_fft_handles_the_notebook_sample_count(self):
        length = 6000
        bin_index = 173
        values = np.exp(2j * np.pi * bin_index * np.arange(length) / length)
        transformed = fft_any(values)
        self.assertEqual(int(np.argmax(np.abs(transformed))), bin_index)
        self.assertAlmostEqual(float(np.max(np.abs(transformed))), length, places=8)
        np.testing.assert_allclose(ifft_any(transformed), values, atol=1e-10)

    def test_real_2d_transforms_match_direct_dft_with_zero_padding(self):
        rng = np.random.default_rng(101)
        values = rng.normal(size=(5, 7))
        shape = (8, 15)
        transformed = rfft2(values, s=shape)
        padded = np.zeros(shape)
        padded[:values.shape[0], :values.shape[1]] = values
        expected = direct_dft2(padded)[:, :shape[1] // 2 + 1]
        np.testing.assert_allclose(transformed, expected, atol=1e-12)
        np.testing.assert_allclose(irfft2(transformed, s=shape), padded, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
