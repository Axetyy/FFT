import unittest

import numpy as np

from core.fft_at_home import (
    cooley_tukey_fft,
    cooley_tukey_ifft,
    fft2,
    ifft2,
    irfft2,
    rfft2,
)


class CooleyTukeyTests(unittest.TestCase):
    def test_fft_matches_numpy_for_complex_and_real_inputs_without_mutating(self):
        rng = np.random.default_rng(42)
        for dtype in (np.float64, np.complex128):
            for length in (1, 2, 4, 8, 64):
                values = rng.normal(size=length).astype(dtype)
                if dtype is np.complex128:
                    values += 1j * rng.normal(size=length)
                original = values.copy()
                np.testing.assert_allclose(cooley_tukey_fft(values), np.fft.fft(values))
                np.testing.assert_array_equal(values, original)

    def test_ifft_matches_numpy_and_round_trips(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=32) + 1j * rng.normal(size=32)
        np.testing.assert_allclose(cooley_tukey_ifft(np.fft.fft(values)), values)
        np.testing.assert_allclose(cooley_tukey_ifft(np.fft.fft(values)), np.fft.ifft(np.fft.fft(values)))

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
            np.testing.assert_allclose(transformed, np.fft.fft2(values))
            np.testing.assert_allclose(ifft2(transformed), values)

    def test_real_2d_transforms_match_numpy_with_zero_padding(self):
        rng = np.random.default_rng(101)
        values = rng.normal(size=(5, 7))
        shape = (8, 16)
        transformed = rfft2(values, s=shape)
        np.testing.assert_allclose(transformed, np.fft.rfft2(values, s=shape))
        np.testing.assert_allclose(
            irfft2(transformed, s=shape),
            np.fft.irfft2(transformed, s=shape),
            atol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
