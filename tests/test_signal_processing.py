import unittest

import numpy as np

from core.audio import denoise_audio, separate_stereo_ica
from core.convolution import direct_convolve2d, fft_convolve2d
from core.image_compression import compress_image_fft, fft_shape


class AudioProcessingTests(unittest.TestCase):
    def test_zero_strength_denoising_preserves_signal_and_shape(self):
        rng = np.random.default_rng(11)
        samples = rng.normal(size=(5000, 2))
        cleaned = denoise_audio(samples, 44100, strength=0)
        self.assertEqual(cleaned.shape, samples.shape)
        np.testing.assert_allclose(cleaned, samples, atol=1e-10)

    def test_spectral_gate_improves_snr_with_a_noise_only_lead_in(self):
        rng = np.random.default_rng(21)
        sample_rate = 8192
        time = np.arange(sample_rate * 2) / sample_rate
        clean = np.zeros_like(time)
        active = int(0.3 * sample_rate)
        clean[active:] = 0.25 * np.sin(2 * np.pi * 440 * time[active:])
        noisy = clean + rng.normal(0, 0.15, time.size)
        cleaned = denoise_audio(
            noisy, sample_rate, noise_seconds=0.25, strength=1.5,
            frame_size=512, hop_size=128,
        )
        self.assertEqual(cleaned.shape, noisy.shape)
        region = slice(int(0.5 * sample_rate), None)
        reference_power = np.mean(clean[region] ** 2)
        input_snr = 10 * np.log10(reference_power / np.mean((noisy[region] - clean[region]) ** 2))
        output_snr = 10 * np.log10(reference_power / np.mean((cleaned[region] - clean[region]) ** 2))
        self.assertGreater(output_snr, input_snr + 5)

    def test_stft_fastica_recovers_two_mixed_sources(self):
        sample_count = 16384
        time = np.arange(sample_count) / 44100
        first = np.sin(2 * np.pi * 440 * time) + 0.25 * np.sin(2 * np.pi * 880 * time)
        second = np.sign(np.sin(2 * np.pi * 170 * time)) + 0.2 * np.sin(2 * np.pi * 340 * time)
        mixed = np.column_stack((first + 0.65 * second, 0.45 * first + second))
        separated, iterations, converged = separate_stereo_ica(mixed, frame_size=512, hop_size=128)
        correlations = np.abs(np.corrcoef(np.column_stack((first, second, separated)), rowvar=False)[:2, 2:])
        self.assertEqual(separated.shape, mixed.shape)
        self.assertGreater(iterations, 0)
        self.assertTrue(converged)
        self.assertGreater(max(correlations[0, 0] + correlations[1, 1],
                               correlations[0, 1] + correlations[1, 0]), 1.8)

    def test_ica_rejects_duplicate_channels(self):
        mono = np.linspace(-1, 1, 2048)
        with self.assertRaisesRegex(ValueError, "independent mixtures"):
            separate_stereo_ica(np.column_stack((mono, mono)), frame_size=256, hop_size=64)

    def test_ica_rejects_nearly_identical_channels(self):
        mono = np.sin(np.arange(4096) * 0.07)
        second = mono + 1e-3 * np.cos(np.arange(4096) * 0.11)
        with self.assertRaisesRegex(ValueError, "independent mixtures"):
            separate_stereo_ica(np.column_stack((mono, second)), frame_size=256, hop_size=64)


class ImageProcessingTests(unittest.TestCase):
    def test_fft_convolution_matches_direct_full_convolution(self):
        rng = np.random.default_rng(12)
        image = rng.normal(size=(13, 17))
        kernel = rng.normal(size=(4, 3))
        np.testing.assert_allclose(
            fft_convolve2d(image, kernel),
            direct_convolve2d(image, kernel),
            atol=1e-10,
        )

    def test_full_coefficient_image_reconstruction_is_exact(self):
        rng = np.random.default_rng(13)
        image = rng.integers(0, 256, size=(31, 24), dtype=np.uint8)
        reconstructed, kept = compress_image_fft(image, 100)
        padded_shape = fft_shape(image.shape)
        self.assertEqual(kept, padded_shape[0] * (padded_shape[1] // 2 + 1))
        np.testing.assert_array_equal(reconstructed, image)

    def test_compression_reduces_the_retained_bin_count(self):
        image = np.zeros((32, 32), dtype=np.uint8)
        image[8:24, 8:24] = 255
        _, kept = compress_image_fft(image, 10)
        self.assertEqual(kept, int(np.ceil((32 * 17) * 0.1)))


if __name__ == "__main__":
    unittest.main()
