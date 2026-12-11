import math

import numpy as np

from core.fft_at_home import irfft2, rfft2


def fft_shape(shape):
    """Smallest power-of-two 2D FFT grid containing ``shape`` (radix-2 FFTs)."""
    return tuple(1 << (length - 1).bit_length() for length in shape)


def compress_image_fft(image, keep_percent):
    """Reconstruct a grayscale image after retaining its largest FFT coefficients."""
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) == 0:
        raise ValueError("Image must be a non-empty grayscale 2D array")
    if not np.isfinite(values).all():
        raise ValueError("Image contains non-finite values")
    if not 0 < keep_percent <= 100:
        raise ValueError("Coefficient percentage must be greater than zero and at most 100")

    padded = np.zeros(fft_shape(values.shape))
    padded[:values.shape[0], :values.shape[1]] = values
    coefficients = rfft2(padded)
    keep_count = max(1, math.ceil(coefficients.size * keep_percent / 100))
    flat = coefficients.ravel()
    if keep_count < flat.size:
        retained = np.argpartition(np.abs(flat), -keep_count)[-keep_count:]
        compressed = np.zeros_like(flat)
        compressed[retained] = flat[retained]
        coefficients = compressed.reshape(coefficients.shape)
    reconstructed = irfft2(coefficients, s=padded.shape)[
        :values.shape[0], :values.shape[1]
    ]
    return np.rint(np.clip(reconstructed, 0, 255)).astype(np.uint8), keep_count
