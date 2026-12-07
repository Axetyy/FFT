import numpy as np


def _complex_vector(z):
    values = np.asarray(z)
    if values.ndim != 1:
        raise ValueError("FFT input must be one-dimensional")
    n = values.size
    if n == 0 or n & (n - 1):
        raise ValueError("FFT input length must be a non-zero power of two")
    return np.array(values, dtype=np.complex128, copy=True)


def cooley_tukey_fft_axis(z, axis=-1):
    """Apply the forward radix-2 FFT along one axis of an array."""
    values = np.asarray(z)
    
    if values.ndim == 0:
        raise ValueError("FFT input must have at least one dimension")
    if not isinstance(axis, (int, np.integer)):
        raise ValueError("FFT axis must be an integer")
    axis = int(axis)
    if axis < 0:
        axis += values.ndim
    if axis < 0 or axis >= values.ndim:
        raise ValueError("FFT axis is out of range")

    n = values.shape[axis]
    if n == 0 or n & (n - 1):
        raise ValueError("FFT axis length must be a non-zero power of two")
    
    values = np.moveaxis(np.array(values, dtype=np.complex128, copy=True), axis, -1)
    original_shape = values.shape
    values = values.reshape(-1, n)

    indices = np.arange(n, dtype=np.intp)
    reversed_indices = np.zeros(n, dtype=np.intp)
    for _ in range(n.bit_length() - 1):
        reversed_indices = (reversed_indices << 1) | (indices & 1)
        indices >>= 1
    values = values[:, reversed_indices]

    size = 2
    while size <= n:
        half = size // 2
        blocks = values.reshape(values.shape[0], -1, size)
        even = blocks[:, :, :half].copy()
        odd = blocks[:, :, half:].copy()
        twiddles = np.exp(-2j * np.pi * np.arange(half) / size)
        odd *= twiddles
        blocks[:, :, :half] = even + odd
        blocks[:, :, half:] = even - odd
        size *= 2

    return np.moveaxis(values.reshape(original_shape), -1, axis)


def cooley_tukey_fft(z):
    """Return the one-dimensional forward radix-2 Cooley-Tukey FFT."""
    values = _complex_vector(z)
    return cooley_tukey_fft_axis(values, axis=0)
