from importlib import import_module

import numpy as np

fft_module = import_module("core.fft-at-home.fft")
cooley_tukey_fft_axis = fft_module.cooley_tukey_fft_axis


def cooley_tukey_ifft_axis(z, axis=-1):
    """Apply the inverse radix-2 FFT along one axis of an array."""
    values = np.asarray(z)
    transformed = cooley_tukey_fft_axis(np.conjugate(values), axis=axis)
    normalized_axis = axis if axis >= 0 else values.ndim + axis
    return np.conjugate(transformed) / values.shape[normalized_axis]


def cooley_tukey_ifft(z):
    """Return the inverse DFT using the radix-2 Cooley-Tukey FFT."""
    values = np.asarray(z)
    if values.ndim != 1:
        raise ValueError("IFFT input must be one-dimensional")
    return cooley_tukey_ifft_axis(values, axis=0)
