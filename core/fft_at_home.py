from importlib import import_module

import numpy as np

_fft_module = import_module("core.fft-at-home.fft")
_ifft_module = import_module("core.fft-at-home.ifft")
cooley_tukey_fft = _fft_module.cooley_tukey_fft
cooley_tukey_fft_axis = _fft_module.cooley_tukey_fft_axis
cooley_tukey_ifft = _ifft_module.cooley_tukey_ifft
cooley_tukey_ifft_axis = _ifft_module.cooley_tukey_ifft_axis


def fft_any(values):
    """Return a forward FFT for any non-empty one-dimensional input."""
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("FFT input must be a non-empty one-dimensional array")
    if array.size & (array.size - 1) == 0:
        return cooley_tukey_fft(array)

    n = array.size
    convolution_size = 1 << (2 * n - 2).bit_length()
    indices = np.arange(n, dtype=np.float64)
    chirp = np.exp(-1j * np.pi * indices * indices / n)
    left = np.zeros(convolution_size, dtype=np.complex128)
    right = np.zeros(convolution_size, dtype=np.complex128)
    left[:n] = np.asarray(array, dtype=np.complex128) * chirp
    right[:n] = np.conjugate(chirp)
    if n > 1:
        right[convolution_size - n + 1:] = np.conjugate(chirp[1:][::-1])
    convolution = cooley_tukey_ifft(cooley_tukey_fft(left) * cooley_tukey_fft(right))
    return chirp * convolution[:n]


def ifft_any(values):
    """Return a normalized inverse FFT for any non-empty one-dimensional input."""
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("IFFT input must be a non-empty one-dimensional array")
    return np.conjugate(fft_any(np.conjugate(array))) / array.size


def fftfreq(length, d=1.0):
    """Return the DFT sample frequencies in standard FFT order."""
    if not isinstance(length, (int, np.integer)) or length <= 0:
        raise ValueError("FFT length must be a positive integer")
    if d == 0:
        raise ValueError("Sample spacing must be non-zero")
    indices = np.arange(length, dtype=np.float64)
    indices[indices >= (length + 1) // 2] -= length
    return indices / (length * d)


def _fft_any_axis(values, axis, inverse=False):
    array = np.asarray(values)
    if array.ndim == 0:
        raise ValueError("FFT input must have at least one dimension")
    if not isinstance(axis, (int, np.integer)):
        raise ValueError("FFT axis must be an integer")
    axis = int(axis)
    if axis < 0:
        axis += array.ndim
    if axis < 0 or axis >= array.ndim:
        raise ValueError("FFT axis is out of range")

    length = array.shape[axis]
    if length == 0:
        raise ValueError("FFT axis must not be empty")
    if length & (length - 1) == 0:
        transform = cooley_tukey_ifft_axis if inverse else cooley_tukey_fft_axis
        return transform(array, axis=axis)

    moved = np.moveaxis(np.array(array, dtype=np.complex128, copy=True), axis, -1)
    transformed = np.empty_like(moved)
    transform = ifft_any if inverse else fft_any
    for index in np.ndindex(moved.shape[:-1]):
        transformed[index] = transform(moved[index])
    return np.moveaxis(transformed, -1, axis)


def fft2(values):
    """Return a 2D forward FFT for any non-empty array dimensions."""
    array = np.asarray(values)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError("2D FFT input must be a non-empty 2D array")
    transformed = _fft_any_axis(array, axis=1)
    return _fft_any_axis(transformed, axis=0)


def ifft2(values):
    """Return a normalized 2D inverse FFT for any non-empty array dimensions."""
    array = np.asarray(values)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError("2D IFFT input must be a non-empty 2D array")
    transformed = _fft_any_axis(array, axis=1, inverse=True)
    return _fft_any_axis(transformed, axis=0, inverse=True)


def _transform_shape(shape):
    try:
        dimensions = tuple(shape)
    except TypeError as error:
        raise ValueError("2D FFT shape must contain two dimensions") from error
    if len(dimensions) != 2 or any(
        not isinstance(length, (int, np.integer))
        or length <= 0
        for length in dimensions
    ):
        raise ValueError("2D FFT dimensions must be positive integers")
    return tuple(int(length) for length in dimensions)


def rfft2(values, s=None):
    """Return the non-redundant 2D real FFT for any positive dimensions."""
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError("2D real FFT input must be two-dimensional")
    shape = _transform_shape(array.shape if s is None else s)
    padded = np.zeros(shape, dtype=np.complex128)
    height = min(array.shape[0], shape[0])
    width = min(array.shape[1], shape[1])
    padded[:height, :width] = array[:height, :width]
    return fft2(padded)[:, :shape[1] // 2 + 1]


def irfft2(values, s=None):
    """Return the real inverse 2D FFT from its non-redundant spectrum."""
    half_spectrum = np.asarray(values)
    if half_spectrum.ndim != 2:
        raise ValueError("2D real inverse FFT input must be two-dimensional")
    inferred_width = 2 * (half_spectrum.shape[1] - 1)
    shape = _transform_shape(
        (half_spectrum.shape[0], inferred_width) if s is None else s
    )
    height, width = shape
    half_width = width // 2 + 1
    half = np.zeros((height, half_width), dtype=np.complex128)
    copy_height = min(height, half_spectrum.shape[0])
    copy_width = min(half_width, half_spectrum.shape[1])
    half[:copy_height, :copy_width] = half_spectrum[:copy_height, :copy_width]

    full = np.empty((height, width), dtype=np.complex128)
    full[:, :half_width] = half
    mirrored_rows = (-np.arange(height)) % height
    for column in range(half_width, width):
        full[:, column] = np.conjugate(half[mirrored_rows, width - column])
    return ifft2(full).real


def _real_matrix(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def fft_convolve2d(signal, kernel):
    """Return the full linear 2D convolution using zero-padded custom FFTs."""
    image = _real_matrix(signal, "Signal")
    filt = _real_matrix(kernel, "Kernel")
    output_shape = (
        image.shape[0] + filt.shape[0] - 1,
        image.shape[1] + filt.shape[1] - 1,
    )
    fft_shape = tuple(1 << (length - 1).bit_length() for length in output_shape)
    padded_image = np.zeros(fft_shape, dtype=np.float64)
    padded_kernel = np.zeros(fft_shape, dtype=np.float64)
    padded_image[:image.shape[0], :image.shape[1]] = image
    padded_kernel[:filt.shape[0], :filt.shape[1]] = filt
    transformed = rfft2(padded_image, s=fft_shape) * rfft2(padded_kernel, s=fft_shape)
    return irfft2(transformed, s=fft_shape)[:output_shape[0], :output_shape[1]]

__all__ = [
    "cooley_tukey_fft",
    "cooley_tukey_ifft",
    "cooley_tukey_fft_axis",
    "cooley_tukey_ifft_axis",
    "fft_any",
    "ifft_any",
    "fftfreq",
    "fft2",
    "ifft2",
    "rfft2",
    "irfft2",
    "fft_convolve2d",
]
