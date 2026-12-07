import numpy as np

from core.fft_at_home import fft_convolve2d


def _image_array(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def direct_convolve2d(signal, kernel):
    """Return the full linear 2D convolution using direct spatial summation."""
    image = _image_array(signal, "Signal")
    filt = _image_array(kernel, "Kernel")
    output = np.zeros(
        (image.shape[0] + filt.shape[0] - 1, image.shape[1] + filt.shape[1] - 1),
        dtype=np.float64,
    )
    for row in range(filt.shape[0]):
        for column in range(filt.shape[1]):
            output[
                row:row + image.shape[0],
                column:column + image.shape[1],
            ] += image * filt[row, column]
    return output
