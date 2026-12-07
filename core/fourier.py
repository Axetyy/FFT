import numpy as np

def fourier_vectors(z):
    """Frequencies and coefficients, ordered 0, 1, -1, 2, -2, ..."""
    n = len(z)
    c = np.fft.fft(z) / n
    f = np.rint(np.fft.fftfreq(n, 1 / n)).astype(int)
    order = np.lexsort((f < 0, np.abs(f)))
    return f[order], c[order]

def evaluate(freqs, coefs, t):
    """ Evaluate the Fourier series at times t, given frequencies and coefficients
    Calculates z(t) = sum(c_k* exp(2*pi*i*k*t)) for k in freqs and c_k in coefs)
    It's actually an integral, but we can use the average.
    """
    return np.exp(2j * np.pi * np.outer(t, freqs)) @ coefs

def relative_degrees(z):
    """
    Returns the relative angles (in degrees) between consecutive segments of a closed path z.
    """
    seg = np.roll(z, -1) - z
    return np.degrees(np.angle(seg * np.conj(np.roll(seg, 1))))


def from_relative_degrees(turns, steps, start=0j, heading=0.0):
    """
    Reconstruct a path from relative angles and step lengths.
    Args:
        turns (array): relative angles in degrees
        steps (array): step lengths
        start (complex): starting point
        heading (float): initial heading in degrees
    Returns:
        array: complex points of the reconstructed path
    """
    h = np.radians(heading + np.cumsum(turns))
    return start + np.r_[0, np.cumsum(steps * np.exp(1j * h))[:-1]]