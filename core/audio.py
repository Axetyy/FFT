from importlib import import_module

import numpy as np

cooley_tukey_fft = import_module("core.fft-at-home.fft").cooley_tukey_fft
cooley_tukey_ifft = import_module("core.fft-at-home.ifft").cooley_tukey_ifft


def _audio_array(samples):
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("Audio must be a non-empty mono or multi-channel array")
    if not np.isfinite(values).all():
        raise ValueError("Audio contains non-finite samples")
    return values


def _stft(samples, frame_size, hop_size):
    values = _audio_array(samples)
    if frame_size < 2 or frame_size & (frame_size - 1):
        raise ValueError("Frame size must be a power of two greater than one")
    if hop_size < 1 or hop_size > frame_size // 2:
        raise ValueError("Hop size must be between one and half the frame size")

    padding = frame_size // 2
    pad_mode = "reflect" if values.shape[0] > 1 else "constant"
    padded = np.pad(values, ((padding, padding), (0, 0)), mode=pad_mode)
    frame_count = max(1, int(np.ceil((padded.shape[0] - frame_size) / hop_size)) + 1)
    padded_length = (frame_count - 1) * hop_size + frame_size
    if padded_length > padded.shape[0]:
        padded = np.pad(padded, ((0, padded_length - padded.shape[0]), (0, 0)))

    window = np.hanning(frame_size)
    spectra = np.empty((frame_count, frame_size, values.shape[1]), dtype=np.complex128)
    for frame_index in range(frame_count):
        start = frame_index * hop_size
        frame = padded[start:start + frame_size] * window[:, None]
        for channel in range(values.shape[1]):
            spectra[frame_index, :, channel] = cooley_tukey_fft(frame[:, channel])
    return spectra, window, values.shape[0], padding, hop_size


def _istft(spectra, window, length, padding, hop_size):
    frame_size = window.size
    output_length = (spectra.shape[0] - 1) * hop_size + frame_size
    output = np.zeros((output_length, spectra.shape[2]), dtype=np.float64)
    weights = np.zeros(output_length, dtype=np.float64)
    for frame_index, spectrum in enumerate(spectra):
        start = frame_index * hop_size
        frame = np.empty((frame_size, spectra.shape[2]), dtype=np.float64)
        for channel in range(spectra.shape[2]):
            frame[:, channel] = cooley_tukey_ifft(spectrum[:, channel]).real
        output[start:start + frame_size] += frame * window[:, None]
        weights[start:start + frame_size] += window * window

    valid = weights > np.finfo(np.float64).eps
    output[valid] /= weights[valid, None]
    return output[padding:padding + length]


def denoise_audio(samples, sample_rate, noise_seconds=0.5, strength=1.5,
                  frame_size=1024, hop_size=256):
    """Reduce stationary background noise using an STFT spectral gate.

    The first ``noise_seconds`` are treated as a noise-only reference segment.
    """
    original = np.asarray(samples)
    values = _audio_array(original)
    if sample_rate <= 0 or noise_seconds <= 0:
        raise ValueError("Sample rate and noise reference duration must be positive")
    if strength < 0:
        raise ValueError("Denoising strength cannot be negative")

    spectra, window, length, padding, hop_size = _stft(values, frame_size, hop_size)
    profile_frames = max(1, int(np.ceil(noise_seconds * sample_rate / hop_size)))
    profile_frames = min(profile_frames, spectra.shape[0])
    noise_magnitude = np.median(np.abs(spectra[:profile_frames]), axis=0, keepdims=True)
    magnitude = np.abs(spectra)
    gain = np.maximum(0.08, 1.0 - strength * noise_magnitude / np.maximum(magnitude, 1e-12))
    cleaned = spectra * gain
    result = _istft(cleaned, window, length, padding, hop_size)
    return result[:, 0] if original.ndim == 1 else result


def _symmetric_decorrelation(matrix):
    eigenvalues, eigenvectors = np.linalg.eigh(matrix @ matrix.T)
    if eigenvalues[0] <= np.finfo(np.float64).eps:
        raise ValueError("ICA whitening became singular; use two distinct input channels")
    inverse_root = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    return inverse_root @ matrix


def separate_stereo_ica(samples, frame_size=1024, hop_size=256,
                        max_iterations=500, tolerance=1e-5):
    """Separate two stereo mixtures with STFT-domain, shared-mixing FastICA."""
    values = _audio_array(samples)
    if values.shape[1] != 2:
        raise ValueError("ICA separation requires exactly two audio channels")
    if max_iterations < 1 or tolerance <= 0:
        raise ValueError("ICA iteration count and tolerance must be positive")

    spectra, window, length, padding, hop_size = _stft(values, frame_size, hop_size)
    positive = spectra[:, 1:frame_size // 2:4, :]
    if positive.size == 0:
        raise ValueError("Frame size is too small for frequency-domain ICA")
    observations = np.concatenate((
        positive.real.reshape(-1, 2),
        positive.imag.reshape(-1, 2),
    ))
    observations -= observations.mean(axis=0, keepdims=True)

    covariance = observations.T @ observations / observations.shape[0]
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[0] <= eigenvalues[-1] * 1e-4:
        raise ValueError("The stereo channels are not independent mixtures; use distinct microphone channels")
    whitening = eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues))
    whitened = observations @ whitening

    rng = np.random.default_rng(0)
    unmixing = _symmetric_decorrelation(rng.normal(size=(2, 2)))
    iterations = 0
    converged = False
    for iterations in range(1, max_iterations + 1):
        projected = whitened @ unmixing.T
        activated = np.tanh(projected)
        derivative_mean = np.mean(1.0 - activated * activated, axis=0)
        updated = activated.T @ whitened / whitened.shape[0]
        updated -= derivative_mean[:, None] * unmixing
        updated = _symmetric_decorrelation(updated)
        convergence = np.max(np.abs(np.abs(np.diag(updated @ unmixing.T)) - 1.0))
        unmixing = updated
        if convergence < tolerance:
            converged = True
            break

    transform = whitening @ unmixing.T
    separated_spectra = np.einsum("fkc,cs->fks", spectra, transform, optimize=True)
    separated = _istft(separated_spectra, window, length, padding, hop_size)
    return separated, iterations, converged
