import numpy as np
import pygame


def _ensure_mixer():
    """
    Ensure the audio mixer is initialized.
    """
    if pygame.mixer.get_init() is None:
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=2)
        except pygame.error as error:
            raise RuntimeError(f"Audio output is unavailable: {error}") from error


def load_audio(path):
    """
    Load audio from a file and return the samples and sample rate.
    """
    _ensure_mixer()
    sound = pygame.mixer.Sound(path)
    samples = pygame.sndarray.array(sound)
    if samples.ndim == 1:
        samples = samples[:, None]
    denominator = float(1 << (samples.dtype.itemsize * 8 - 1))
    frequency = pygame.mixer.get_init()[0]
    return samples.astype(np.float64) / denominator, frequency


def make_sound(samples):
    """
    Create a pygame Sound object from audio samples.
    """
    _ensure_mixer()
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    mixer_channels = pygame.mixer.get_init()[2]
    if values.shape[1] == 1 and mixer_channels > 1:
        values = np.repeat(values, mixer_channels, axis=1)
    elif values.shape[1] != mixer_channels:
        adjusted = np.zeros((values.shape[0], mixer_channels), dtype=np.float64)
        channel_count = min(values.shape[1], mixer_channels)
        adjusted[:, :channel_count] = values[:, :channel_count]
        values = adjusted
    pcm = np.rint(np.clip(values, -1.0, 1.0 - 1.0 / 32768.0) * 32768.0).astype(np.int16)
    return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))


def stop_audio():
    if pygame.mixer.get_init() is not None:
        pygame.mixer.stop()
