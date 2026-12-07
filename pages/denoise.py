from pathlib import Path

import pygame

from core.audio import denoise_audio
from ui.audio import load_audio, make_sound, stop_audio
from ui.file_dialog import FileDialog
from ui.pygame_utils import ACCENT, MUTED, Page, Button, Slider, draw_waveform, text


class DenoisePage(Page):
    title = "Audio noise removal"

    def __init__(self, app):
        super().__init__(app)
        self.samples = None
        self.cleaned = None
        self.sample_rate = 0
        self.filename = ""
        self.message = "Load an audio file or use the supplied test_sound.mp3."
        self.file_dialog = FileDialog()
        self.noise_duration = Slider(
            (60, 220, 520, 12), "Noise reference (first seconds)", 0.1, 2.0, 0.5,
            "{:.1f}", self.process,
        )
        self.strength = Slider(
            (60, 290, 520, 12), "Suppression strength", 0.0, 3.0, 1.5,
            "{:.1f}", self.process,
        )
        self.widgets = [
            self.noise_duration,
            self.strength,
        ]
        self.widgets[:0] = [
            Button((40, 120, 180, 42), "Load audio...", self.choose_file),
            Button((230, 120, 180, 42), "Play original", self.play_original),
            Button((420, 120, 180, 42), "Play denoised", self.play_cleaned),
            Button((610, 120, 150, 42), "Stop", stop_audio),
        ]

        sample_path = Path(__file__).resolve().parents[1] / "test_sound.mp3"
        if sample_path.is_file():
            self.load(str(sample_path))

    def choose_file(self):
        self.file_dialog.open("audio")

    def load(self, path):
        try:
            samples, sample_rate = load_audio(path)
        except (OSError, pygame.error, RuntimeError, ValueError) as error:
            self.message = f"Could not load audio: {error}"
            return
        self.samples = samples
        self.sample_rate = sample_rate
        self.filename = Path(path).name
        self.process()

    def process(self):
        if self.samples is None:
            return
        try:
            self.cleaned = denoise_audio(
                self.samples,
                self.sample_rate,
                noise_seconds=self.noise_duration.value,
                strength=self.strength.value,
            )
        except ValueError as error:
            self.cleaned = None
            self.message = f"Could not denoise audio: {error}"
            return
        duration = self.samples.shape[0] / self.sample_rate
        self.message = (
            f"{self.filename} | {self.sample_rate} Hz | {duration:.1f} s | "
            f"profile assumes the first {self.noise_duration.value:.1f} s is noise-only"
        )

    def play_original(self):
        self._play(self.samples)

    def play_cleaned(self):
        self._play(self.cleaned)

    def _play(self, samples):
        if samples is None:
            self.message = "Load audio before playback."
            return
        try:
            stop_audio()
            make_sound(samples).play()
        except (pygame.error, RuntimeError, ValueError) as error:
            self.message = f"Could not play audio: {error}"

    def update(self, dt):
        try:
            path = self.file_dialog.poll()
        except RuntimeError as error:
            self.message = f"File dialog failed: {error}"
            return
        if path:
            self.load(path)

    def handle(self, event):
        super().handle(event)
        if event.type == pygame.DROPFILE:
            self.load(event.file)

    def draw(self, surface):
        text(surface, self.title, (40, 66), 40)
        text(surface, "STFT spectral subtraction using the custom Cooley-Tukey FFT", (40, 91), 21, MUTED)
        super().draw(surface)
        text(surface, self.message[:115], (40, 345), 18, MUTED)
        if self.samples is None:
            text(surface, "Drop an MP3/WAV here, or choose Load audio.", (40, 430), 24, MUTED)
            return
        duration = self.samples.shape[0] / self.sample_rate
        text(surface, f"Original - {duration:.1f} seconds", (40, 390), 22)
        draw_waveform(surface, self.samples, pygame.Rect(40, 420, 1015, 95), ACCENT)
        text(surface, "Denoised", (40, 535), 22)
        if self.cleaned is not None:
            draw_waveform(surface, self.cleaned, pygame.Rect(40, 565, 1015, 95), (100, 210, 170))
