from pathlib import Path

import numpy as np
import pygame

from core.audio import separate_stereo_ica
from ui.audio import load_audio, make_sound, stop_audio
from ui.file_dialog import FileDialog
from ui.pygame_utils import ACCENT, MUTED, Page, Button, draw_waveform, text


class CocktailPage(Page):
    title = "Cocktail party problem"

    def __init__(self, app):
        super().__init__(app)
        self.samples = None
        self.separated = None
        self.sample_rate = 44100
        self.filename = ""
        self.message = "Use the demo mix or load a stereo recording with two distinct mixtures."
        self.file_dialog = FileDialog()
        self.widgets = [
            Button((40, 120, 180, 42), "Load stereo audio...", self.choose_file),
            Button((230, 120, 160, 42), "Demo mixture", self.use_demo),
            Button((400, 120, 190, 42), "Run frequency ICA", self.separate),
            Button((40, 180, 165, 42), "Play mixture", self.play_mixture),
            Button((215, 180, 165, 42), "Play source 1", lambda: self.play_source(0)),
            Button((390, 180, 165, 42), "Play source 2", lambda: self.play_source(1)),
            Button((565, 180, 100, 42), "Stop", stop_audio),
        ]
        self.use_demo()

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
        self.separated = None
        self.message = (
            f"{self.filename} loaded. ICA requires two independent microphone mixtures; "
            "press Run frequency ICA."
        )

    def use_demo(self):
        self.sample_rate = 44100
        duration = 4.0
        time = np.arange(int(self.sample_rate * duration)) / self.sample_rate
        source_one = (
            np.sin(2 * np.pi * (180 * time + 9 * np.sin(2 * np.pi * 0.7 * time)))
            + 0.25 * np.sin(2 * np.pi * 360 * time)
        )
        source_two = (
            np.sign(np.sin(2 * np.pi * (125 * time + 6 * np.sin(2 * np.pi * 0.43 * time))))
            + 0.2 * np.sin(2 * np.pi * 250 * time)
        )
        source_one *= 0.6 + 0.4 * np.sin(2 * np.pi * 1.1 * time) ** 2
        source_two *= 0.55 + 0.45 * np.sin(2 * np.pi * 0.8 * time + 1.0) ** 2
        self.samples = np.column_stack((
            source_one + 0.65 * source_two,
            0.45 * source_one + source_two,
        ))
        peak = np.max(np.abs(self.samples))
        self.samples *= 0.8 / peak
        self.filename = "synthetic stereo mixture"
        self.separated = None
        self.message = "Synthetic two-source mixture ready. Run frequency ICA to separate it."
        self.separate()

    def separate(self):
        if self.samples is None:
            self.message = "Load or create a stereo mixture first."
            return
        try:
            self.separated, iterations, converged = separate_stereo_ica(self.samples)
        except ValueError as error:
            self.separated = None
            self.message = f"Could not separate sources: {error}"
            return
        status = "converged" if converged else "reached the iteration limit"
        self.message = (
            f"{self.filename} | STFT-domain FastICA {status} after {iterations} iterations. "
            "Source order and polarity are arbitrary."
        )

    def play_mixture(self):
        self._play(self.samples)

    def play_source(self, index):
        if self.separated is None:
            self.message = "Run frequency ICA before playing separated sources."
            return
        self._play(self.separated[:, index])

    def _play(self, samples):
        if samples is None:
            self.message = "Load or create audio before playback."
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
        text(surface, "STFT FastICA assumes two independent sources and a shared 2x2 microphone mixing model.", (40, 91), 20, MUTED)
        super().draw(surface)
        text(surface, self.message[:118], (40, 255), 18, MUTED)
        if self.samples is None:
            return
        text(surface, "Stereo mixture", (40, 300), 22)
        draw_waveform(surface, self.samples, pygame.Rect(40, 330, 1015, 85), ACCENT)
        text(surface, "Estimated source 1", (40, 435), 22)
        if self.separated is None:
            text(surface, "Run ICA to estimate the independent sources.", (40, 465), 20, MUTED)
            return
        draw_waveform(surface, self.separated[:, 0], pygame.Rect(40, 465, 1015, 75), (100, 210, 170))
        text(surface, "Estimated source 2", (40, 555), 22)
        draw_waveform(surface, self.separated[:, 1], pygame.Rect(40, 585, 1015, 75), (100, 170, 235))
