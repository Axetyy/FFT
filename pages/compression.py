from pathlib import Path

import cv2
import numpy as np
import pygame

from core.contours import demo_image, load_image
from core.image_compression import compress_image_fft, fft_shape
from ui.file_dialog import FileDialog
from ui.pygame_utils import MUTED, Page, Button, Slider, draw_image, text


class CompressionPage(Page):
    title = "Image compression"

    def __init__(self, app):
        super().__init__(app)
        self.original = None
        self.reconstruction = None
        self.filename = ""
        self.resize_note = ""
        self.message = ""
        self.file_dialog = FileDialog()
        self.keep = Slider(
            (60, 220, 520, 12), "FFT coefficients kept", 1, 100, 25,
            "{:.0f}%", self.reconstruct,
        )
        self.widgets = [
            Button((40, 120, 180, 42), "Load image...", self.choose_file),
            Button((230, 120, 180, 42), "Demo image", self.use_demo),
            self.keep,
        ]
        self.use_demo()

    def choose_file(self):
        self.file_dialog.open("image")

    def _set_image(self, image, name):
        height, width = image.shape
        original_size = (width, height)
        scale = min(1.0, 512 / max(height, width))
        if scale < 1:
            image = cv2.resize(
                image, (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        self.original = image
        self.filename = name
        self.resize_note = (
            f" | resized from {original_size[0]}x{original_size[1]}"
            if image.shape != (height, width) else ""
        )
        self.reconstruct()

    def load(self, path):
        try:
            image = load_image(path)
        except (OSError, ValueError, cv2.error) as error:
            self.message = f"Could not load image: {error}"
            return
        self._set_image(image, Path(path).name)

    def use_demo(self):
        self._set_image(demo_image(), "demo image")

    def reconstruct(self):
        if self.original is None:
            return
        try:
            self.reconstruction, kept = compress_image_fft(self.original, self.keep.value)
        except ValueError as error:
            self.message = f"Could not compress image: {error}"
            return
        shape = fft_shape(self.original.shape)
        total = shape[0] * (shape[1] // 2 + 1)
        error = float(np.sqrt(np.mean(
            (self.original.astype(np.float64) - self.reconstruction.astype(np.float64)) ** 2
        )))
        self.message = (
            f"{self.filename}{self.resize_note} | {kept:,} of {total:,} real-signal FFT bins kept | "
            f"reconstruction RMSE {error:.1f}"
        )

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
        text(surface, "Keep the largest-magnitude 2D FFT coefficients, then inverse-transform.", (40, 91), 21, MUTED)
        super().draw(surface)
        text(surface, self.message[:115], (40, 270), 19, MUTED)
        if self.original is None:
            return
        text(surface, "Original", (270, 315), 24, center=True)
        text(surface, "FFT reconstruction", (820, 315), 24, center=True)
        draw_image(surface, self.original, pygame.Rect(30, 345, 500, 330))
        if self.reconstruction is not None:
            draw_image(surface, self.reconstruction, pygame.Rect(570, 345, 500, 330))
        text(surface, "This demonstrates coefficient sparsity; it does not include file-format encoding overhead.", (40, 690), 18, MUTED)
