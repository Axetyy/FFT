from pathlib import Path
import time

import cv2
import numpy as np
import pygame

from core.contours import demo_image, load_image
from core.convolution import direct_convolve2d, fft_convolve2d
from ui.file_dialog import FileDialog
from ui.pygame_utils import MUTED, Page, Button, draw_image, text


class ConvolutionPage(Page):
    title = "2D convolution"

    def __init__(self, app):
        super().__init__(app)
        self.image = None
        self.filtered = None
        self.filename = ""
        self.resize_note = ""
        self.kernel_index = 0
        self.message = ""
        self.file_dialog = FileDialog()
        self.widgets = [
            Button((40, 120, 180, 42), "Load image...", self.choose_file),
            Button((230, 120, 180, 42), "Demo image", self.use_demo),
            Button((420, 120, 190, 42), "Change kernel", self.next_kernel),
        ]
        self.use_demo()

    @property
    def kernel_name(self):
        return ("Gaussian 51x51", "Edge 3x3", "Sharpen 3x3")[self.kernel_index]

    def _kernel(self):
        if self.kernel_index == 0:
            axis = np.arange(-25, 26, dtype=np.float64)
            one_dimensional = np.exp(-(axis * axis) / (2 * 7.0 * 7.0))
            kernel = np.outer(one_dimensional, one_dimensional)
            return kernel / kernel.sum()
        if self.kernel_index == 1:
            return np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float64)
        return np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float64)

    def choose_file(self):
        self.file_dialog.open("image")

    def _set_image(self, image, name):
        height, width = image.shape
        original_size = (width, height)
        scale = min(1.0, 192 / max(height, width))
        if scale < 1:
            image = cv2.resize(
                image, (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        self.image = image.astype(np.float64)
        self.filename = name
        self.resize_note = (
            f" resized from {original_size[0]}x{original_size[1]}"
            if image.shape != (height, width) else ""
        )
        self.recompute()

    def load(self, path):
        try:
            image = load_image(path)
        except (OSError, ValueError, cv2.error) as error:
            self.message = f"Could not load image: {error}"
            return
        self._set_image(image, Path(path).name)

    def use_demo(self):
        self._set_image(demo_image(), "demo image")

    def next_kernel(self):
        self.kernel_index = (self.kernel_index + 1) % 3
        self.recompute()

    def recompute(self):
        if self.image is None:
            return
        kernel = self._kernel()
        start = time.perf_counter()
        direct = direct_convolve2d(self.image, kernel)
        direct_seconds = time.perf_counter() - start
        start = time.perf_counter()
        transformed = fft_convolve2d(self.image, kernel)
        fft_seconds = time.perf_counter() - start

        top = (kernel.shape[0] - 1) // 2
        left = (kernel.shape[1] - 1) // 2
        same = transformed[top:top + self.image.shape[0], left:left + self.image.shape[1]]
        if self.kernel_index == 0:
            display = np.clip(same, 0, 255)
        else:
            magnitude = np.abs(same)
            upper = max(float(np.percentile(magnitude, 99)), 1e-12)
            display = np.clip(magnitude / upper * 255, 0, 255)
        self.filtered = display.astype(np.uint8)
        error = float(np.max(np.abs(direct - transformed)))
        speedup = direct_seconds / max(fft_seconds, 1e-12)
        self.message = (
            f"{self.filename}{self.resize_note} {self.image.shape[1]}x{self.image.shape[0]} | "
            f"{self.kernel_name} | direct {direct_seconds * 1000:.1f} ms, "
            f"FFT {fft_seconds * 1000:.1f} ms ({speedup:.2f}x here) | "
            f"max result difference {error:.2e}"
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
        text(surface, "FFT convolution multiplies zero-padded spectra, then inverse-transforms.", (40, 91), 21, MUTED)
        super().draw(surface)
        text(surface, self.message[:115], (40, 190), 18, MUTED)
        if self.image is None:
            return
        text(surface, "Input signal", (280, 245), 24, center=True)
        text(surface, f"Convolution · {self.kernel_name}", (820, 245), 24, center=True)
        draw_image(surface, self.image.astype(np.uint8), pygame.Rect(30, 275, 500, 360))
        if self.filtered is not None:
            draw_image(surface, self.filtered, pygame.Rect(570, 275, 500, 360))
        text(surface, "Direct: O(HW*kh*kw) | FFT: O(PQ log(PQ)), P>=H+kh-1, Q>=W+kw-1.", (40, 650), 20)
        text(surface, "Padding prevents circular wraparound. FFT overhead means small kernels may be faster directly.", (40, 680), 18, MUTED)
