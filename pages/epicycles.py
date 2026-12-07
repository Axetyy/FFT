"""Fourier epicycles page: sliders, photo loading and the animation."""
import os
import subprocess
import sys

import numpy as np
import pygame

from core.contours import demo_image, canny_lines, join_lines, load_image
from core.fourier import evaluate, fourier_vectors
from ui.pygame_utils import ACCENT, BG, Button, MUTED, PANEL, Page, Slider, text

N_POINTS = 6000
SIDEBAR = 280

DIALOG = """
import sys, tkinter, tkinter.filedialog as fd
root = tkinter.Tk(); root.withdraw(); root.attributes('-topmost', True)
path = fd.askopenfilename(filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.webp'), ('All files', '*')])
sys.stdout.buffer.write(path.encode('utf-8'))
"""


class EpicyclesPage(Page):
    title = "Fourier epicycles"

    def __init__(self, app):
        super().__init__(app)
        w, h = app.size
        self.view = pygame.Rect(0, 0, w - SIDEBAR, h)
        x, sw = self.view.right + 24, SIDEBAR - 48
        self.detail = Slider((x, 100, sw, 12), "Detail", 0.05, 0.95, 0.5, "{:.2f}", self.rebuild)
        self.min_len = Slider((x, 160, sw, 12), "Min length", 2, 150, 25, on_release=self.rebuild)
        self.count = Slider((x, 220, sw, 12), "Vectors", 1, 2001, 1001, on_release=self.clear)
        self.period = Slider((x, 280, sw, 12), "Seconds per cycle", 5, 120, 40)
        self.show = {"v": True, "c": False, "o": False, "f": False}
        self.paused = False

        self.widgets = [self.detail, self.min_len, self.count, self.period,
                        Button((x, 320, sw, 38), "Load photo...", self.open_dialog),
                        Button((x, 366, sw, 38), "Demo image", self.use_demo)]
        labels = [("v", "Vectors (V)"), ("c", "Circles (C)"), ("o", "Outline (O)"), ("f", "Follow (F)")]
        for i, (key, label) in enumerate(labels):
            rect = (x + (i % 2) * (sw // 2 + 4), 424 + (i // 2) * 46, sw // 2 - 4, 38)
            self.widgets.append(Button(rect, label, lambda k=key: self.toggle(k)))
        self.widgets.append(Button((x, 516, sw, 38), "Pause / play (Space)", self.pause))

        self.layer = pygame.Surface(self.view.size, pygame.SRCALPHA)
        self.dialog = None
        self.use_demo()
        
    def use_demo(self):
        self.image, self.name = demo_image(), "demo"
        self.rebuild()

    def load(self, path):
        """The photo is kept only in memory, until the app closes."""
        try:
            self.image = load_image(path)
        except Exception as err:
            self.message = f"Could not load: {err}"
            return
        self.name = os.path.basename(path)
        self.rebuild()

    def rebuild(self):
        try:
            lines = canny_lines(self.image, self.detail.value, int(round(self.min_len.value)))
            self.z, self.pen = join_lines(lines, N_POINTS)
        except ValueError as err:
            self.z, self.message = None, str(err)
        else:
            self.freqs, self.coefs = fourier_vectors(self.z)
            self.message = f"{self.name}: {len(lines)} lines"
        self.clear()

    def clear(self):
        self.t, self.trace = 0.0, []

    def open_dialog(self):
        if self.dialog is None:
            self.dialog = subprocess.Popen([sys.executable, "-c", DIALOG],
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.message = "Choose a file (or drag one onto this window)"

    def toggle(self, key):
        self.show[key] = not self.show[key]

    def pause(self):
        self.paused = not self.paused

    def handle(self, e):
        super().handle(e)
        if e.type == pygame.DROPFILE:
            self.load(e.file)
        elif e.type == pygame.KEYDOWN:
            if pygame.key.name(e.key) in self.show:
                self.toggle(pygame.key.name(e.key))
            elif e.key == pygame.K_SPACE:
                self.pause()
            elif e.key == pygame.K_r:
                self.clear()

    def update(self, dt):
        if self.dialog is not None and self.dialog.poll() is not None:
            out, _ = self.dialog.communicate()
            failed = self.dialog.returncode != 0
            self.dialog = None
            if out:
                self.load(out.decode("utf-8"))
            elif failed:
                self.message = "No file dialog: drag a photo here"
        if self.z is None or self.paused:
            return
        n = int(self.count.value)
        new_t = self.t + min(dt, 0.05) / self.period.value
        sub = np.linspace(self.t, new_t, 4)[1:]
        self.trace += zip(sub, evaluate(self.freqs[:n], self.coefs[:n], sub))
        self.trace = [(s, p) for s, p in self.trace if s > new_t - 1]   # one cycle
        self.t = new_t
        
    def draw(self, surface):
        if self.z is not None:
            self.draw_animation(surface.subsurface(self.view))
        pygame.draw.rect(surface, PANEL, (self.view.right, 0, SIDEBAR, self.view.h))
        super().draw(surface)
        text(surface, self.message[:38], (self.view.right + 16, 572), 20, MUTED)

    def draw_animation(self, screen):
        screen.fill(BG)
        z, pen, n = self.z, self.pen, int(self.count.value)
        joints = np.cumsum(self.coefs[:n] * np.exp(2j * np.pi * self.freqs[:n] * self.t))
        mid = complex(z.real.min() + z.real.max(), z.imag.min() + z.imag.max()) / 2
        fit = 0.85 * min(self.view.w / max(np.ptp(z.real), 1), self.view.h / max(np.ptp(z.imag), 1))
        zoom, focus = (fit * 5, joints[-1]) if self.show["f"] else (fit, mid)
        center = complex(self.view.w, self.view.h) / 2

        def xy(p):
            q = (p - focus) * zoom + center
            return (q.real, q.imag)

        if self.show["o"]:
            for i in np.flatnonzero(pen):
                pygame.draw.line(screen, (80, 80, 90), xy(z[i]), xy(z[(i + 1) % len(z)]))
        if self.show["v"] or self.show["c"]:
            self.layer.fill((0, 0, 0, 0))
            for a, b in zip(joints[:-1], joints[1:]):
                r = abs(b - a) * zoom
                if self.show["c"] and 1 < r < 3000:
                    pygame.draw.circle(self.layer, (90, 140, 220, 70), xy(a), r, 1)
                if self.show["v"]:
                    pygame.draw.aaline(self.layer, (235, 235, 235, 200), xy(a), xy(b))
            screen.blit(self.layer, (0, 0))
        for (_, p0), (s1, p1) in zip(self.trace, self.trace[1:]):
            if pen[int((s1 % 1) * len(pen))]:           # skip jumps
                pygame.draw.line(screen, ACCENT, xy(p0), xy(p1), 2)
