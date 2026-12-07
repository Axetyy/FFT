"""Small pygame widgets and the Page base class."""
import pygame

BG = (10, 12, 20)
PANEL = (24, 28, 42)
ACCENT = (255, 220, 60)
TEXT = (220, 222, 230)
MUTED = (140, 145, 160)

_fonts = {}


def text(surface, msg, pos, size=24, color=TEXT, center=False):
    if size not in _fonts:
        _fonts[size] = pygame.font.Font(None, size)
    img = _fonts[size].render(msg, True, color)
    rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
    surface.blit(img, rect)


class Button:
    def __init__(self, rect, label, action):
        self.rect, self.label, self.action = pygame.Rect(rect), label, action

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.collidepoint(e.pos):
            self.action()

    def draw(self, surface):
        hover = self.rect.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(surface, (52, 60, 88) if hover else (36, 42, 62), self.rect, border_radius=8)
        text(surface, self.label, self.rect.center, center=True)


class Slider:
    """on_release is called once, when the mouse is let go."""

    def __init__(self, rect, label, lo, hi, value, fmt="{:.0f}", on_release=None):
        self.rect, self.label, self.lo, self.hi = pygame.Rect(rect), label, lo, hi
        self.value, self.fmt, self.on_release = value, fmt, on_release
        self.dragging = False

    def _set(self, x):
        f = min(1, max(0, (x - self.rect.x) / self.rect.w))
        self.value = self.lo + f * (self.hi - self.lo)

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.inflate(16, 16).collidepoint(e.pos):
            self.dragging = True
            self._set(e.pos[0])
        elif e.type == pygame.MOUSEMOTION and self.dragging:
            self._set(e.pos[0])
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.dragging:
            self.dragging = False
            if self.on_release:
                self.on_release()

    def draw(self, surface):
        text(surface, f"{self.label}: {self.fmt.format(self.value)}", (self.rect.x, self.rect.y - 22), 22)
        y = self.rect.centery
        x = self.rect.x + (self.value - self.lo) / (self.hi - self.lo) * self.rect.w
        pygame.draw.line(surface, (60, 66, 90), (self.rect.x, y), (self.rect.right, y), 4)
        pygame.draw.line(surface, ACCENT, (self.rect.x, y), (x, y), 4)
        pygame.draw.circle(surface, TEXT, (x, y), 8)


class Page:
    """Base class: override handle / update / draw."""
    title = ""

    def __init__(self, app):
        self.app = app
        self.widgets = []

    def handle(self, e):
        for w in self.widgets:
            w.handle(e)

    def update(self, dt):
        pass

    def draw(self, surface):
        for w in self.widgets:
            w.draw(surface)
