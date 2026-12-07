"""Run with:  python main.py"""
import pygame

from pages.cocktail import CocktailPage
from pages.compression import CompressionPage
from pages.convolution import ConvolutionPage
from pages.denoise import DenoisePage
from pages.epicycles import EpicyclesPage
from pages.menu import MenuPage
from ui.pygame_utils import BG, Button

PAGES = [EpicyclesPage, DenoisePage, CocktailPage, CompressionPage, ConvolutionPage]


class App:
    size = (1100, 750)

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption("FFT Lab")
        self.classes = {p.title: p for p in PAGES}
        self.pages = {}
        self.menu = MenuPage(self, list(self.classes))
        self.page = self.menu
        self.back = Button((12, 12, 100, 34), "< Menu", lambda: self.go(None))

    def go(self, name):
        if name is None:
            self.page = self.menu
            return
        if name not in self.pages:
            self.pages[name] = self.classes[name](self)
        self.page = self.pages[name]

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = clock.tick(60) / 1000
            for e in pygame.event.get():
                page = self.page
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    self.go(None)
                else:
                    page.handle(e)
                    if page is not self.menu and self.page is page:
                        self.back.handle(e)
            self.page.update(dt)
            self.screen.fill(BG)
            self.page.draw(self.screen)
            if self.page is not self.menu:
                self.back.draw(self.screen)
            pygame.display.flip()
        pygame.quit()


if __name__ == "__main__":
    App().run()
