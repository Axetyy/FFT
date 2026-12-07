from ui.pygame_utils import MUTED, Page, text


class PlaceholderPage(Page):
    description = []

    def draw(self, surface):
        text(surface, self.title, (40, 80), 44)
        for i, line in enumerate(self.description):
            text(surface, line, (40, 140 + i * 30), 26)
        text(surface, "Not implemented yet.", (40, 160 + len(self.description) * 30), 26, MUTED)
        super().draw(surface)
