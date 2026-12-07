from ui.pygame_utils import Button, MUTED, Page, text


class MenuPage(Page):
    title = "Menu"

    def __init__(self, app, names):
        super().__init__(app)
        w, _ = app.size
        self.widgets = [
            Button((w // 2 - 220, 190 + i * 70, 440, 52), f"{i + 1}.  {name}",
                   lambda n=name: app.go(n))
            for i, name in enumerate(names)
        ]

    def draw(self, surface):
        text(surface, "FFT Lab", (self.app.size[0] // 2, 110), 72, center=True)
        super().draw(surface)
        text(surface, "ESC returns here from any page", (self.app.size[0] // 2, 600), 22, MUTED, center=True)
