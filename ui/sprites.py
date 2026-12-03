from dataclasses import dataclass
from pathlib import Path
import pygame


SPRITES_DIR = Path(__file__).resolve().parent.parent / "assets" / "sprites"


@dataclass
class SpriteSheet:
    player: pygame.Surface
    boss: pygame.Surface
    bullet_player: pygame.Surface
    bullet_boss: pygame.Surface
    bullet_spread: pygame.Surface
    using_custom_sprites: bool


def _load_optional_png(filename: str, size: tuple[int, int]) -> pygame.Surface | None:
    path = SPRITES_DIR / filename
    if not path.exists():
        return None
    img = pygame.image.load(str(path)).convert_alpha()
    return pygame.transform.smoothscale(img, size)


def _make_fighter_sprite(
    primary: tuple[int, int, int],
    accent: tuple[int, int, int],
    is_boss: bool,
) -> pygame.Surface:
    """Procedural top-down sci-fi fighter facing right (0 radians)."""
    surf = pygame.Surface((48, 48), pygame.SRCALPHA)
    cx, cy = 24, 24

    # Subtle outer energy ring
    pygame.draw.circle(surf, (*primary, 45), (cx, cy), 22)

    if is_boss:
        # Angular boss chassis with twin forward cannons
        hull = [(42, 24), (26, 8), (10, 12), (6, 24), (10, 36), (26, 40)]
        pygame.draw.polygon(surf, primary, hull)
        pygame.draw.polygon(surf, accent, hull, 2)
        # Forward twin cannon barrels
        pygame.draw.rect(surf, accent, (30, 13, 12, 4), border_radius=2)
        pygame.draw.rect(surf, accent, (30, 31, 12, 4), border_radius=2)
        # Glowing neural core
        pygame.draw.circle(surf, (255, 240, 180), (22, 24), 6)
        pygame.draw.circle(surf, accent, (22, 24), 6, 2)
    else:
        # Sleek striker hull for the player / bot
        hull = [(42, 24), (14, 10), (19, 24), (14, 38)]
        pygame.draw.polygon(surf, primary, hull)
        pygame.draw.polygon(surf, accent, hull, 2)
        pygame.draw.circle(surf, (220, 250, 255), (24, 24), 5)

    return surf


def _make_bullet_sprite(
    core: tuple[int, int, int],
    glow: tuple[int, int, int],
    radius: int,
) -> pygame.Surface:
    size = radius * 4
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size // 2
    pygame.draw.circle(surf, (*glow, 90), (c, c), radius * 2 - 1)
    pygame.draw.circle(surf, glow, (c, c), radius + 1)
    pygame.draw.circle(surf, core, (c, c), max(2, radius - 2))
    return surf


def load_sprites() -> SpriteSheet:
    """Load Kenney CC0 sprites if available, otherwise fall back to procedural art."""
    custom_player = _load_optional_png("player.png", (44, 44))
    custom_boss = _load_optional_png("boss.png", (48, 48))
    custom_bp = _load_optional_png("bullet_player.png", (16, 16))
    custom_bb = _load_optional_png("bullet_boss.png", (16, 16))

    using_custom = any(s is not None for s in (custom_player, custom_boss, custom_bp, custom_bb))

    return SpriteSheet(
        player=custom_player or _make_fighter_sprite((34, 184, 207), (165, 243, 252), is_boss=False),
        boss=custom_boss or _make_fighter_sprite((225, 29, 72), (253, 164, 175), is_boss=True),
        bullet_player=custom_bp or _make_bullet_sprite((230, 255, 255), (56, 189, 248), 5),
        bullet_boss=custom_bb or _make_bullet_sprite((255, 235, 235), (244, 63, 94), 5),
        bullet_spread=_make_bullet_sprite((255, 250, 205), (251, 146, 60), 4),
        using_custom_sprites=using_custom,
    )