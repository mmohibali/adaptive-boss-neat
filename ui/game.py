"""
Usage:
    python -m ui.game
    python -m ui.game --mode sniper --difficulty hard
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import pickle
import random
import neat
import pygame
from ai.network_inspector import InspectableNetwork
from engine import config
from engine.arena import CombatArena
from engine.bots import CombatBot, DodgerBot, RusherBot, SniperBot
from engine.entities import Action, ArenaEvent, Fighter
from ui.neural_hud import NeuralTopologyHUD
from ui.sprites import SpriteSheet, load_sprites


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEAT_CONFIG_PATH = PROJECT_ROOT / "ai" / "neat_config.ini"
CHAMPION_PKL_PATH = PROJECT_ROOT / "models" / "champion_genome.pkl"

HUD_WIDTH = 440
WINDOW_WIDTH = int(config.ARENA_WIDTH) + HUD_WIDTH
WINDOW_HEIGHT = int(config.ARENA_HEIGHT)

ARENA_BG = (11, 15, 25)
GRID_COLOR = (22, 30, 48)
DIFFICULTIES = ("easy", "normal", "hard")


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    radius: float
    life: float
    max_life: float


@dataclass
class Afterimage:
    x: float
    y: float
    angle: float
    is_boss: bool
    life: float
    max_life: float = 0.22


def load_champion_network(
    genome_path: Path = CHAMPION_PKL_PATH,
    config_path: Path = NEAT_CONFIG_PATH,
) -> InspectableNetwork:
    """Load the saved champion genome into an InspectableNetwork."""
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_path),
    )
    if not genome_path.exists():
        raise FileNotFoundError(
            f"Champion genome not found at {genome_path}. "
            "Run `python -m ai.train --generations 35` first."
        )
    with open(genome_path, "rb") as f:
        genome = pickle.load(f)
    return InspectableNetwork.from_genome(genome, neat_config)


class ArenaApp:
    """Main interactive Pygame application."""

    def __init__(
        self,
        network: InspectableNetwork,
        initial_mode: str = "human",
        initial_difficulty: str = "normal",
    ) -> None:
        pygame.init()
        pygame.display.set_caption("Adaptive Boss Arena — NEAT Neuroevolution")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.network = network
        self.sprites: SpriteSheet = load_sprites()
        self.hud = NeuralTopologyHUD(
            pygame.Rect(int(config.ARENA_WIDTH), 0, HUD_WIDTH, WINDOW_HEIGHT),
            self.network,
        )
        self.font_banner = pygame.font.SysFont("consolas", 34, bold=True)
        self.font_sub = pygame.font.SysFont("consolas", 16)
        self.font_hud = pygame.font.SysFont("consolas", 13, bold=True)

        self.arena = CombatArena(record_events=True)
        self.particles: list[Particle] = []
        self.afterimages: list[Afterimage] = []
        self.shake_timer = 0.0
        self.shake_intensity = 0.0

        self.spawn_idx = 0
        self.difficulty = initial_difficulty
        self.mode = initial_mode
        self.bot: CombatBot | None = None
        self._set_mode(initial_mode)

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        if mode == "rusher":
            self.bot = RusherBot(seed=42, difficulty=self.difficulty)
        elif mode == "sniper":
            self.bot = SniperBot(seed=42, difficulty=self.difficulty)
        elif mode == "dodger":
            self.bot = DodgerBot(seed=42, difficulty=self.difficulty)
        else:
            self.mode = "human"
            self.bot = None
        self._reset_match()

    def _cycle_difficulty(self) -> None:
        idx = (DIFFICULTIES.index(self.difficulty) + 1) % len(DIFFICULTIES)
        self.difficulty = DIFFICULTIES[idx]
        if self.mode != "human":
            self._set_mode(self.mode)

    def _reset_match(self) -> None:
        self.arena.reset(spawn_index=self.spawn_idx)
        self.spawn_idx = (self.spawn_idx + 1) % 4
        if self.bot is not None:
            self.bot.reset()
        self.particles.clear()
        self.afterimages.clear()
        self.shake_timer = 0.0

    def _read_human_action(self, dash_pressed: bool, spread_pressed: bool) -> Action:
        keys = pygame.key.get_pressed()
        mx = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(keys[pygame.K_a] or keys[pygame.K_LEFT])
        my = float(keys[pygame.K_s] or keys[pygame.K_DOWN]) - float(keys[pygame.K_w] or keys[pygame.K_UP])

        mouse_x, mouse_y = pygame.mouse.get_pos()
        mouse_x = min(mouse_x, int(config.ARENA_WIDTH))
        aim = math.atan2(mouse_y - self.arena.player.y, mouse_x - self.arena.player.x)
        mouse_buttons = pygame.mouse.get_pressed()

        return Action(
            move_x=mx,
            move_y=my,
            fire=mouse_buttons[0],
            dash=dash_pressed or keys[pygame.K_SPACE],
            spread=spread_pressed or mouse_buttons[2],
            aim_angle=aim,
        )

    def _spawn_burst(
        self,
        x: float,
        y: float,
        color: tuple[int, int, int],
        count: int,
        speed_range: tuple[float, float] = (60.0, 220.0),
        life: float = 0.35,
    ) -> None:
        for _ in range(count):
            ang = random.uniform(0.0, math.tau)
            spd = random.uniform(*speed_range)
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    color=color,
                    radius=random.uniform(2.0, 4.5),
                    life=life,
                    max_life=life,
                )
            )

    def _process_events(self, events: list[ArenaEvent]) -> None:
        for ev in events:
            if ev.kind == "hit":
                col = (251, 113, 133) if ev.actor_id == "boss" else (56, 189, 248)
                self._spawn_burst(ev.x, ev.y, col, count=12, life=0.32)
                self.shake_timer = 0.14
                self.shake_intensity = 6.0
            elif ev.kind == "graze":
                self._spawn_burst(ev.x, ev.y, (250, 204, 21), count=6, speed_range=(40, 140), life=0.22)
            elif ev.kind == "spread":
                self._spawn_burst(ev.x, ev.y, (251, 146, 60), count=10, speed_range=(70, 180), life=0.25)
            elif ev.kind == "ko":
                self._spawn_burst(ev.x, ev.y, (255, 255, 255), count=36, speed_range=(80, 340), life=0.7)
                self.shake_timer = 0.35
                self.shake_intensity = 12.0

    def _update_fx(self, dt: float) -> None:
        for fighter in (self.arena.player, self.arena.boss):
            if fighter.is_dashing:
                self.afterimages.append(
                    Afterimage(
                        x=fighter.x,
                        y=fighter.y,
                        angle=fighter.facing_angle,
                        is_boss=(fighter.fighter_id == "boss"),
                        life=0.22,
                    )
                )

        alive_particles = []
        for p in self.particles:
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.94
            p.vy *= 0.94
            p.life -= dt
            if p.life > 0:
                alive_particles.append(p)
        self.particles = alive_particles

        alive_afterimages = []
        for a in self.afterimages:
            a.life -= dt
            if a.life > 0:
                alive_afterimages.append(a)
        self.afterimages = alive_afterimages

        self.shake_timer = max(0.0, self.shake_timer - dt)

    def _draw_arena(self) -> None:
        arena_surf = pygame.Surface((int(config.ARENA_WIDTH), int(config.ARENA_HEIGHT)))
        arena_surf.fill(ARENA_BG)

        for x in range(0, int(config.ARENA_WIDTH), 40):
            pygame.draw.line(arena_surf, GRID_COLOR, (x, 0), (x, int(config.ARENA_HEIGHT)))
        for y in range(0, int(config.ARENA_HEIGHT), 40):
            pygame.draw.line(arena_surf, GRID_COLOR, (0, y), (int(config.ARENA_WIDTH), y))

        for ghost in self.afterimages:
            base = self.sprites.boss if ghost.is_boss else self.sprites.player
            rot = pygame.transform.rotate(base, -math.degrees(ghost.angle))
            rot.set_alpha(int(130 * (ghost.life / ghost.max_life)))
            arena_surf.blit(rot, rot.get_rect(center=(ghost.x, ghost.y)))

        for proj in self.arena.projectiles:
            if proj.owner_id == "player":
                img = self.sprites.bullet_player
            elif proj.is_spread:
                img = self.sprites.bullet_spread
            else:
                img = self.sprites.bullet_boss
            arena_surf.blit(img, img.get_rect(center=(proj.x, proj.y)))

        self._draw_fighter(arena_surf, self.arena.player, is_boss=False)
        self._draw_fighter(arena_surf, self.arena.boss, is_boss=True)

        for p in self.particles:
            alpha_ratio = max(0.0, p.life / p.max_life)
            rad = max(1, int(p.radius * alpha_ratio))
            pygame.draw.circle(arena_surf, p.color, (int(p.x), int(p.y)), rad)

        self._draw_top_bars(arena_surf)

        if self.arena.done:
            overlay = pygame.Surface((int(config.ARENA_WIDTH), int(config.ARENA_HEIGHT)), pygame.SRCALPHA)
            overlay.fill((8, 10, 18, 155))
            arena_surf.blit(overlay, (0, 0))

            if self.arena.winner == "boss":
                msg, col = "NEAT BOSS WINS", (244, 63, 94)
            elif self.arena.winner == "player":
                msg, col = "CHALLENGER WINS!", (34, 211, 238)
            else:
                msg, col = "DRAW", (250, 204, 21)

            banner = self.font_banner.render(msg, True, col)
            sub = self.font_sub.render("Press [R] Rematch | [H] Human | [1-3] Bots | [B] Bot Tier", True, (226, 232, 240))
            arena_surf.blit(banner, banner.get_rect(center=(config.ARENA_WIDTH / 2, config.ARENA_HEIGHT / 2 - 20)))
            arena_surf.blit(sub, sub.get_rect(center=(config.ARENA_WIDTH / 2, config.ARENA_HEIGHT / 2 + 24)))

        ox = oy = 0
        if self.shake_timer > 0:
            mag = int(self.shake_intensity * (self.shake_timer / 0.2))
            ox = random.randint(-mag, mag)
            oy = random.randint(-mag, mag)
        self.screen.blit(arena_surf, (ox, oy))

    def _draw_fighter(self, surf: pygame.Surface, fighter: Fighter, is_boss: bool) -> None:
        if not fighter.is_alive:
            return
        if fighter.is_dashing:
            pygame.draw.circle(surf, (250, 204, 21), (int(fighter.x), int(fighter.y)), int(fighter.radius + 7), 2)

        sprite = self.sprites.boss if is_boss else self.sprites.player
        rotated = pygame.transform.rotate(sprite, -math.degrees(fighter.facing_angle))
        surf.blit(rotated, rotated.get_rect(center=(fighter.x, fighter.y)))

        bar_w = 34
        bx = int(fighter.x - bar_w / 2)
        by = int(fighter.y + fighter.radius + 8)
        ready = 1.0 - (fighter.dash_cd / config.DASH_COOLDOWN)
        pygame.draw.rect(surf, (30, 41, 59), (bx, by, bar_w, 4))
        fill_col = (250, 204, 21) if ready >= 0.99 else (100, 116, 139)
        pygame.draw.rect(surf, fill_col, (bx, by, int(bar_w * ready), 4))

    def _draw_top_bars(self, surf: pygame.Surface) -> None:
        p_ratio = self.arena.player.hp / self.arena.player.max_hp
        pygame.draw.rect(surf, (30, 41, 59), (18, 16, 260, 16), border_radius=4)
        pygame.draw.rect(surf, (34, 211, 238), (18, 16, int(260 * p_ratio), 16), border_radius=4)
        label_l = "HUMAN" if self.mode == "human" else f"{self.mode.upper()} ({self.difficulty.upper()})"
        surf.blit(self.font_hud.render(f"{label_l}  {self.arena.player.hp:.0f}", True, (240, 249, 255)), (24, 17))

        b_ratio = self.arena.boss.hp / self.arena.boss.max_hp
        bx = int(config.ARENA_WIDTH) - 278
        pygame.draw.rect(surf, (30, 41, 59), (bx, 16, 260, 16), border_radius=4)
        pygame.draw.rect(surf, (244, 63, 94), (bx + int(260 * (1.0 - b_ratio)), 16, int(260 * b_ratio), 16), border_radius=4)
        lbl_b = self.font_hud.render(f"NEAT BOSS  {self.arena.boss.hp:.0f}", True, (255, 241, 242))
        surf.blit(lbl_b, (bx + 254 - lbl_b.get_width(), 17))

        rem = max(0.0, config.MAX_MATCH_DURATION - self.arena.elapsed_time)
        t_lbl = self.font_hud.render(f"{rem:04.1f}s", True, (226, 232, 240))
        surf.blit(t_lbl, t_lbl.get_rect(center=(config.ARENA_WIDTH / 2, 24)))

    def run(self) -> None:
        running = True
        while running:
            dash_pressed = False
            spread_pressed = False

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self._reset_match()
                    elif event.key == pygame.K_h:
                        self._set_mode("human")
                    elif event.key == pygame.K_1:
                        self._set_mode("rusher")
                    elif event.key == pygame.K_2:
                        self._set_mode("sniper")
                    elif event.key == pygame.K_3:
                        self._set_mode("dodger")
                    elif event.key == pygame.K_b:
                        self._cycle_difficulty()
                    elif event.key == pygame.K_SPACE:
                        dash_pressed = True
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                    spread_pressed = True

            if not self.arena.done:
                sensors = self.arena.get_sensors("boss")
                outputs = self.network.activate(sensors)
                boss_action = Action.from_network_output(outputs)

                if self.bot is not None:
                    player_action = self.bot.decide(self.arena, fighter_id="player")
                else:
                    player_action = self._read_human_action(dash_pressed, spread_pressed)

                events = self.arena.step(player_action, boss_action, dt=config.DT)
                self._process_events(events)

            self._update_fx(config.DT)
            self._draw_arena()

            if self.mode == "human":
                mode_label = "Human vs NEAT Boss"
            else:
                mode_label = f"{self.mode.capitalize()}Bot [{self.difficulty.upper()}] vs Boss ([B] Tier)"
            self.hud.draw(self.screen, self.arena, mode_label)

            pygame.display.flip()
            self.clock.tick(config.FPS)

        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play or spectate the NEAT Adaptive Boss Arena.")
    parser.add_argument(
        "--mode",
        choices=["human", "rusher", "sniper", "dodger"],
        default="human",
        help="Start in Human playable mode or Bot spectator mode.",
    )
    parser.add_argument(
        "--difficulty",
        choices=list(DIFFICULTIES),
        default="normal",
        help="Bot difficulty tier for spectator modes.",
    )
    args = parser.parse_args()
    network = load_champion_network()
    ArenaApp(network, initial_mode=args.mode, initial_difficulty=args.difficulty).run()


if __name__ == "__main__":
    main()