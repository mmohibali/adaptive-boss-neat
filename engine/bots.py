from abc import ABC, abstractmethod
import math
import random
from engine import config
from engine.arena import CombatArena
from engine.entities import Action, Fighter, Projectile


def _lead_aim_angle(me: Fighter, enemy: Fighter, proj_speed: float) -> float:
    """Calculate an intercept angle that predicts where the enemy will move."""
    dx = enemy.x - me.x
    dy = enemy.y - me.y
    dist = math.hypot(dx, dy)
    time_to_hit = dist / max(1.0, proj_speed)
    # Predict future position (damped slightly so erratic jitter doesn't over-lead)
    pred_x = enemy.x + enemy.vx * time_to_hit * 0.75
    pred_y = enemy.y + enemy.vy * time_to_hit * 0.75
    return math.atan2(pred_y - me.y, pred_x - me.x)


def _find_closest_threat(
    me: Fighter,
    projectiles: list[Projectile],
    max_dist: float = 170.0,
) -> tuple[Projectile | None, float]:
    """Return the nearest enemy projectile heading roughly toward `me`."""
    closest: Projectile | None = None
    closest_dist = max_dist

    for p in projectiles:
        if p.owner_id == me.fighter_id:
            continue
        rx = me.x - p.x
        ry = me.y - p.y
        dist = math.hypot(rx, ry)
        if dist >= closest_dist or dist < 1e-5:
            continue
        # Dot product checks if projectile velocity points toward the fighter
        speed = math.hypot(p.vx, p.vy)
        if speed > 1e-5 and ((rx * p.vx + ry * p.vy) / (dist * speed)) > 0.45:
            closest = p
            closest_dist = dist

    return closest, closest_dist


def _dodge_vector(me: Fighter, proj: Projectile) -> tuple[float, float]:
    """Return a unit vector perpendicular to an incoming bullet, away from walls."""
    speed = max(1e-5, math.hypot(proj.vx, proj.vy))
    # Two perpendicular options to the bullet's travel direction
    px1, py1 = -proj.vy / speed, proj.vx / speed
    px2, py2 = proj.vy / speed, -proj.vx / speed

    # Pick whichever side stays closer to the center of the arena
    cx, cy = config.ARENA_WIDTH * 0.5, config.ARENA_HEIGHT * 0.5
    d1 = math.hypot((me.x + px1 * 60.0) - cx, (me.y + py1 * 60.0) - cy)
    d2 = math.hypot((me.x + px2 * 60.0) - cx, (me.y + py2 * 60.0) - cy)
    return (px1, py1) if d1 < d2 else (px2, py2)


def _wall_avoidance(me: Fighter, margin: float = 75.0) -> tuple[float, float]:
    """Gentle push away from arena walls to prevent bots getting stuck in corners."""
    wx, wy = 0.0, 0.0
    if me.x < margin:
        wx += (margin - me.x) / margin
    elif me.x > config.ARENA_WIDTH - margin:
        wx -= (me.x - (config.ARENA_WIDTH - margin)) / margin

    if me.y < margin:
        wy += (margin - me.y) / margin
    elif me.y > config.ARENA_HEIGHT - margin:
        wy -= (me.y - (config.ARENA_HEIGHT - margin)) / margin
    return wx, wy


class CombatBot(ABC):
    """Base interface for all scripted combat opponents."""

    name: str = "base"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        """Reset internal bot state and RNG before a new match."""
        self.rng.seed(self.seed)

    @abstractmethod
    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        """Compute the next tick's Action given the current arena state."""


class RusherBot(CombatBot):
    """Aggressive close-quarters brawler that pressures with dashes and spread bursts."""

    name = "rusher"

    def reset(self) -> None:
        super().reset()
        self.strafe_sign = 1.0 if self.rng.random() > 0.5 else -1.0
        self.next_flip_time = 1.8

    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        me = arena.player if fighter_id == "player" else arena.boss
        enemy = arena.boss if fighter_id == "player" else arena.player

        if arena.elapsed_time >= self.next_flip_time:
            self.strafe_sign *= -1.0
            self.next_flip_time = arena.elapsed_time + self.rng.uniform(1.4, 2.6)

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        # Perpendicular orbit vector
        sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign

        # Push hard toward enemy until inside preferred brawl range (~125px)
        if dist > 140.0:
            mx, my = ux * 0.85 + sx * 0.35, uy * 0.85 + sy * 0.35
        elif dist < 85.0:
            mx, my = -ux * 0.4 + sx * 0.9, -uy * 0.4 + sy * 0.9
        else:
            mx, my = sx, sy

        threat, threat_dist = _find_closest_threat(me, arena.projectiles, max_dist=110.0)
        dash = False
        if threat is not None and threat_dist < 62.0 and me.dash_cd <= 0.0:
            # Dash aggressively through incoming bullet toward the enemy
            mx, my = ux * 0.7 + sx * 0.5, uy * 0.7 + sy * 0.5
            dash = True
        elif dist > 280.0 and me.dash_cd <= 0.0:
            # Gap-close dash
            mx, my = ux, uy
            dash = True

        aim = _lead_aim_angle(me, enemy, config.PROJ_SPEED)
        use_spread = dist < 210.0 and me.spread_cd <= 0.0
        return Action(
            move_x=mx,
            move_y=my,
            fire=not use_spread,
            dash=dash,
            spread=use_spread,
            aim_angle=aim,
        )


class SniperBot(CombatBot):
    """Long-range kiter with predictive aiming and defensive escape dashes."""

    name = "sniper"

    def reset(self) -> None:
        super().reset()
        self.strafe_sign = 1.0 if self.rng.random() > 0.5 else -1.0
        self.next_flip_time = 2.2

    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        me = arena.player if fighter_id == "player" else arena.boss
        enemy = arena.boss if fighter_id == "player" else arena.player

        if arena.elapsed_time >= self.next_flip_time:
            self.strafe_sign *= -1.0
            self.next_flip_time = arena.elapsed_time + self.rng.uniform(1.8, 3.2)

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign

        # Maintain 310-380px spacing while steering clear of arena corners
        wx, wy = _wall_avoidance(me, margin=90.0)
        if dist < 290.0:
            mx, my = -ux * 0.8 + sx * 0.5 + wx * 1.1, -uy * 0.8 + sy * 0.5 + wy * 1.1
        elif dist > 400.0:
            mx, my = ux * 0.5 + sx * 0.7 + wx, uy * 0.5 + sy * 0.7 + wy
        else:
            mx, my = sx * 0.9 + wx * 1.1, sy * 0.9 + wy * 1.1

        # Sidestep or escape-dash against close threats or rushing enemies
        threat, threat_dist = _find_closest_threat(me, arena.projectiles, max_dist=185.0)
        dash = False
        if threat is not None:
            ddx, ddy = _dodge_vector(me, threat)
            mx = mx * 0.35 + ddx * 1.2
            my = my * 0.35 + ddy * 1.2
            if threat_dist < 68.0 and me.dash_cd <= 0.0:
                dash = True
        elif dist < 130.0 and me.dash_cd <= 0.0:
            # Emergency disengage dash
            mx, my = -ux + wx, -uy + wy
            dash = True

        aim = _lead_aim_angle(me, enemy, config.PROJ_SPEED)
        use_spread = dist < 170.0 and me.spread_cd <= 0.0
        return Action(
            move_x=mx,
            move_y=my,
            fire=not use_spread,
            dash=dash,
            spread=use_spread,
            aim_angle=aim,
        )


class DodgerBot(CombatBot):
    """Erratic mid-range skirmisher that weaves and actively dodges projectile streams."""

    name = "dodger"

    def reset(self) -> None:
        super().reset()
        self.phase = self.rng.uniform(0.0, math.tau)
        self.freq = self.rng.uniform(2.0, 2.8)

    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        me = arena.player if fighter_id == "player" else arena.boss
        enemy = arena.boss if fighter_id == "player" else arena.player

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist

        # Sinusoidal lateral weaving around mid-range (~230px)
        weave = math.sin(arena.elapsed_time * self.freq + self.phase)
        sx, sy = -uy * weave, ux * weave
        radial = 0.45 if dist > 260.0 else (-0.45 if dist < 170.0 else 0.0)
        wx, wy = _wall_avoidance(me, margin=85.0)

        mx = ux * radial + sx + wx * 1.2
        my = uy * radial + sy + wy * 1.2

        # Prioritize bullet evasion above weaving
        threat, threat_dist = _find_closest_threat(me, arena.projectiles, max_dist=190.0)
        dash = False
        if threat is not None:
            ddx, ddy = _dodge_vector(me, threat)
            mx = ddx * 1.4 + wx * 0.5
            my = ddy * 1.4 + wy * 0.5
            if threat_dist < 75.0 and me.dash_cd <= 0.0:
                dash = True

        aim = _lead_aim_angle(me, enemy, config.PROJ_SPEED)
        use_spread = dist < 245.0 and me.spread_cd <= 0.0
        return Action(
            move_x=mx,
            move_y=my,
            fire=not use_spread,
            dash=dash,
            spread=use_spread,
            aim_angle=aim,
        )


def create_training_bots(seed: int = 42) -> list[CombatBot]:
    """Instantiate the full 3-archetype training curriculum."""
    return [
        RusherBot(seed=seed),
        SniperBot(seed=seed + 1),
        DodgerBot(seed=seed + 2),
    ]