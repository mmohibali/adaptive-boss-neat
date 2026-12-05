from abc import ABC, abstractmethod
import math
import random
from engine import config
from engine.arena import CombatArena
from engine.entities import Action, Fighter, Projectile


DIFFICULTY_PROFILES: dict[str, dict[str, float]] = {
    "easy": {
        "decision_interval": 0.18,
        "ttc_scale": 0.56,
        "dodge_weight": 0.42,
        "move_blend": 0.55,
        "lead_mult": 0.38,
        "aim_jitter": 0.14,
        "dash_chance": 0.28,
        "dash_ttc": 0.13,
        "speed_mult": 0.80,
        "fire_chance": 0.62,
        "pad_bonus": 0.0,
        "ema_alpha": 0.12,
        "spread_range_bonus": 0.0,
    },
    "normal": {
        "decision_interval": 0.055,
        "ttc_scale": 0.95,
        "dodge_weight": 1.30,
        "move_blend": 0.32,
        "lead_mult": 0.90,
        "aim_jitter": 0.025,
        "dash_chance": 0.90,
        "dash_ttc": 0.15,
        "speed_mult": 1.00,
        "fire_chance": 0.95,
        "pad_bonus": 2.5,
        "ema_alpha": 0.16,
        "spread_range_bonus": 15.0,
    },
    "hard": {
        "decision_interval": 0.025,
        "ttc_scale": 1.05,
        "dodge_weight": 1.85,
        "move_blend": 0.12,
        "lead_mult": 1.00,
        "aim_jitter": 0.0,
        "dash_chance": 1.00,
        "dash_ttc": 0.11,
        "speed_mult": 1.00,
        "fire_chance": 1.00,
        "pad_bonus": 2.0,
        "ema_alpha": 0.16,
        "spread_range_bonus": 0.0,
    },
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _normalize(mx: float, my: float) -> tuple[float, float]:
    mag = math.hypot(mx, my)
    if mag < 1e-5:
        return 0.0, 0.0
    return mx / mag, my / mag


def _wall_avoidance(me: Fighter, margin: float = 95.0) -> tuple[float, float]:
    wx, wy = 0.0, 0.0
    if me.x < margin:
        wx += ((margin - me.x) / margin) ** 1.2
    elif me.x > config.ARENA_WIDTH - margin:
        wx -= ((me.x - (config.ARENA_WIDTH - margin)) / margin) ** 1.2

    if me.y < margin:
        wy += ((margin - me.y) / margin) ** 1.2
    elif me.y > config.ARENA_HEIGHT - margin:
        wy -= ((me.y - (config.ARENA_HEIGHT - margin)) / margin) ** 1.2
    return wx, wy


def _find_imminent_threat(
    me: Fighter,
    projectiles: list[Projectile],
    pref_dx: float,
    pref_dy: float,
    max_ttc: float = 0.45,
    safety_pad: float = 10.0,
    multi_bullet_safe: bool = False,
) -> tuple[float, float, float]:
    """Find the single enemy projectile most imminently colliding with `me`."""
    best_ttc = max_ttc
    best_escape = (0.0, 0.0)
    best_proj: Projectile | None = None
    cx, cy = config.ARENA_WIDTH * 0.5, config.ARENA_HEIGHT * 0.5
    enemy_projs: list[Projectile] = []

    for p in projectiles:
        if p.owner_id == me.fighter_id:
            continue
        enemy_projs.append(p)
        v_sq = p.vx * p.vx + p.vy * p.vy
        if v_sq < 1e-5:
            continue

        rx = me.x - p.x
        ry = me.y - p.y
        ttc = (rx * p.vx + ry * p.vy) / v_sq
        if ttc <= 0.0 or ttc >= best_ttc:
            continue

        close_x = p.x + p.vx * ttc
        close_y = p.y + p.vy * ttc
        off_x = me.x - close_x
        off_y = me.y - close_y
        miss_dist = math.hypot(off_x, off_y)

        if miss_dist > me.radius + p.radius + safety_pad:
            continue

        best_ttc = ttc
        best_proj = p
        if miss_dist > 4.0:
            best_escape = (off_x / miss_dist, off_y / miss_dist)
        else:
            spd = math.sqrt(v_sq)
            px1, py1 = -p.vy / spd, p.vx / spd
            px2, py2 = p.vy / spd, -p.vx / spd
            to_cx, to_cy = _normalize(cx - me.x, cy - me.y)
            score1 = (px1 * pref_dx + py1 * pref_dy) + 0.6 * (px1 * to_cx + py1 * to_cy)
            score2 = (px2 * pref_dx + py2 * pref_dy) + 0.6 * (px2 * to_cx + py2 * to_cy)
            best_escape = (px1, py1) if score1 >= score2 else (px2, py2)

    if best_ttc >= max_ttc or best_proj is None:
        return 0.0, 0.0, float("inf")

    if multi_bullet_safe and len(enemy_projs) > 1:
        spd = max(1e-5, math.hypot(best_proj.vx, best_proj.vy))
        ux, uy = best_proj.vx / spd, best_proj.vy / spd
        px1, py1 = -uy, ux
        px2, py2 = uy, -ux
        candidates = (
            best_escape,
            (px1, py1),
            (px2, py2),
            _normalize(px1 - ux * 0.4, py1 - uy * 0.4),
            _normalize(px2 - ux * 0.4, py2 - uy * 0.4),
        )
        lookahead = min(0.20, best_ttc + 0.04)
        best_score = -1e9
        for cand_x, cand_y in candidates:
            fx = _clamp(me.x + cand_x * config.FIGHTER_SPEED * lookahead, me.radius, config.ARENA_WIDTH - me.radius)
            fy = _clamp(me.y + cand_y * config.FIGHTER_SPEED * lookahead, me.radius, config.ARENA_HEIGHT - me.radius)
            min_clear = 1e9
            for p in enemy_projs:
                px = p.x + p.vx * lookahead
                py = p.y + p.vy * lookahead
                d = math.hypot(fx - px, fy - py)
                if d < min_clear:
                    min_clear = d
            center_bias = -0.02 * math.hypot(fx - cx, fy - cy)
            score = min_clear + center_bias
            if score > best_score:
                best_score = score
                best_escape = (cand_x, cand_y)

    return best_escape[0], best_escape[1], best_ttc


class CombatBot(ABC):
    """Base interface for all scripted combat opponents with configurable difficulty."""

    name: str = "base"

    def __init__(self, seed: int = 42, difficulty: str = "normal") -> None:
        if difficulty not in DIFFICULTY_PROFILES:
            raise ValueError(f"Unknown difficulty '{difficulty}'. Use easy, normal, or hard.")
        self.seed = seed
        self.difficulty = difficulty
        self.profile = DIFFICULTY_PROFILES[difficulty]
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        self.rng.seed(self.seed)
        self.est_vx = 0.0
        self.est_vy = 0.0
        self.next_react_time = 0.0
        self.last_react_time = 0.0
        self.cached_ev_x = 0.0
        self.cached_ev_y = 0.0
        self.cached_ttc = float("inf")
        self.cached_aim_noise = 0.0
        self.cached_want_dash = False
        self.cached_can_fire = True

    def _update_target_velocity(self, enemy: Fighter, alpha_mult: float = 1.0) -> None:
        alpha = min(0.50, self.profile["ema_alpha"] * alpha_mult)
        evx, evy = enemy.vx, enemy.vy
        spd = math.hypot(evx, evy)
        if spd > config.FIGHTER_SPEED:
            scale = config.FIGHTER_SPEED / spd
            evx *= scale
            evy *= scale
        self.est_vx += alpha * (evx - self.est_vx)
        self.est_vy += alpha * (evy - self.est_vy)

    def _poll_threat_perception(
        self,
        arena: CombatArena,
        me: Fighter,
        pref_dx: float,
        pref_dy: float,
        base_ttc: float,
        safety_pad: float,
        jitter_mult: float = 1.0,
        interval_mult: float = 1.0,
        dash_mult: float = 1.0,
    ) -> tuple[float, float, float, float]:
        """Refresh threat perception, aim jitter, and fire cadence at reaction interval."""
        max_ttc = base_ttc * self.profile["ttc_scale"]
        eff_pad = safety_pad + self.profile["pad_bonus"]
        if arena.elapsed_time >= self.next_react_time:
            ev_x, ev_y, ttc = _find_imminent_threat(
                me,
                arena.projectiles,
                pref_dx,
                pref_dy,
                max_ttc=max_ttc,
                safety_pad=eff_pad,
                multi_bullet_safe=(self.difficulty == "hard"),
            )
            self.cached_ev_x = ev_x
            self.cached_ev_y = ev_y
            self.cached_ttc = ttc
            jitter = self.profile["aim_jitter"] * jitter_mult
            self.cached_aim_noise = self.rng.uniform(-jitter, jitter)
            self.cached_want_dash = self.rng.random() < min(1.0, self.profile["dash_chance"] * dash_mult)
            self.cached_can_fire = self.rng.random() < self.profile["fire_chance"]
            self.last_react_time = arena.elapsed_time
            self.next_react_time = arena.elapsed_time + (
                self.profile["decision_interval"] * interval_mult
            )

        if math.isinf(self.cached_ttc):
            return 0.0, 0.0, float("inf"), max_ttc

        elapsed_since = max(0.0, arena.elapsed_time - self.last_react_time)
        eff_ttc = max(0.0, self.cached_ttc - elapsed_since)
        return self.cached_ev_x, self.cached_ev_y, eff_ttc, max_ttc

    def _smart_aim(
        self,
        me: Fighter,
        enemy: Fighter,
        base_lead: float,
        elapsed: float = 0.0,
    ) -> float:
        lead_scale = min(1.0, base_lead * self.profile["lead_mult"])
        if self.difficulty == "hard" and int(elapsed / 0.34) % 3 == 2:
            lead_scale *= 0.25

        dist = math.hypot(enemy.x - me.x, enemy.y - me.y)
        t = min(0.50, dist / config.PROJ_SPEED)
        pred_x = _clamp(
            enemy.x + self.est_vx * t * lead_scale,
            enemy.radius,
            config.ARENA_WIDTH - enemy.radius,
        )
        pred_y = _clamp(
            enemy.y + self.est_vy * t * lead_scale,
            enemy.radius,
            config.ARENA_HEIGHT - enemy.radius,
        )
        return math.atan2(pred_y - me.y, pred_x - me.x) + self.cached_aim_noise

    @abstractmethod
    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        """Compute the next tick's Action given the current arena state."""


class RusherBot(CombatBot):
    """Aggressive close-quarters brawler: high burst pressure traded for heavier dodging."""

    name = "rusher"

    def reset(self) -> None:
        super().reset()
        self.strafe_sign = 1.0 if self.rng.random() > 0.5 else -1.0
        self.next_flip_time = 1.5

    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        me = arena.player if fighter_id == "player" else arena.boss
        enemy = arena.boss if fighter_id == "player" else arena.player
        is_hard = self.difficulty == "hard"
        self._update_target_velocity(enemy, alpha_mult=1.05 if is_hard else 0.95)

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign
        wx, wy = _wall_avoidance(me, margin=75.0 if is_hard else 65.0)

        interval_mult = 1.55 if self.difficulty == "normal" else 1.0
        dash_mult = 0.72 if self.difficulty == "normal" else 1.0
        dodge_scale = 1.15 if is_hard else (0.65 if self.difficulty == "normal" else 0.95)

        ev_x, ev_y, ttc, max_ttc = self._poll_threat_perception(
            arena,
            me,
            sx,
            sy,
            base_ttc=0.38 if is_hard else 0.33,
            safety_pad=9.0 if is_hard else 8.0,
            jitter_mult=1.0 if is_hard else 1.25,
            interval_mult=interval_mult,
            dash_mult=dash_mult,
        )

        if (not is_hard or ttc >= max_ttc) and arena.elapsed_time >= self.next_flip_time:
            self.strafe_sign *= -1.0
            self.next_flip_time = arena.elapsed_time + self.rng.uniform(1.1, 2.0)
            sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign

        if dist > 135.0:
            mx, my = ux * 0.85 + sx * 0.45 + wx * 0.5, uy * 0.85 + sy * 0.45 + wy * 0.5
        elif dist < 80.0:
            mx, my = -ux * 0.35 + sx * 0.95 + wx * 0.5, -uy * 0.35 + sy * 0.95 + wy * 0.5
        else:
            mx, my = sx + wx * 0.5, sy + wy * 0.5

        dw = self.profile["dodge_weight"] * dodge_scale
        mb = self.profile["move_blend"]
        dash = False

        if ttc < max_ttc:
            if is_hard:
                mx = mx * 0.25 + ev_x * dw + wx * 0.35
                my = my * 0.25 + ev_y * dw + wy * 0.35
            else:
                mx = mx * (mb + 0.28) + ev_x * dw
                my = my * (mb + 0.28) + ev_y * dw
            dash_trigger = 0.14 if is_hard else self.profile["dash_ttc"]
            if ttc < dash_trigger and me.dash_cd <= 0.0 and self.cached_want_dash:
                mx, my = ux * 0.60 + ev_x * 0.80, uy * 0.60 + ev_y * 0.80
                dash = True
        elif dist > (245.0 if is_hard else 265.0) and me.dash_cd <= 0.0 and self.cached_want_dash:
            mx, my = ux, uy
            dash = True

        mx, my = _normalize(mx, my)
        spd = self.profile["speed_mult"]
        aim_lead = 0.92 if is_hard else 0.64
        aim = self._smart_aim(me, enemy, base_lead=aim_lead, elapsed=arena.elapsed_time)
        spread_range = (225.0 if is_hard else 195.0) + self.profile["spread_range_bonus"]
        use_spread = self.cached_can_fire and dist < spread_range and me.spread_cd <= 0.0
        return Action(
            move_x=mx * spd,
            move_y=my * spd,
            fire=self.cached_can_fire and not use_spread,
            dash=dash,
            spread=use_spread,
            aim_angle=aim,
        )


class SniperBot(CombatBot):
    """Disciplined mid-long marksman with sharp lead-aiming and clean perimeter orbiting."""

    name = "sniper"

    def reset(self) -> None:
        super().reset()
        self.strafe_sign = 1.0 if self.rng.random() > 0.5 else -1.0
        self.next_flip_time = 2.0

    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        me = arena.player if fighter_id == "player" else arena.boss
        enemy = arena.boss if fighter_id == "player" else arena.player
        is_hard = self.difficulty == "hard"
        is_easy = self.difficulty == "easy"
        self._update_target_velocity(enemy, alpha_mult=1.08 if is_hard else 1.35)

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign
        wx, wy = _wall_avoidance(me, margin=105.0 if is_hard else 115.0)

        ev_x, ev_y, ttc, max_ttc = self._poll_threat_perception(
            arena,
            me,
            sx,
            sy,
            base_ttc=0.47 if is_hard else (0.46 if not is_easy else 0.44),
            safety_pad=10.5 if is_hard else 11.0,
            jitter_mult=0.70 if not is_easy else 1.0,
        )

        # Avoid flipping strafe direction mid-dodge on Normal/Hard
        if (is_easy or ttc >= max_ttc) and arena.elapsed_time >= self.next_flip_time:
            self.strafe_sign *= -1.0
            self.next_flip_time = arena.elapsed_time + self.rng.uniform(1.6, 2.8)
            sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign

        if is_hard:
            radial = 0.48 if dist > 250.0 else (-0.42 if dist < 185.0 else 0.0)
            mx = ux * radial + sx * 1.15 + wx * 1.30
            my = uy * radial + sy * 1.15 + wy * 1.30
        else:
            min_range, max_range = (205.0, 275.0) if not is_easy else (260.0, 360.0)
            if dist < min_range:
                mx, my = -ux * 0.65 + sx * 0.85 + wx * 1.6, -uy * 0.65 + sy * 0.85 + wy * 1.6
            elif dist > max_range:
                mx, my = ux * 0.65 + sx * 0.80 + wx * 1.2, uy * 0.65 + sy * 0.80 + wy * 1.2
            else:
                mx, my = sx * 1.1 + wx * 1.5, sy * 1.1 + wy * 1.5

        dodge_mult = 1.32 if is_hard else (1.25 if not is_easy else 1.18)
        dw = self.profile["dodge_weight"] * dodge_mult
        mb = self.profile["move_blend"] * (1.0 if is_hard else 0.60)
        dash = False

        if ttc < max_ttc:
            mx = mx * mb + ev_x * dw + wx * 0.45
            my = my * mb + ev_y * dw + wy * 0.45
            if ttc < self.profile["dash_ttc"] and me.dash_cd <= 0.0 and self.cached_want_dash:
                dash = True
        elif is_easy and dist < 130.0 and me.dash_cd <= 0.0 and self.cached_want_dash:
            mx, my = -ux * 0.6 + sx * 0.8 + wx * 1.2, -uy * 0.6 + sy * 0.8 + wy * 1.2
            dash = True

        mx, my = _normalize(mx, my)
        spd = self.profile["speed_mult"]
        aim_lead = 0.98 if is_hard else 0.96
        aim = self._smart_aim(me, enemy, base_lead=aim_lead, elapsed=arena.elapsed_time)
        spread_range = (
            215.0 if is_hard else (215.0 if not is_easy else 155.0)
        ) + self.profile["spread_range_bonus"]
        use_spread = self.cached_can_fire and dist < spread_range and me.spread_cd <= 0.0
        return Action(
            move_x=mx * spd,
            move_y=my * spd,
            fire=self.cached_can_fire and not use_spread,
            dash=dash,
            spread=use_spread,
            aim_angle=aim,
        )


class DodgerBot(CombatBot):
    """High-mobility skirmisher that orbits fluidly and sidesteps colliding shots."""

    name = "dodger"

    def reset(self) -> None:
        super().reset()
        self.strafe_sign = 1.0 if self.rng.random() > 0.5 else -1.0
        self.next_flip_time = 1.5

    def decide(self, arena: CombatArena, fighter_id: str = "player") -> Action:
        me = arena.player if fighter_id == "player" else arena.boss
        enemy = arena.boss if fighter_id == "player" else arena.player
        self._update_target_velocity(enemy, alpha_mult=1.05 if self.difficulty == "hard" else 1.0)

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign
        wx, wy = _wall_avoidance(me, margin=100.0)

        ev_x, ev_y, ttc, max_ttc = self._poll_threat_perception(
            arena,
            me,
            sx,
            sy,
            base_ttc=0.46,
            safety_pad=10.0 if self.difficulty == "hard" else 11.0,
            jitter_mult=1.0 if self.difficulty == "hard" else 1.30,
        )

        if ttc >= max_ttc and arena.elapsed_time >= self.next_flip_time:
            self.strafe_sign *= -1.0
            self.next_flip_time = arena.elapsed_time + self.rng.uniform(1.2, 2.2)
            sx, sy = -uy * self.strafe_sign, ux * self.strafe_sign

        high_r = 215.0 if self.difficulty == "hard" else 250.0
        low_r = 140.0 if self.difficulty == "hard" else 155.0
        radial = 0.55 if dist > high_r else (-0.50 if dist < low_r else 0.0)
        mx = ux * radial + sx * 1.1 + wx * 1.30
        my = uy * radial + sy * 1.1 + wy * 1.30

        dw = self.profile["dodge_weight"] * 1.30
        mb = self.profile["move_blend"]
        dash = False
        if ttc < max_ttc:
            mx = mx * mb + ev_x * dw + wx * 0.45
            my = my * mb + ev_y * dw + wy * 0.45
            if ttc < self.profile["dash_ttc"] and me.dash_cd <= 0.0 and self.cached_want_dash:
                dash = True

        mx, my = _normalize(mx, my)
        spd = self.profile["speed_mult"]
        aim_lead = 0.92 if self.difficulty == "hard" else 0.62
        aim = self._smart_aim(me, enemy, base_lead=aim_lead, elapsed=arena.elapsed_time)
        spread_range = (195.0 if self.difficulty != "hard" else 190.0) + self.profile["spread_range_bonus"]
        use_spread = self.cached_can_fire and dist < spread_range and me.spread_cd <= 0.0
        return Action(
            move_x=mx * spd,
            move_y=my * spd,
            fire=self.cached_can_fire and not use_spread,
            dash=dash,
            spread=use_spread,
            aim_angle=aim,
        )


def create_training_bots(seed: int = 42, difficulty: str = "normal") -> list[CombatBot]:
    """Instantiate the full 3-archetype curriculum at the specified difficulty."""
    return [
        RusherBot(seed=seed, difficulty=difficulty),
        SniperBot(seed=seed + 1, difficulty=difficulty),
        DodgerBot(seed=seed + 2, difficulty=difficulty),
    ]