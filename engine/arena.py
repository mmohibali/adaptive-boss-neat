import math
from engine import config
from engine.entities import Action, ArenaEvent, Fighter, Projectile


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


SPAWN_PRESETS = (
    (0.24, 0.50, 0.76, 0.50),  # 0: Player Left, Boss Right
    (0.76, 0.50, 0.24, 0.50),  # 1: Player Right, Boss Left
    (0.24, 0.28, 0.76, 0.72),  # 2: Diagonal TL vs BR
    (0.76, 0.28, 0.24, 0.72),  # 3: Diagonal TR vs BL
)


class CombatArena:
    """Deterministic, headless 2D combat arena for AI training and live play."""

    def __init__(self, record_events: bool = False) -> None:
        self.width = config.ARENA_WIDTH
        self.height = config.ARENA_HEIGHT
        self.record_events = record_events
        self.reset()

    def reset(self, swap_sides: bool = False, spawn_index: int | None = None) -> None:
        """Reset arena to starting combat positions."""
        if spawn_index is not None:
            px_f, py_f, bx_f, by_f = SPAWN_PRESETS[spawn_index % len(SPAWN_PRESETS)]
        else:
            px_f, py_f, bx_f, by_f = SPAWN_PRESETS[1 if swap_sides else 0]

        px, py = self.width * px_f, self.height * py_f
        bx, by = self.width * bx_f, self.height * by_f

        self.player = Fighter(
            fighter_id="player",
            x=px,
            y=py,
            facing_angle=math.atan2(by - py, bx - px),
        )
        self.boss = Fighter(
            fighter_id="boss",
            x=bx,
            y=by,
            facing_angle=math.atan2(py - by, px - bx),
        )
        self._aim_est_vx: dict[str, float] = {"player": 0.0, "boss": 0.0}
        self._aim_est_vy: dict[str, float] = {"player": 0.0, "boss": 0.0}
        self.projectiles: list[Projectile] = []
        self.events: list[ArenaEvent] = []
        self.elapsed_time: float = 0.0
        self.tick_count: int = 0
        self.done: bool = False
        self.winner: str | None = None

    def _emit(self, kind: str, x: float, y: float, actor_id: str, value: float = 0.0) -> None:
        if self.record_events:
            self.events.append(ArenaEvent(kind=kind, x=x, y=y, actor_id=actor_id, value=value))

    def _is_near_wall(self, fighter: Fighter) -> bool:
        margin = fighter.radius + config.WALL_MARGIN
        return (
            fighter.x <= margin
            or fighter.x >= self.width - margin
            or fighter.y <= margin
            or fighter.y >= self.height - margin
        )

    def _auto_aim_angle(self, fighter: Fighter, enemy: Fighter) -> float:
        """EMA-smoothed predictive tracking so boss shots threaten strafing opponents."""
        evx, evy = enemy.vx, enemy.vy
        espd = math.hypot(evx, evy)
        if espd > config.FIGHTER_SPEED:
            scale = config.FIGHTER_SPEED / espd
            evx *= scale
            evy *= scale

        fid = fighter.fighter_id
        alpha = 0.16
        self._aim_est_vx[fid] += alpha * (evx - self._aim_est_vx[fid])
        self._aim_est_vy[fid] += alpha * (evy - self._aim_est_vy[fid])

        dist = math.hypot(enemy.x - fighter.x, enemy.y - fighter.y)
        t = min(0.50, dist / config.PROJ_SPEED)
        tx = _clamp(
            enemy.x + self._aim_est_vx[fid] * t * 0.78,
            enemy.radius,
            self.width - enemy.radius,
        )
        ty = _clamp(
            enemy.y + self._aim_est_vy[fid] * t * 0.78,
            enemy.radius,
            self.height - enemy.radius,
        )
        return math.atan2(ty - fighter.y, tx - fighter.x)

    def step(
        self,
        player_action: Action,
        boss_action: Action,
        dt: float = config.DT,
    ) -> list[ArenaEvent]:
        """Advance the entire arena by one fixed timestep."""
        if self.done:
            return []

        self.events.clear()
        self.elapsed_time += dt
        self.tick_count += 1

        self._update_fighter(self.player, self.boss, player_action, dt)
        self._update_fighter(self.boss, self.player, boss_action, dt)
        self._update_projectiles(dt)

        if self.player.is_alive:
            self.player.stats.survival_time = self.elapsed_time
        if self.boss.is_alive:
            self.boss.stats.survival_time = self.elapsed_time

        self._check_match_end()
        return list(self.events)

    def _update_fighter(
        self,
        fighter: Fighter,
        enemy: Fighter,
        action: Action,
        dt: float,
    ) -> None:
        if not fighter.is_alive:
            return

        fighter.fire_cd = max(0.0, fighter.fire_cd - dt)
        fighter.spread_cd = max(0.0, fighter.spread_cd - dt)
        fighter.dash_cd = max(0.0, fighter.dash_cd - dt)

        if action.aim_angle is not None:
            fighter.facing_angle = action.aim_angle
        else:
            fighter.facing_angle = self._auto_aim_angle(fighter, enemy)

        mx = _clamp(action.move_x, -1.0, 1.0)
        my = _clamp(action.move_y, -1.0, 1.0)
        mag = math.hypot(mx, my)
        if mag > 1.0:
            mx /= mag
            my /= mag

        if action.dash and fighter.dash_cd <= 0.0 and not fighter.is_dashing:
            if mag > 0.15:
                dx, dy = mx / mag, my / mag
            else:
                angle = fighter.facing_angle + (math.pi * 0.5)
                dx, dy = math.cos(angle), math.sin(angle)

            fighter.dash_dir_x = dx
            fighter.dash_dir_y = dy
            fighter.dash_timer = config.DASH_DURATION
            fighter.dash_cd = config.DASH_COOLDOWN
            fighter.stats.dashes_used += 1
            self._emit("dash", fighter.x, fighter.y, fighter.fighter_id, math.atan2(dy, dx))

        if fighter.is_dashing:
            desired_vx = fighter.dash_dir_x * config.DASH_SPEED
            desired_vy = fighter.dash_dir_y * config.DASH_SPEED
            fighter.dash_timer = max(0.0, fighter.dash_timer - dt)
        else:
            desired_vx = mx * config.FIGHTER_SPEED
            desired_vy = my * config.FIGHTER_SPEED

        prev_x, prev_y = fighter.x, fighter.y
        fighter.x = _clamp(fighter.x + desired_vx * dt, fighter.radius, self.width - fighter.radius)
        fighter.y = _clamp(fighter.y + desired_vy * dt, fighter.radius, self.height - fighter.radius)

        dx_moved = fighter.x - prev_x
        dy_moved = fighter.y - prev_y
        fighter.vx = dx_moved / dt if dt > 0.0 else 0.0
        fighter.vy = dy_moved / dt if dt > 0.0 else 0.0

        fighter.stats.x_travel += abs(dx_moved)
        fighter.stats.y_travel += abs(dy_moved)
        fighter.stats.distance_moved += math.hypot(dx_moved, dy_moved)

        if self._is_near_wall(fighter):
            fighter.stats.wall_hug_time += dt
        else:
            fighter.stats.center_time += dt

        if not fighter.is_dashing:
            if action.spread and fighter.spread_cd <= 0.0:
                self._fire_spread(fighter)
            elif action.fire and fighter.fire_cd <= 0.0:
                self._fire_primary(fighter)

    def _fire_primary(self, fighter: Fighter) -> None:
        angle = fighter.facing_angle
        spawn_dist = fighter.radius + config.PROJ_RADIUS + 2.0
        px = fighter.x + math.cos(angle) * spawn_dist
        py = fighter.y + math.sin(angle) * spawn_dist
        self.projectiles.append(
            Projectile(
                owner_id=fighter.fighter_id,
                x=px,
                y=py,
                vx=math.cos(angle) * config.PROJ_SPEED,
                vy=math.sin(angle) * config.PROJ_SPEED,
                radius=config.PROJ_RADIUS,
                damage=config.PROJ_DAMAGE,
                is_spread=False,
            )
        )
        fighter.fire_cd = config.FIRE_COOLDOWN
        fighter.stats.shots_fired += 1
        self._emit("fire", px, py, fighter.fighter_id, angle)

    def _fire_spread(self, fighter: Fighter) -> None:
        base_angle = fighter.facing_angle
        half_arc = config.SPREAD_ARC_RAD * 0.5
        step_angle = config.SPREAD_ARC_RAD / max(1, config.SPREAD_COUNT - 1)
        spawn_dist = fighter.radius + config.PROJ_RADIUS + 2.0

        for i in range(config.SPREAD_COUNT):
            angle = base_angle - half_arc + (i * step_angle)
            px = fighter.x + math.cos(angle) * spawn_dist
            py = fighter.y + math.sin(angle) * spawn_dist
            self.projectiles.append(
                Projectile(
                    owner_id=fighter.fighter_id,
                    x=px,
                    y=py,
                    vx=math.cos(angle) * config.SPREAD_PROJ_SPEED,
                    vy=math.sin(angle) * config.SPREAD_PROJ_SPEED,
                    radius=config.PROJ_RADIUS - 1.0,
                    damage=config.SPREAD_DAMAGE,
                    is_spread=True,
                )
            )

        fighter.spread_cd = config.SPREAD_COOLDOWN
        fighter.fire_cd = max(fighter.fire_cd, config.FIRE_COOLDOWN)
        fighter.stats.shots_fired += config.SPREAD_COUNT
        self._emit("spread", fighter.x, fighter.y, fighter.fighter_id, base_angle)

    def _update_projectiles(self, dt: float) -> None:
        surviving: list[Projectile] = []

        for proj in self.projectiles:
            proj.x += proj.vx * dt
            proj.y += proj.vy * dt

            if proj.x < -20 or proj.x > self.width + 20 or proj.y < -20 or proj.y > self.height + 20:
                continue

            target = self.boss if proj.owner_id == "player" else self.player
            attacker = self.player if proj.owner_id == "player" else self.boss

            dx = proj.x - target.x
            dy = proj.y - target.y
            dist_sq = dx * dx + dy * dy
            hit_radius = target.radius + proj.radius
            graze_radius = (target.radius * config.GRAZE_RADIUS_MULT) + proj.radius

            if dist_sq <= hit_radius * hit_radius:
                if target.is_dashing:
                    if not proj.grazed:
                        proj.grazed = True
                        if not self._is_near_wall(target):
                            target.stats.evasions += 1
                        self._emit("graze", target.x, target.y, target.fighter_id)
                    surviving.append(proj)
                else:
                    actual_damage = min(target.hp, proj.damage)
                    target.hp = max(0.0, target.hp - proj.damage)
                    attacker.stats.damage_dealt += actual_damage
                    attacker.stats.shots_hit += 1
                    target.stats.damage_taken += actual_damage
                    self._emit("hit", proj.x, proj.y, target.fighter_id, actual_damage)
                    if not target.is_alive:
                        self._emit("ko", target.x, target.y, target.fighter_id)
                continue

            if not proj.grazed and dist_sq <= graze_radius * graze_radius:
                proj.grazed = True
                if not self._is_near_wall(target):
                    target.stats.evasions += 1
                self._emit("graze", proj.x, proj.y, target.fighter_id)

            surviving.append(proj)

        self.projectiles = surviving

    def _check_match_end(self) -> None:
        if not self.player.is_alive and not self.boss.is_alive:
            self.done = True
            self.winner = "draw"
        elif not self.player.is_alive:
            self.done = True
            self.winner = "boss"
        elif not self.boss.is_alive:
            self.done = True
            self.winner = "player"
        elif self.elapsed_time >= config.MAX_MATCH_DURATION:
            self.done = True
            if self.boss.hp > self.player.hp:
                self.winner = "boss"
            elif self.player.hp > self.boss.hp:
                self.winner = "player"
            else:
                self.winner = "draw"

    def get_sensors(self, fighter_id: str = "boss") -> list[float]:
        """Extract 16 action-aligned normalized combat sensors in [-1, 1].

        0-1: Enemy unit direction (dir_x, dir_y)
        2:   Enemy distance (-1 = point blank, +1 = far)
        3-4: Enemy velocity (vx, vy)
        5-7: #1 imminent threat perpendicular dodge vector (dx, dy) & urgency [0, 1]
        8-10:#2 imminent threat perpendicular dodge vector (dx, dy) & urgency [0, 1]
        11-12: Arena wall position (norm_x, norm_y)
        13:  Dash readiness [0, 1]
        14:  Spread readiness [0, 1]
        15:  Own HP ratio [0, 1]
        """
        me = self.boss if fighter_id == "boss" else self.player
        enemy = self.player if fighter_id == "boss" else self.boss

        dx = enemy.x - me.x
        dy = enemy.y - me.y
        dist = max(1e-5, math.hypot(dx, dy))
        dir_x = dx / dist
        dir_y = dy / dist
        norm_dist = _clamp(dist / 500.0, 0.0, 1.0) * 2.0 - 1.0
        evx = _clamp(enemy.vx / config.FIGHTER_SPEED, -1.0, 1.0)
        evy = _clamp(enemy.vy / config.FIGHTER_SPEED, -1.0, 1.0)

        # Extract top 2 colliding incoming bullets with perpendicular escape vectors
        max_ttc = 0.65
        cx, cy = self.width * 0.5, self.height * 0.5
        threats: list[tuple[float, float, float, float]] = []

        for p in self.projectiles:
            if p.owner_id == me.fighter_id:
                continue
            v_sq = p.vx * p.vx + p.vy * p.vy
            if v_sq < 1e-5:
                continue

            rx = me.x - p.x
            ry = me.y - p.y
            ttc = (rx * p.vx + ry * p.vy) / v_sq
            if ttc <= 0.0 or ttc >= max_ttc:
                continue

            close_x = p.x + p.vx * ttc
            close_y = p.y + p.vy * ttc
            off_x = me.x - close_x
            off_y = me.y - close_y
            miss_dist = math.hypot(off_x, off_y)
            if miss_dist > me.radius + p.radius + 34.0:
                continue

            if miss_dist > 4.0:
                ex, ey = off_x / miss_dist, off_y / miss_dist
            else:
                spd = math.sqrt(v_sq)
                px1, py1 = -p.vy / spd, p.vx / spd
                px2, py2 = p.vy / spd, -p.vx / spd
                d1 = (me.x + px1 * 60.0 - cx) ** 2 + (me.y + py1 * 60.0 - cy) ** 2
                d2 = (me.x + px2 * 60.0 - cx) ** 2 + (me.y + py2 * 60.0 - cy) ** 2
                ex, ey = (px1, py1) if d1 <= d2 else (px2, py2)

            urgency = _clamp(1.0 - (ttc / max_ttc), 0.0, 1.0)
            threats.append((ttc, ex, ey, urgency))

        threats.sort(key=lambda item: item[0])
        threat_features: list[float] = []
        for i in range(2):
            if i < len(threats):
                _, ex, ey, urg = threats[i]
                threat_features.extend([ex, ey, urg])
            else:
                threat_features.extend([0.0, 0.0, 0.0])

        norm_x = (me.x / self.width) * 2.0 - 1.0
        norm_y = (me.y / self.height) * 2.0 - 1.0
        dash_ready = 1.0 - (me.dash_cd / config.DASH_COOLDOWN)
        spread_ready = 1.0 - (me.spread_cd / config.SPREAD_COOLDOWN)
        hp_ratio = me.hp / me.max_hp

        return [
            dir_x,
            dir_y,
            norm_dist,
            evx,
            evy,
            *threat_features,
            norm_x,
            norm_y,
            _clamp(dash_ready, 0.0, 1.0),
            _clamp(spread_ready, 0.0, 1.0),
            _clamp(hp_ratio, 0.0, 1.0),
        ]