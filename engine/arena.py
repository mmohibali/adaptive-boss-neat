import math
from engine import config
from engine.entities import Action, ArenaEvent, Fighter, Projectile


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class CombatArena:
    """Deterministic, headless 2D combat arena for AI training and live play."""

    def __init__(self, record_events: bool = False) -> None:
        self.width = config.ARENA_WIDTH
        self.height = config.ARENA_HEIGHT
        self.record_events = record_events
        self.reset()

    def reset(self, swap_sides: bool = False) -> None:
        """Reset arena to starting combat positions (optionally mirroring spawn sides)."""
        mid_y = self.height * 0.5
        p_x = self.width * (0.78 if swap_sides else 0.22)
        b_x = self.width * (0.22 if swap_sides else 0.78)
        p_ang = math.pi if swap_sides else 0.0
        b_ang = 0.0 if swap_sides else math.pi

        self.player = Fighter(
            fighter_id="player",
            x=p_x,
            y=mid_y,
            facing_angle=p_ang,
        )
        self.boss = Fighter(
            fighter_id="boss",
            x=b_x,
            y=mid_y,
            facing_angle=b_ang,
        )
        self.projectiles: list[Projectile] = []
        self.events: list[ArenaEvent] = []
        self.elapsed_time: float = 0.0
        self.tick_count: int = 0
        self.done: bool = False
        self.winner: str | None = None

    def _emit(self, kind: str, x: float, y: float, actor_id: str, value: float = 0.0) -> None:
        if self.record_events:
            self.events.append(ArenaEvent(kind=kind, x=x, y=y, actor_id=actor_id, value=value))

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

        # 1. Update both fighters
        self._update_fighter(self.player, self.boss, player_action, dt)
        self._update_fighter(self.boss, self.player, boss_action, dt)

        # 2. Update projectiles, collisions, and graze/evasion checks
        self._update_projectiles(dt)

        # 3. Track survival time while alive
        if self.player.is_alive:
            self.player.stats.survival_time = self.elapsed_time
        if self.boss.is_alive:
            self.boss.stats.survival_time = self.elapsed_time

        # 4. Check win / timeout conditions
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

        # Tick down cooldowns
        fighter.fire_cd = max(0.0, fighter.fire_cd - dt)
        fighter.spread_cd = max(0.0, fighter.spread_cd - dt)
        fighter.dash_cd = max(0.0, fighter.dash_cd - dt)

        # Update facing / aim angle
        if action.aim_angle is not None:
            fighter.facing_angle = action.aim_angle
        else:
            fighter.facing_angle = math.atan2(enemy.y - fighter.y, enemy.x - fighter.x)

        # Normalize movement vector so diagonal speed is not faster
        mx = _clamp(action.move_x, -1.0, 1.0)
        my = _clamp(action.move_y, -1.0, 1.0)
        mag = math.hypot(mx, my)
        if mag > 1.0:
            mx /= mag
            my /= mag

        # Trigger dash if requested and ready
        if action.dash and fighter.dash_cd <= 0.0 and not fighter.is_dashing:
            if mag > 0.15:
                dx, dy = mx / mag, my / mag
            else:
                # If stationary, dash perpendicular to enemy for evasive strafing
                angle = fighter.facing_angle + (math.pi * 0.5)
                dx, dy = math.cos(angle), math.sin(angle)

            fighter.dash_dir_x = dx
            fighter.dash_dir_y = dy
            fighter.dash_timer = config.DASH_DURATION
            fighter.dash_cd = config.DASH_COOLDOWN
            fighter.stats.dashes_used += 1
            self._emit("dash", fighter.x, fighter.y, fighter.fighter_id, math.atan2(dy, dx))

        # Apply velocity (dash overrides normal movement)
        if fighter.is_dashing:
            fighter.vx = fighter.dash_dir_x * config.DASH_SPEED
            fighter.vy = fighter.dash_dir_y * config.DASH_SPEED
            fighter.dash_timer = max(0.0, fighter.dash_timer - dt)
        else:
            fighter.vx = mx * config.FIGHTER_SPEED
            fighter.vy = my * config.FIGHTER_SPEED

        prev_x, prev_y = fighter.x, fighter.y
        fighter.x = _clamp(fighter.x + fighter.vx * dt, fighter.radius, self.width - fighter.radius)
        fighter.y = _clamp(fighter.y + fighter.vy * dt, fighter.radius, self.height - fighter.radius)
        fighter.stats.distance_moved += math.hypot(fighter.x - prev_x, fighter.y - prev_y)

        # Track wall-hugging so fitness can discourage corner camping
        near_x = fighter.x <= fighter.radius + config.WALL_MARGIN or fighter.x >= self.width - fighter.radius - config.WALL_MARGIN
        near_y = fighter.y <= fighter.radius + config.WALL_MARGIN or fighter.y >= self.height - fighter.radius - config.WALL_MARGIN
        if near_x or near_y:
            fighter.stats.wall_hug_time += dt

        # Weapons (fighters cannot shoot mid-dash)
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

            # Discard bullets that leave the arena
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
                    # Dashed cleanly through the bullet with i-frames!
                    if not proj.grazed:
                        proj.grazed = True
                        target.stats.evasions += 1
                        self._emit("graze", target.x, target.y, target.fighter_id)
                    surviving.append(proj)
                else:
                    # Direct hit
                    actual_damage = min(target.hp, proj.damage)
                    target.hp = max(0.0, target.hp - proj.damage)
                    attacker.stats.damage_dealt += actual_damage
                    attacker.stats.shots_hit += 1
                    target.stats.damage_taken += actual_damage
                    self._emit("hit", proj.x, proj.y, target.fighter_id, actual_damage)
                    if not target.is_alive:
                        self._emit("ko", target.x, target.y, target.fighter_id)
                continue

            # Near-miss / graze reward (counted once per bullet)
            if not proj.grazed and dist_sq <= graze_radius * graze_radius:
                proj.grazed = True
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
        """Extract 16 normalized sensor values for the specified fighter's neural net."""
        me = self.boss if fighter_id == "boss" else self.player
        enemy = self.player if fighter_id == "boss" else self.boss

        # 1. Enemy relative position & velocity
        rel_ex = (enemy.x - me.x) / self.width
        rel_ey = (enemy.y - me.y) / self.height
        evx = _clamp(enemy.vx / config.DASH_SPEED, -1.0, 1.0)
        evy = _clamp(enemy.vy / config.DASH_SPEED, -1.0, 1.0)

        # 2. Two nearest incoming enemy projectiles
        enemy_projs = [p for p in self.projectiles if p.owner_id != me.fighter_id]
        enemy_projs.sort(key=lambda p: (p.x - me.x) ** 2 + (p.y - me.y) ** 2)

        proj_features: list[float] = []
        for i in range(2):
            if i < len(enemy_projs):
                p = enemy_projs[i]
                proj_features.extend([
                    (p.x - me.x) / self.width,
                    (p.y - me.y) / self.height,
                    _clamp(p.vx / config.PROJ_SPEED, -1.0, 1.0),
                    _clamp(p.vy / config.PROJ_SPEED, -1.0, 1.0),
                ])
            else:
                # Pad with "far away & stationary" so network doesn't confuse empty with a hit
                proj_features.extend([1.0, 1.0, 0.0, 0.0])

        # 3. Own arena position (encodes proximity to all 4 walls in [-1, 1])
        norm_x = (me.x / self.width) * 2.0 - 1.0
        norm_y = (me.y / self.height) * 2.0 - 1.0

        # 4. Dash readiness & HP ratio ([0, 1])
        dash_ready = 1.0 - (me.dash_cd / config.DASH_COOLDOWN)
        hp_ratio = me.hp / me.max_hp

        return [
            rel_ex,
            rel_ey,
            evx,
            evy,
            *proj_features,
            norm_x,
            norm_y,
            _clamp(dash_ready, 0.0, 1.0),
            _clamp(hp_ratio, 0.0, 1.0),
        ]