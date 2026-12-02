from dataclasses import dataclass, field
from typing import Sequence
from engine import config


@dataclass
class Action:
    """Control inputs for a single fighter on a single simulation tick."""
    move_x: float = 0.0           # -1.0 (left) to 1.0 (right)
    move_y: float = 0.0           # -1.0 (up) to 1.0 (down)
    fire: bool = False            # Primary single shot
    dash: bool = False            # High-speed invulnerable dash
    spread: bool = False          # 5-projectile spread burst
    aim_angle: float | None = None  # None = auto-aim at opponent (used by AI)

    @classmethod
    def from_network_output(cls, outputs: Sequence[float]) -> "Action":
        """Convert 5 raw neural-network outputs ([-1, 1]) into a game Action."""
        return cls(
            move_x=float(outputs[0]),
            move_y=float(outputs[1]),
            fire=outputs[2] > 0.2,
            dash=outputs[3] > 0.5,
            spread=outputs[4] > 0.5,
            aim_angle=None,
        )


@dataclass
class CombatStats:
    """Per-fighter combat telemetry used for NEAT fitness evaluation."""
    damage_dealt: float = 0.0
    damage_taken: float = 0.0
    shots_fired: int = 0
    shots_hit: int = 0
    evasions: int = 0             # Near-misses + bullets dodged via dash i-frames
    dashes_used: int = 0
    survival_time: float = 0.0
    distance_moved: float = 0.0
    wall_hug_time: float = 0.0


@dataclass
class Fighter:
    """Represents either the Player/Bot or the NEAT Boss."""
    fighter_id: str               # "player" or "boss"
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    facing_angle: float = 0.0
    radius: float = config.FIGHTER_RADIUS
    hp: float = config.FIGHTER_MAX_HP
    max_hp: float = config.FIGHTER_MAX_HP

    # Cooldown timers (seconds remaining; 0.0 = ready)
    fire_cd: float = 0.0
    spread_cd: float = 0.0
    dash_cd: float = 0.0

    # Active dash state
    dash_timer: float = 0.0
    dash_dir_x: float = 0.0
    dash_dir_y: float = 0.0

    stats: CombatStats = field(default_factory=CombatStats)

    @property
    def is_dashing(self) -> bool:
        return self.dash_timer > 0.0

    @property
    def is_alive(self) -> bool:
        return self.hp > 0.0


@dataclass
class Projectile:
    """A moving projectile fired by either fighter."""
    owner_id: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float = config.PROJ_RADIUS
    damage: float = config.PROJ_DAMAGE
    is_spread: bool = False
    grazed: bool = False          # Prevents one bullet from counting as multiple evasions


@dataclass
class ArenaEvent:
    """Lightweight event emitted by the engine for visual/audio effects."""
    kind: str                     # "fire", "spread", "dash", "hit", "graze", "ko"
    x: float
    y: float
    actor_id: str
    value: float = 0.0            # Optional metadata (e.g., damage or angle)