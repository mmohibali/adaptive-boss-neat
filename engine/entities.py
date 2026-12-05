from dataclasses import dataclass, field
from typing import Sequence
from engine import config


@dataclass
class Action:
    """Control inputs for a single fighter on a single simulation tick."""
    move_x: float = 0.0
    move_y: float = 0.0
    fire: bool = False
    dash: bool = False
    spread: bool = False
    aim_angle: float | None = None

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
    evasions: int = 0
    dashes_used: int = 0
    survival_time: float = 0.0
    distance_moved: float = 0.0
    x_travel: float = 0.0
    y_travel: float = 0.0
    wall_hug_time: float = 0.0
    center_time: float = 0.0


@dataclass
class Fighter:
    """Represents either the Player/Bot or the NEAT Boss."""
    fighter_id: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    facing_angle: float = 0.0
    radius: float = config.FIGHTER_RADIUS
    hp: float = config.FIGHTER_MAX_HP
    max_hp: float = config.FIGHTER_MAX_HP

    fire_cd: float = 0.0
    spread_cd: float = 0.0
    dash_cd: float = 0.0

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
    grazed: bool = False


@dataclass
class ArenaEvent:
    """Lightweight event emitted by the engine for visual/audio effects."""
    kind: str
    x: float
    y: float
    actor_id: str
    value: float = 0.0