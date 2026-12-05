# Simulation timing
FPS = 60
DT = 1.0 / FPS
MAX_MATCH_DURATION = 45.0

# Arena dimensions (pixels)
ARENA_WIDTH = 800.0
ARENA_HEIGHT = 600.0
WALL_MARGIN = 36.0  # Perimeter strip counted as wall-hugging

# Fighter properties
FIGHTER_RADIUS = 18.0
FIGHTER_MAX_HP = 100.0
FIGHTER_SPEED = 240.0

# Dash mechanics (includes invulnerability frames)
DASH_SPEED = 760.0
DASH_DURATION = 0.18
DASH_COOLDOWN = 2.0

# Primary weapon
FIRE_COOLDOWN = 0.32
PROJ_SPEED = 520.0
PROJ_RADIUS = 6.0
PROJ_DAMAGE = 10.0

# Spread burst (5-bullet fan)
SPREAD_COOLDOWN = 2.6
SPREAD_COUNT = 5
SPREAD_ARC_RAD = 0.70
SPREAD_PROJ_SPEED = 430.0
SPREAD_DAMAGE = 7.0

# Evasion / Graze detection
GRAZE_RADIUS_MULT = 2.1

# Neural network I/O dimensions
NUM_SENSORS = 16
NUM_ACTIONS = 5