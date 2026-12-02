# Simulation timing
FPS = 60
DT = 1.0 / FPS
MAX_MATCH_DURATION = 45.0  # Seconds before a match ends in a timeout

# Arena dimensions (pixels)
ARENA_WIDTH = 800.0
ARENA_HEIGHT = 600.0
WALL_MARGIN = 24.0  # Distance from wall counted as "corner hugging"

# Fighter properties
FIGHTER_RADIUS = 18.0
FIGHTER_MAX_HP = 100.0
FIGHTER_SPEED = 240.0  # Pixels per second

# Dash mechanics (includes invulnerability frames)
DASH_SPEED = 760.0
DASH_DURATION = 0.18   # Seconds of high-speed movement + i-frames
DASH_COOLDOWN = 2.0    # Seconds between dashes

# Primary weapon (fast, aimed shot)
FIRE_COOLDOWN = 0.32
PROJ_SPEED = 520.0
PROJ_RADIUS = 6.0
PROJ_DAMAGE = 10.0

# Spread burst (5-bullet fan, rewards close/mid-range pressure)
SPREAD_COOLDOWN = 2.6
SPREAD_COUNT = 5
SPREAD_ARC_RAD = 0.70  # Total fan angle (~40 degrees)
SPREAD_PROJ_SPEED = 430.0
SPREAD_DAMAGE = 7.0

# Evasion / Graze detection (used for NEAT fitness + UI sparks)
GRAZE_RADIUS_MULT = 2.1  # Passing within 2.1x fighter radius without a hit

# Neural network I/O dimensions
NUM_SENSORS = 16
NUM_ACTIONS = 5