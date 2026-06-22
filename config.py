"""
Configuration file for GP Car Racing Project.

All adjustable parameters are defined here for easy tuning.
This follows the approach from Ebner & Tiede's paper on evolving
driving controllers using Genetic Programming.
"""

# =============================================================================
# WINDOW / DISPLAY SETTINGS
# =============================================================================
WINDOW_WIDTH = 900      # Pygame window width in pixels
WINDOW_HEIGHT = 700     # Pygame window height in pixels
FPS = 60                # Frames per second for visualization

# =============================================================================
# CAR PHYSICS SETTINGS
# =============================================================================
CAR_MAX_SPEED = 8.0         # Maximum velocity (pixels per frame)
CAR_ACCELERATION = 0.3      # Acceleration rate when throttle = 1
CAR_BRAKE_POWER = 0.5       # Deceleration rate when throttle = -1
CAR_FRICTION = 0.98         # Velocity multiplier each frame (drag)
CAR_TURN_RATE = 4.0         # Maximum turn rate in degrees per frame
CAR_WIDTH = 20              # Car width in pixels (for drawing)
CAR_LENGTH = 35             # Car length in pixels (for drawing)

# =============================================================================
# SENSOR SETTINGS
# Based on Ebner & Tiede paper: sensors arranged in a half-circle
# =============================================================================
NUM_SENSORS = 9             # Number of distance sensors

# Sensor angles in degrees (0 = forward, negative = left, positive = right)
# These create a "fan" of sensors in front of the car
SENSOR_ANGLES = [-90, -60, -45, -30, 0, 30, 45, 60, 90]

MAX_SENSOR_DISTANCE = 120   # Maximum detection distance in pixels
SENSOR_STEP = 8             # Ray marching step size (smaller = more accurate but slower)

# =============================================================================
# GENETIC PROGRAMMING SETTINGS
# Following standard GP parameters from Koza and the Ebner & Tiede paper
# =============================================================================
POPULATION_SIZE = 100       # Number of individuals in population
NUM_GENERATIONS = 50        # Number of generations to evolve

# Tree generation parameters
MIN_TREE_DEPTH = 2          # Minimum initial tree depth
MAX_TREE_DEPTH = 6          # Maximum initial tree depth
MAX_TREE_DEPTH_EVOLUTION = 17  # Maximum depth allowed during evolution

# Selection parameters
TOURNAMENT_SIZE = 7         # Tournament selection size (from paper)
ELITISM = 3                 # Number of best individuals to preserve each generation

# Genetic operator probabilities
CROSSOVER_PROB = 0.7        # Probability of applying crossover
MUTATION_PROB = 0.3         # Probability of applying mutation

# Node selection probabilities for crossover/mutation points
INTERNAL_NODE_PROB = 0.9    # Probability of selecting internal (function) node
TERMINAL_NODE_PROB = 0.1    # Probability of selecting terminal (leaf) node

# =============================================================================
# SIMULATION SETTINGS
# =============================================================================
MAX_STEPS_PER_EVALUATION = 500   # Maximum simulation steps before timeout
STUCK_TIMEOUT = 50               # Kill car if no progress for this many steps

# Which tracks to use for training (average fitness across all)
# Using multiple tracks prevents overfitting (key insight from paper)
TRACKS_TO_USE = ["oval", "left_turn", "right_turn", "chicane", "complex"]

# =============================================================================
# FITNESS FUNCTION WEIGHTS
# These control how different aspects contribute to fitness
# =============================================================================
FITNESS_PROGRESS_WEIGHT = 1000      # Points for track progress (0-1 -> 0-1000)
FITNESS_LAP_BONUS = 10000           # Bonus points per completed lap
FITNESS_SPEED_WEIGHT = 50           # Multiplier for average speed bonus
FITNESS_LAP_TIME_BONUS = 1000       # Bonus for fast lap completion

# =============================================================================
# EPHEMERAL RANDOM CONSTANT (ERC) SETTINGS
# ERCs are random constants generated once and used in GP trees
# =============================================================================
ERC_MIN = -1.5              # Minimum ERC value
ERC_MAX = 1.5               # Maximum ERC value

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================
# Colors (RGB tuples)
COLOR_BACKGROUND = (34, 139, 34)    # Grass green
COLOR_TRACK = (80, 80, 80)          # Dark gray track
COLOR_TRACK_BORDER = (255, 255, 255) # White borders
COLOR_CAR_ALIVE = (0, 100, 255)     # Blue car
COLOR_CAR_BEST = (255, 215, 0)      # Gold for best car
COLOR_CAR_DEAD = (150, 150, 150)    # Gray for crashed cars
COLOR_SENSOR = (255, 0, 0)          # Red sensor lines
COLOR_CHECKPOINT = (0, 255, 0)      # Green checkpoints
COLOR_TEXT = (255, 255, 255)        # White text

# =============================================================================
# DEBUG / LOGGING
# =============================================================================
VERBOSE = True              # Print generation statistics
SAVE_BEST = True            # Save best individual each generation
LOG_INTERVAL = 1            # Print stats every N generations
