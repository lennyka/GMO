# GP Car Racing - Documentation

A Genetic Programming project to evolve car controllers for autonomous racing.
Based on Ebner & Tiede's paper "Evolving Driving Controllers using Genetic Programming".

## Table of Contents

1. [Project Overview](#project-overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Project Structure](#project-structure)
5. [How It Works](#how-it-works)
6. [Multi-Objective Optimization (NSGA-II)](#multi-objective-optimization-nsga-ii)
7. [Configuration](#configuration)
8. [Command Line Options](#command-line-options)
9. [Results and Plotting](#results-and-plotting)
10. [Extending the Project](#extending-the-project)

---

## Project Overview

This project uses **Genetic Programming (GP)** to evolve controllers for simulated racing cars.

### Single-Objective Mode (`main.py`)
Each car has two GP expression trees:
1. **Steering Tree**: Outputs steering command (-1 to +1)
2. **Throttle Tree**: Outputs throttle/brake command (-1 to +1)

### Multi-Objective Mode (`main_mo.py`)
Each car has three GP expression trees:
1. **Steering Tree**: Outputs steering command (-1 to +1)
2. **Throttle Tree**: Outputs throttle command (0 to +1)
3. **Brake Tree**: Outputs brake command (0 to +1)

The inputs to these trees are:
- **9 distance sensors** (S0-S8): Measure distance to track boundaries
- **Speed sensor**: Current car velocity (normalized)

The GP algorithm evolves these trees over multiple generations, selecting and breeding the best performers.

---

## Installation

### Requirements

- Python 3.8+
- pip

### Setup

```bash
# Navigate to project directory
cd car_project

# Install dependencies
pip install -r requirements.txt
```

Dependencies:
- `numpy` - Numerical operations
- `pygame` - Real-time visualization
- `matplotlib` - Plotting results
- `Pillow` - Image handling
- `deap` - NSGA-II implementation used by `main_mo.py --deap` and `--compare`

---

## Quick Start

### Basic Training Run

```bash
# Run with default settings (100 population, 50 generations, all 5 tracks)
python main.py
```

### Quick Test Run

```bash
# Smaller population, fewer generations, single track
python main.py --pop 20 --gen 10 --tracks oval
```

### Training with Visualization

```bash
# Watch the cars race during training
python main.py --pop 50 --gen 20 --viz
```

### Replay Best Individual

```bash
# After training, replay the best car
python main.py --pop 50 --gen 20 --replay
```

### Load and Replay Saved Individual

```bash
# Load a previously saved individual
python main.py --load best_individual.pkl --replay
```

### Generate Plots from Results

```bash
# Plot results from a training run
python main.py --plot results/run_20231215_143022
```

### Run the Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite checks Pareto dominance, non-dominated sorting and crowding distance on hand-computed points, and runs a 2-generation headless smoke test of `main_mo.py` (a few seconds).

---

## Project Structure

```
car_project/
├── main.py                 # Single-objective entry point
├── main_mo.py              # Multi-objective entry point (NSGA-II)
├── config.py               # All configuration parameters
├── requirements.txt        # Python dependencies
├── README.md               # This documentation
│
├── gp/                     # Single-objective GP module
│   ├── __init__.py
│   ├── primitives.py       # GP functions (add, mul, div) and terminals (sensors)
│   ├── tree.py             # Tree representation and genetic operators
│   ├── individual.py       # Individual (2 trees: steering + throttle)
│   └── evolution.py        # Main evolution loop, logging
│
├── gp_mo/                  # Multi-objective GP module (NSGA-II)
│   ├── __init__.py
│   ├── mo_individual.py    # Individual (3 trees: steering + throttle + brake)
│   ├── nsga2.py            # NSGA-II implementation from scratch
│   └── nsga2_deap.py       # Alternative NSGA-II using DEAP library
│
├── simulation/             # Car physics and track simulation
│   ├── __init__.py
│   ├── track.py            # Track generation and geometry
│   ├── car.py              # Car physics, sensors, collision
│   └── simulator.py        # Fitness evaluation
│
├── visualization/          # Pygame visualization and plotting
│   ├── __init__.py
│   ├── renderer.py         # Basic rendering utilities
│   ├── trainer_viz.py      # Live training visualization
│   ├── pareto_viz.py       # Pareto front plots (multi-objective)
│   └── plots.py            # Matplotlib plot generation
│
└── results/                # Saved results (created automatically)
    └── run_YYYYMMDD_HHMMSS/
        ├── fitness_history.csv
        ├── run_config.json
        └── *.png (plots)
```

---

## How It Works

### 1. Initialization

The algorithm creates an initial population using **Ramped Half-and-Half**:
- Half the trees are created with "full" method (all branches same depth)
- Half with "grow" method (variable depth)
- Tree depths range from 2 to 6

### 2. Evaluation

Each individual is evaluated on **all configured tracks**:

1. Car starts at track's start position
2. For up to 500 timesteps:
   - Read sensor data (9 distance sensors + speed)
   - Steering tree evaluates sensor data → steering command
   - Throttle tree evaluates sensor data → throttle command
   - Car physics updates position
   - Check for collision with track boundary
3. Calculate fitness based on:
   - **Progress** (PRIMARY): How far around the track (0-1000 points)
   - **Survival**: Bonus for staying alive longer (up to 200 points)
   - **Laps**: Big bonus for completing full laps (10000 per lap)
   - **Speed/Time**: Only rewarded AFTER completing a lap
   - **Stuck Penalty**: Light penalty for truly stuck cars

Fitness is **averaged across all tracks** to prevent overfitting.

**Fitness Philosophy**: Distance is prioritized over speed. Cars are rewarded for survival and progress first. Speed bonuses are only given after proving ability to complete a lap (prevents "go fast and crash" strategies).

### 3. Selection

**Tournament Selection** (size 7 by default):
- Randomly pick 7 individuals
- Select the one with highest fitness
- Repeat for each parent needed

### 4. Reproduction

**Crossover** (70% probability):
- Select random subtree from each parent
- Swap subtrees to create children

**Mutation** (30% probability):
- Select random node in tree
- Replace with new random subtree

### 5. Elitism

Top 3 individuals survive unchanged to next generation.

### 6. Repeat

Continue for configured number of generations.

---

## Multi-Objective Optimization (NSGA-II)

The `gp_mo/` module implements **NSGA-II** (Non-dominated Sorting Genetic Algorithm II) for multi-objective optimization.

### Three Objectives

Instead of a single fitness score, each individual is evaluated on **3 objectives** (all maximized):

| Objective | Description |
|-----------|-------------|
| **Progress** | Average track progress across all tracks (0.0 to 1.0+) |
| **Speed** | Average speed while alive |
| **-TreeSize** | Negative total tree size (promotes simpler solutions) |

### Three GP Trees

Multi-objective individuals have **3 separate GP trees**:

1. **Steering Tree**: Controls left/right steering (-1 to +1)
2. **Throttle Tree**: Controls acceleration (clamped to 0 to +1)
3. **Brake Tree**: Controls braking (clamped to 0 to +1)

All trees receive the same inputs: 9 distance sensors + speed sensor.

### NSGA-II Algorithm

NSGA-II uses **Pareto dominance** instead of single fitness values:

1. **Non-dominated Sorting**: Individuals are ranked into fronts
   - Front 0: No individual dominates them (Pareto-optimal)
   - Front 1: Only dominated by Front 0 individuals
   - And so on...

2. **Crowding Distance**: Within each front, individuals are scored by how "spread out" they are in objective space. Higher crowding distance = more unique trade-off.

3. **Selection**: Tournament selection using (rank, crowding distance) comparison. Lower rank wins; ties broken by higher crowding distance.

4. **Implicit Elitism**: Parents (N) + Offspring (N) are combined (2N), then the best N are selected. This preserves good solutions automatically.

### Running Multi-Objective Evolution

```bash
# Basic run with the from-scratch NSGA-II (pop 50, gen 20, tracks oval + chicane)
python main_mo.py

# Specify population and generations
python main_mo.py --pop 100 --gen 50

# Use specific tracks
python main_mo.py --tracks oval chicane complex

# Use the DEAP implementation of NSGA-II instead
python main_mo.py --pop 50 --gen 20 --deap

# Run both implementations with the same settings and compare them
python main_mo.py --pop 30 --gen 10 --compare

# Enable visualization
python main_mo.py --pop 50 --gen 30 --viz

# Plot the Pareto front of a finished run
python main_mo.py --plot results/nsga2_20260623_120000

# Replay a solution from a finished run (0 = highest progress)
python main_mo.py --replay results/nsga2_20260623_120000 --solution 0
```

### Command Line Options for `main_mo.py`

| Option | Description |
|--------|-------------|
| `--pop N` | Population size (default: 50) |
| `--gen N` | Number of generations (default: 20) |
| `--tracks T [T ...]` | Tracks to use: oval, left_turn, right_turn, chicane, complex (default: oval chicane) |
| `--deap` | Use the DEAP NSGA-II implementation instead of the from-scratch one (needs `deap`) |
| `--compare` | Run both implementations with the same settings and print a comparison of their Pareto fronts |
| `--no-log` | Disable results logging |
| `--viz` | Enable live visualization during training |
| `--plot DIR` | Plot the Pareto front (2D and 3D) from a results directory, then exit |
| `--replay DIR` | Replay a Pareto solution from a results directory on the oval and chicane tracks, then exit |
| `--solution N` | Index of the solution to replay, with solutions sorted by progress (default: 0 = best progress) |

### Output

Each run creates a timestamped directory, `results/nsga2_YYYYMMDD_HHMMSS/` (or `results/nsga2_deap_YYYYMMDD_HHMMSS/` with `--deap`), containing:
- `nsga2_history.csv` / `nsga2_deap_history.csv`: per-generation statistics
- `pareto_front.pkl`: the final Pareto front, used by `--plot` and `--replay`
- `pareto_solutions.csv`: objectives of every Pareto solution
Run `--plot DIR` afterwards to add `pareto_front_2d.png` and `pareto_front_3d.png` to the same directory.

### Example Pareto Front Trade-offs

```
Individual 1: Progress=0.95, Speed=3.2, TreeSize=45  (fast but complex)
Individual 2: Progress=0.92, Speed=2.8, TreeSize=25  (balanced)
Individual 3: Progress=0.85, Speed=2.5, TreeSize=12  (simple but slower)
```

Each solution represents a different trade-off - none dominates the others.

---

## Configuration

All parameters are in `config.py`:

### GP Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `POPULATION_SIZE` | 100 | Number of individuals |
| `NUM_GENERATIONS` | 50 | Evolution iterations |
| `TOURNAMENT_SIZE` | 7 | Selection pressure |
| `CROSSOVER_PROB` | 0.7 | Crossover probability |
| `MUTATION_PROB` | 0.3 | Mutation probability |
| `ELITISM` | 3 | Best individuals preserved |
| `MIN_TREE_DEPTH` | 2 | Initial tree minimum depth |
| `MAX_TREE_DEPTH` | 6 | Initial tree maximum depth |

### Simulation Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_STEPS_PER_EVALUATION` | 500 | Max timesteps per evaluation |
| `STUCK_TIMEOUT` | 50 | Kill car if no progress |
| `TRACKS_TO_USE` | all 5 | Which tracks to train on |

### Car Physics

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CAR_MAX_SPEED` | 8.0 | Maximum velocity |
| `CAR_ACCELERATION` | 0.3 | Acceleration rate |
| `CAR_FRICTION` | 0.98 | Drag coefficient |
| `CAR_TURN_RATE` | 4.0 | Degrees per frame |

### Sensors

| Parameter | Default | Description |
|-----------|---------|-------------|
| `NUM_SENSORS` | 9 | Number of distance sensors |
| `SENSOR_ANGLES` | -90 to +90 | Sensor directions (degrees) |
| `MAX_SENSOR_DISTANCE` | 120 | Maximum detection range (pixels) |
| `SENSOR_STEP` | 8 | Ray marching step size |

### Fitness Weights

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FITNESS_PROGRESS_WEIGHT` | 1000 | Points per 100% progress (PRIMARY) |
| `FITNESS_LAP_BONUS` | 10000 | Bonus per completed lap |
| `FITNESS_SPEED_WEIGHT` | 50 | Speed bonus (only after lap completion) |
| `FITNESS_LAP_TIME_BONUS` | 1000 | Fast lap bonus (only after lap completion) |
| Survival Bonus | 200 | Points for staying alive (proportional to steps) |
| Stuck Penalty | 200 | Penalty for avg speed < 0.3 |

---

## Command Line Options

```
python main.py [options]
```

| Option | Description |
|--------|-------------|
| `--pop N` | Population size (default: 100) |
| `--gen N` | Number of generations (default: 50) |
| `--tracks T [T ...]` | Tracks to use: oval, left_turn, right_turn, chicane, complex |
| `--viz` | Enable live visualization during training |
| `--no-log` | Disable CSV results logging |
| `--replay` | Replay best individual after evolution |
| `--save FILE` | Save best individual to file (default: best_individual.pkl) |
| `--load FILE` | Load and test a saved individual |
| `--plot DIR` | Generate plots from results directory |

### Examples

```bash
# Full training with visualization
python main.py --pop 100 --gen 50 --viz --replay

# Quick test on single track
python main.py --pop 20 --gen 10 --tracks oval

# Train on specific tracks
python main.py --tracks oval chicane complex

# Load and replay saved individual
python main.py --load best_individual.pkl --replay --tracks oval

# Generate plots from previous run
python main.py --plot results/run_20231215_143022
```

---

## Results and Plotting

### Automatic Logging

By default, each run creates a timestamped directory in `results/`:

```
results/run_20231215_143022/
├── fitness_history.csv    # Per-generation statistics
├── run_config.json        # Configuration used
├── fitness_plot.png       # Best/avg/worst fitness
├── progress_plot.png      # Track progress over time
├── tree_size_plot.png     # Tree bloat monitoring
└── time_plot.png          # Computation time per generation
```

### CSV Format

`fitness_history.csv` contains:
- `generation`: Generation number
- `best_fitness`: Best fitness in population
- `avg_fitness`: Average fitness
- `worst_fitness`: Worst fitness
- `best_laps`: Laps by best individual
- `best_progress`: Track progress (0.0-1.0)
- `avg_size`: Average tree size (nodes)
- `time_seconds`: Time for this generation

### Generating Plots

```bash
# From command line
python main.py --plot results/run_20231215_143022

# Or directly
python -m visualization.plots results/run_20231215_143022
```

### Plot Types

1. **Fitness Plot**: Shows best, average, and worst fitness over generations
2. **Progress Plot**: Shows track completion percentage and laps
3. **Tree Size Plot**: Monitors tree bloat (important for GP)
4. **Time Plot**: Shows computation time per generation

---

## Extending the Project

### Adding New Tracks

Edit `simulation/track.py`:

```python
def create_my_track() -> Track:
    # Define control points (centerline)
    control_points = [
        (100, 200), (200, 100), (400, 100), ...
    ]

    # Create track with width
    track = Track("my_track")
    track.create_from_control_points(control_points, width=60)
    track.start_pos = (150, 200)
    track.start_angle = 0

    return track

# Add to TRACK_GENERATORS
TRACK_GENERATORS = {
    ...,
    "my_track": create_my_track
}
```

### Adding New GP Primitives

Edit `gp/primitives.py`:

```python
# Add new function
def protected_sqrt(x):
    return math.sqrt(abs(x))

FUNCTIONS = {
    ...,
    "sqrt": (protected_sqrt, 1),  # (function, arity)
}
```

### Adding New Sensors

Edit `simulation/car.py` in the `get_sensor_data()` method.

### Custom Fitness Function

Edit `simulation/simulator.py` in the `calculate_fitness()` method.

---

## Visualization Controls

During live visualization:

| Key | Action |
|-----|--------|
| `SPACE` | Pause/Resume |
| `S` | Toggle sensor display |
| `+` / `-` | Speed up / Slow down |
| `ESC` | Close visualization |

---

## Troubleshooting

### "pygame not found"
```bash
pip install pygame
```

### "No module named 'gp'"
Make sure you're running from the `car_project` directory.

### Slow training
- Reduce population size: `--pop 50`
- Use fewer tracks: `--tracks oval`
- Disable visualization: don't use `--viz`

### Cars don't improve
- Increase generations: `--gen 100`
- Check fitness weights in `config.py`
- Try different tracks

---

## References

1. Ebner, M., & Tiede, T. (2009). "Evolving Driving Controllers using Genetic Programming"
2. Koza, J. R. (1992). "Genetic Programming: On the Programming of Computers by Means of Natural Selection"
3. Deb, K., et al. (2002). "A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II"
