"""
Individual class for GP Car Racing.

An Individual represents a complete car controller, consisting of:
- A steering tree: outputs steering command [-1, 1] (left to right)
- A throttle tree: outputs throttle command [0, 1] (gas only)
- A brake tree: outputs brake command [0, 1] (brake only)

Using three separate trees allows steering, acceleration, and braking
to evolve independently. This gives evolution more freedom to learn
complex behaviors like "slow down before turns".
"""

import random
from typing import Dict, Tuple
from dataclasses import dataclass

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gp.tree import Node, generate_grow, generate_full, ramped_half_and_half, crossover, mutate
from config import MIN_TREE_DEPTH, MAX_TREE_DEPTH


@dataclass
class Individual:
    """
    A GP individual representing a car controller.

    The controller uses three GP trees:
    - steering_tree: Computes steering direction [-1, 1]
    - throttle_tree: Computes acceleration [0, 1]
    - brake_tree: Computes braking [0, 1]
    """
    steering_tree: Node         # GP tree for steering output
    throttle_tree: Node         # GP tree for throttle output
    brake_tree: Node = None     # GP tree for brake output (optional, can be None)
    fitness: float = 0.0        # Fitness score (higher is better)

    # Additional statistics for analysis
    laps_completed: int = 0     # Total laps completed across all tracks
    avg_progress: float = 0.0   # Average progress across all tracks (0.0 to 1.0)
    best_lap_time: int = 0      # Best lap time in simulation steps (lower is better)
    avg_speed: float = 0.0      # Average speed of best performance

    # Initialization of brake_tree if not provided
    def __post_init__(self):
        if self.brake_tree is None:
            self.brake_tree = generate_grow(3)  # Create a small random brake tree

    # Get actions from the individual's trees
    def get_actions(self, sensor_data: Dict[str, float]) -> Tuple[float, float, float]:
        """
        Args:
            sensor_data: Dictionary mapping sensor names to values
                        {"S0": 0.5, "S1": 0.8, ..., "SPEED": 0.3}
                        All values should be normalized to [0, 1]

        Returns:
            Tuple of (steering, throttle, brake):
            - steering: -1 = full left, 0 = straight, +1 = full right
            - throttle: 0 = no gas, +1 = full accelerate
            - brake: 0 = no brake, +1 = full brake
        """
        # Evaluate all three trees with the same sensor data
        raw_steering = self.steering_tree.evaluate(sensor_data)
        raw_throttle = self.throttle_tree.evaluate(sensor_data)
        raw_brake = self.brake_tree.evaluate(sensor_data)

        # Clamp outputs to valid ranges
        steering = max(-1.0, min(1.0, raw_steering))
        throttle = max(0.0, min(1.0, raw_throttle))  # 0 to 1 only
        brake = max(0.0, min(1.0, raw_brake))        # 0 to 1 only

        return steering, throttle, brake

    # Create a deep copy of the individual
    def copy(self) -> 'Individual':

        return Individual(
            steering_tree=self.steering_tree.copy(),
            throttle_tree=self.throttle_tree.copy(),
            brake_tree=self.brake_tree.copy(),
            fitness=self.fitness,
            laps_completed=self.laps_completed,
            avg_progress=self.avg_progress,
            best_lap_time=self.best_lap_time,
            avg_speed=self.avg_speed
        )

    # Get total number of nodes in all three trees
    def total_size(self) -> int:

        return (self.steering_tree.size() +
                self.throttle_tree.size() +
                self.brake_tree.size())

    # Get maximum depth of any tree
    def max_depth(self) -> int:

        return max(self.steering_tree.depth(),
                   self.throttle_tree.depth(),
                   self.brake_tree.depth())

    # Get a human-readable string representation of the individual
    def __str__(self) -> str:

        return (
            f"Individual(fitness={self.fitness:.2f}, "
            f"laps={self.laps_completed}, "
            f"progress={self.avg_progress:.1%}, "
            f"speed={self.avg_speed:.2f})\n"
            f"  Steering: {self.steering_tree}\n"
            f"  Throttle: {self.throttle_tree}\n"
            f"  Brake:    {self.brake_tree}"
        )

    # Get a concise representation for debugging
    def __repr__(self) -> str:
        return (
            f"Individual(fitness={self.fitness:.2f}, "
            f"size={self.total_size()}, "
            f"depth={self.max_depth()})"
        )

    # Enable sorting individuals by fitness
    def __lt__(self, other: 'Individual') -> bool:
        return self.fitness < other.fitness

    # Enable sorting by fitness (descending)
    def __gt__(self, other: 'Individual') -> bool:
        return self.fitness > other.fitness


# =============================================================================
# INDIVIDUAL CREATION FUNCTIONS
# =============================================================================

# Create a random individual with three trees
def create_random_individual(method: str = "grow",
                             depth: int = MAX_TREE_DEPTH) -> Individual:
    if method == "full":
        steering = generate_full(depth)
        throttle = generate_full(depth)
        brake = generate_full(depth)
    else:
        steering = generate_grow(depth)
        throttle = generate_grow(depth)
        brake = generate_grow(depth)

    return Individual(steering_tree=steering, throttle_tree=throttle, brake_tree=brake)

# Create an initial population of individuals using ramped half-and-half
def create_initial_population(size: int,
                              min_depth: int = MIN_TREE_DEPTH,
                              max_depth: int = MAX_TREE_DEPTH) -> list:

    # Generate trees for steering, throttle, and brake separately
    steering_trees = ramped_half_and_half(size, min_depth, max_depth)
    throttle_trees = ramped_half_and_half(size, min_depth, max_depth)
    brake_trees = ramped_half_and_half(size, min_depth, max_depth)

    # Combine them into individuals
    population = []
    for steering, throttle, brake in zip(steering_trees, throttle_trees, brake_trees):
        population.append(Individual(
            steering_tree=steering,
            throttle_tree=throttle,
            brake_tree=brake
        ))

    return population


# =============================================================================
# GENETIC OPERATORS FOR INDIVIDUALS
# =============================================================================

# Crossover two individuals to produce two offspring
def crossover_individuals(parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:

    # Crossover steering trees
    steering1, steering2 = crossover(parent1.steering_tree, parent2.steering_tree)

    # Crossover throttle trees
    throttle1, throttle2 = crossover(parent1.throttle_tree, parent2.throttle_tree)

    # Crossover brake trees
    brake1, brake2 = crossover(parent1.brake_tree, parent2.brake_tree)

    # Create offspring
    child1 = Individual(steering_tree=steering1, throttle_tree=throttle1, brake_tree=brake1)
    child2 = Individual(steering_tree=steering2, throttle_tree=throttle2, brake_tree=brake2)

    return child1, child2

# Mutate an individual
def mutate_individual(individual: Individual) -> Individual:

    # Create a copy to avoid modifying original
    mutated = individual.copy()

    # Decide which tree(s) to mutate
    choice = random.random()

    if choice < 0.3:
        # Mutate steering tree only (30% chance)
        mutated.steering_tree = mutate(mutated.steering_tree)
    elif choice < 0.6:
        # Mutate throttle tree only (30% chance)
        mutated.throttle_tree = mutate(mutated.throttle_tree)
    elif choice < 0.9:
        # Mutate brake tree only (30% chance)
        mutated.brake_tree = mutate(mutated.brake_tree)
    else:
        # Mutate all three trees (10% chance)
        mutated.steering_tree = mutate(mutated.steering_tree)
        mutated.throttle_tree = mutate(mutated.throttle_tree)
        mutated.brake_tree = mutate(mutated.brake_tree)

    # Reset fitness since the individual changed
    mutated.fitness = 0.0
    mutated.laps_completed = 0
    mutated.avg_progress = 0.0
    mutated.avg_speed = 0.0

    return mutated