"""
Multi-Objective Individual for GP Car Racing.

Extends the base Individual class with multi-objective fitness values
for use with NSGA-II and other multi-objective algorithms.

Objectives (all to be MAXIMIZED for simplicity):
1. Progress: How far the car travels (0.0 to N laps)
2. Speed: Average speed (distance / time_alive)
3. Simplicity: Negative tree size (-total_nodes, so maximizing = smaller trees)
"""

import random
from typing import Dict, Tuple, List
from dataclasses import dataclass, field

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gp.tree import Node, generate_grow, generate_full, ramped_half_and_half, crossover, mutate
from config import MIN_TREE_DEPTH, MAX_TREE_DEPTH


@dataclass
class MOIndividual:
    """
    A multi-objective GP individual representing a car controller.

    The controller uses three GP trees:
    - steering_tree: Computes steering direction [-1, 1]
    - throttle_tree: Computes acceleration [0, 1]
    - brake_tree: Computes braking [0, 1]

    Multi-objective attributes:
    - objectives: List of objective values [progress, speed, -tree_size]
    - rank: Pareto rank (0 = first front, 1 = second front, etc.)
    - crowding_distance: Crowding distance for diversity preservation
    """
    steering_tree: Node
    throttle_tree: Node
    brake_tree: Node = None

    # Multi-objective fitness (all objectives to MAXIMIZE)
    objectives: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    # NSGA-II attributes
    rank: int = 0                    # Pareto front rank (lower is better)
    crowding_distance: float = 0.0   # Crowding distance (higher is better)

    # Additional statistics
    laps_completed: int = 0
    avg_progress: float = 0.0
    avg_speed: float = 0.0
    best_lap_time: int = 0

    # For backwards compatibility with single-objective
    fitness: float = 0.0

    # Initialize brake_tree if not provided
    def __post_init__(self):
        if self.brake_tree is None:
            self.brake_tree = generate_grow(3)

    # Get actions based on sensor data
    def get_actions(self, sensor_data: Dict[str, float]) -> Tuple[float, float, float]:
        
        raw_steering = self.steering_tree.evaluate(sensor_data)
        raw_throttle = self.throttle_tree.evaluate(sensor_data)
        raw_brake = self.brake_tree.evaluate(sensor_data)

        steering = max(-1.0, min(1.0, raw_steering))
        throttle = max(0.0, min(1.0, raw_throttle))
        brake = max(0.0, min(1.0, raw_brake))

        return steering, throttle, brake
 
    # Set multi-objective fitness values
    def set_objectives(self, progress: float, speed: float, tree_size: int):
        """
        Args:
            progress: Total progress (laps + fraction)
            speed: Average speed (distance / time)
            tree_size: Total nodes in all trees
        """
        # All objectives are to be MAXIMIZED
        # For tree_size, we use negative so maximizing = smaller trees
        self.objectives = [
            progress,           # Maximize progress
            speed,              # Maximize speed
            -tree_size          # Maximize (minimize tree size)
        ]

        # Also store individual stats
        self.avg_progress = progress
        self.avg_speed = speed

        # Compute single fitness for backwards compatibility
        self.fitness = progress * 1000 + speed * 50

    # Compare two individuals for Pareto dominance
    def dominates(self, other: 'MOIndividual') -> bool:
        """
        A dominates B if:
        - A is at least as good as B in all objectives
        - A is strictly better than B in at least one objective
        """
        at_least_one_better = False

        for i in range(len(self.objectives)):
            if self.objectives[i] < other.objectives[i]:
                # Self is worse in at least one objective
                return False
            elif self.objectives[i] > other.objectives[i]:
                at_least_one_better = True

        return at_least_one_better

    # Create a deep copy of the individual
    def copy(self) -> 'MOIndividual':
        return MOIndividual(
            steering_tree=self.steering_tree.copy(),
            throttle_tree=self.throttle_tree.copy(),
            brake_tree=self.brake_tree.copy(),
            objectives=self.objectives.copy(),
            rank=self.rank,
            crowding_distance=self.crowding_distance,
            laps_completed=self.laps_completed,
            avg_progress=self.avg_progress,
            avg_speed=self.avg_speed,
            best_lap_time=self.best_lap_time,
            fitness=self.fitness
        )

    # Get total number of nodes in all trees
    def total_size(self) -> int:
        return (self.steering_tree.size() +
                self.throttle_tree.size() +
                self.brake_tree.size())

    # Get maximum depth of any tree
    def max_depth(self) -> int:
        return max(self.steering_tree.depth(),
                   self.throttle_tree.depth(),
                   self.brake_tree.depth())

    # String representation for debugging
    def __str__(self) -> str:
        return (
            f"MOIndividual(rank={self.rank}, "
            f"progress={self.objectives[0]:.2f}, "
            f"speed={self.objectives[1]:.2f}, "
            f"size={-self.objectives[2]:.0f})"
        )

    # Detailed representation for debugging
    def __repr__(self) -> str:
        return (
            f"MOIndividual(rank={self.rank}, "
            f"crowd={self.crowding_distance:.2f}, "
            f"obj={[f'{o:.2f}' for o in self.objectives]})"
        )

    # Comparison for sorting in NSGA-II
    def __lt__(self, other: 'MOIndividual') -> bool:
        
        # Lower rank is better. If same rank, higher crowding distance is better.
        if self.rank != other.rank:
            return self.rank < other.rank
        return self.crowding_distance > other.crowding_distance


# =============================================================================
# INDIVIDUAL CREATION FUNCTIONS
# =============================================================================

# Create a random multi-objective individual
def create_random_mo_individual(method: str = "grow",
                                 depth: int = MAX_TREE_DEPTH) -> MOIndividual:
    if method == "full":
        steering = generate_full(depth)
        throttle = generate_full(depth)
        brake = generate_full(depth)
    else:
        steering = generate_grow(depth)
        throttle = generate_grow(depth)
        brake = generate_grow(depth)

    return MOIndividual(steering_tree=steering, throttle_tree=throttle, brake_tree=brake)

# Create an initial population of multi-objective individuals using ramped half-and-half
def create_mo_initial_population(size: int,
                                  min_depth: int = MIN_TREE_DEPTH,
                                  max_depth: int = MAX_TREE_DEPTH) -> List[MOIndividual]:
    steering_trees = ramped_half_and_half(size, min_depth, max_depth)
    throttle_trees = ramped_half_and_half(size, min_depth, max_depth)
    brake_trees = ramped_half_and_half(size, min_depth, max_depth)

    population = []
    for steering, throttle, brake in zip(steering_trees, throttle_trees, brake_trees):
        population.append(MOIndividual(
            steering_tree=steering,
            throttle_tree=throttle,
            brake_tree=brake
        ))

    return population


# =============================================================================
# GENETIC OPERATORS
# =============================================================================

# Crossover two multi-objective individuals
def crossover_mo_individuals(parent1: MOIndividual,
                              parent2: MOIndividual) -> Tuple[MOIndividual, MOIndividual]:
    steering1, steering2 = crossover(parent1.steering_tree, parent2.steering_tree)
    throttle1, throttle2 = crossover(parent1.throttle_tree, parent2.throttle_tree)
    brake1, brake2 = crossover(parent1.brake_tree, parent2.brake_tree)

    child1 = MOIndividual(steering_tree=steering1, throttle_tree=throttle1, brake_tree=brake1)
    child2 = MOIndividual(steering_tree=steering2, throttle_tree=throttle2, brake_tree=brake2)

    return child1, child2

# Mutate a multi-objective individual
def mutate_mo_individual(individual: MOIndividual) -> MOIndividual:
    mutated = individual.copy()

    choice = random.random()

    if choice < 0.3:
        mutated.steering_tree = mutate(mutated.steering_tree)
    elif choice < 0.6:
        mutated.throttle_tree = mutate(mutated.throttle_tree)
    elif choice < 0.9:
        mutated.brake_tree = mutate(mutated.brake_tree)
    else:
        mutated.steering_tree = mutate(mutated.steering_tree)
        mutated.throttle_tree = mutate(mutated.throttle_tree)
        mutated.brake_tree = mutate(mutated.brake_tree)

    # Reset objectives
    mutated.objectives = [0.0, 0.0, 0.0]
    mutated.rank = 0
    mutated.crowding_distance = 0.0
    mutated.fitness = 0.0

    return mutated