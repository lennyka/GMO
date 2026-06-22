"""
Individual class for GP Car Racing.

An Individual represents a complete car controller, consisting of:
- A steering tree: outputs steering command [-1, 1] (left to right)
- A throttle tree: outputs throttle command [-1, 1] (brake to accelerate)

Following Ebner & Tiede's paper, we use two separate trees so that
steering and throttle can evolve independently but also interact
(the throttle tree has access to the same sensor data).
"""

import random
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, field

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gp.tree import Node, generate_grow, generate_full, ramped_half_and_half, crossover, mutate
from config import MIN_TREE_DEPTH, MAX_TREE_DEPTH


@dataclass
class Individual:
    """
    A GP individual representing a car controller.

    The controller uses two GP trees:
    - steering_tree: Computes steering direction
    - throttle_tree: Computes acceleration/braking

    Attributes:
        steering_tree: GP tree for steering output
        throttle_tree: GP tree for throttle output
        fitness: Fitness score (higher is better)
        laps_completed: Total laps completed across all tracks
        avg_progress: Average progress across all tracks
    """
    steering_tree: Node
    throttle_tree: Node
    fitness: float = 0.0

    # Additional statistics for analysis
    laps_completed: int = 0
    avg_progress: float = 0.0
    best_lap_time: int = 0

    def get_actions(self, sensor_data: Dict[str, float]) -> Tuple[float, float]:
        """
        Get steering and throttle commands given sensor data.

        Args:
            sensor_data: Dictionary mapping sensor names to values
                        {"S0": 0.5, "S1": 0.8, ..., "SPEED": 0.3}
                        All values should be normalized to [0, 1]

        Returns:
            Tuple of (steering, throttle), both clamped to [-1, 1]
            - steering: -1 = full left, 0 = straight, +1 = full right
            - throttle: -1 = full brake, 0 = coast, +1 = full accelerate
        """
        # Evaluate both trees with the same sensor data
        raw_steering = self.steering_tree.evaluate(sensor_data)
        raw_throttle = self.throttle_tree.evaluate(sensor_data)

        # Clamp outputs to valid range [-1, 1]
        steering = max(-1.0, min(1.0, raw_steering))
        throttle = max(-1.0, min(1.0, raw_throttle))

        return steering, throttle

    def copy(self) -> 'Individual':
        """
        Create a deep copy of this individual.

        Returns:
            A new Individual with copied trees
        """
        return Individual(
            steering_tree=self.steering_tree.copy(),
            throttle_tree=self.throttle_tree.copy(),
            fitness=self.fitness,
            laps_completed=self.laps_completed,
            avg_progress=self.avg_progress,
            best_lap_time=self.best_lap_time
        )

    def total_size(self) -> int:
        """
        Get total number of nodes in both trees.

        Returns:
            Combined node count
        """
        return self.steering_tree.size() + self.throttle_tree.size()

    def max_depth(self) -> int:
        """
        Get maximum depth of either tree.

        Returns:
            Maximum depth
        """
        return max(self.steering_tree.depth(), self.throttle_tree.depth())

    def __str__(self) -> str:
        """Human-readable representation."""
        return (
            f"Individual(fitness={self.fitness:.2f}, "
            f"laps={self.laps_completed}, "
            f"progress={self.avg_progress:.1%})\n"
            f"  Steering: {self.steering_tree}\n"
            f"  Throttle: {self.throttle_tree}"
        )

    def __repr__(self) -> str:
        return (
            f"Individual(fitness={self.fitness:.2f}, "
            f"size={self.total_size()}, "
            f"depth={self.max_depth()})"
        )

    def __lt__(self, other: 'Individual') -> bool:
        """Enable sorting by fitness (ascending)."""
        return self.fitness < other.fitness

    def __gt__(self, other: 'Individual') -> bool:
        """Enable sorting by fitness (descending)."""
        return self.fitness > other.fitness


# =============================================================================
# INDIVIDUAL CREATION FUNCTIONS
# =============================================================================

def create_random_individual(method: str = "grow",
                             depth: int = MAX_TREE_DEPTH) -> Individual:
    """
    Create a random individual with two random trees.

    Args:
        method: Tree generation method ("full" or "grow")
        depth: Tree depth

    Returns:
        A new random Individual
    """
    if method == "full":
        steering = generate_full(depth)
        throttle = generate_full(depth)
    else:
        steering = generate_grow(depth)
        throttle = generate_grow(depth)

    return Individual(steering_tree=steering, throttle_tree=throttle)


def create_initial_population(size: int,
                              min_depth: int = MIN_TREE_DEPTH,
                              max_depth: int = MAX_TREE_DEPTH) -> list:
    """
    Create initial population using ramped half-and-half.

    This generates a diverse population with:
    - Trees of varying depths (ramped)
    - Mix of full and grow methods (half-and-half)

    Args:
        size: Population size
        min_depth: Minimum tree depth
        max_depth: Maximum tree depth

    Returns:
        List of Individuals
    """
    # Generate trees for steering and throttle separately
    steering_trees = ramped_half_and_half(size, min_depth, max_depth)
    throttle_trees = ramped_half_and_half(size, min_depth, max_depth)

    # Pair them up into individuals
    population = []
    for steering, throttle in zip(steering_trees, throttle_trees):
        population.append(Individual(steering_tree=steering, throttle_tree=throttle))

    return population


# =============================================================================
# GENETIC OPERATORS FOR INDIVIDUALS
# =============================================================================

def crossover_individuals(parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
    """
    Perform crossover between two individuals.

    Crossover is performed independently on steering and throttle trees.
    This allows both trees to exchange genetic material.

    Args:
        parent1: First parent
        parent2: Second parent

    Returns:
        Tuple of two offspring
    """
    # Crossover steering trees
    steering1, steering2 = crossover(parent1.steering_tree, parent2.steering_tree)

    # Crossover throttle trees
    throttle1, throttle2 = crossover(parent1.throttle_tree, parent2.throttle_tree)

    # Create offspring
    child1 = Individual(steering_tree=steering1, throttle_tree=throttle1)
    child2 = Individual(steering_tree=steering2, throttle_tree=throttle2)

    return child1, child2


def mutate_individual(individual: Individual) -> Individual:
    """
    Mutate an individual.

    Randomly chooses to mutate either the steering tree, the throttle tree,
    or both (with lower probability).

    Args:
        individual: The individual to mutate

    Returns:
        A new mutated individual
    """
    # Create a copy to avoid modifying original
    mutated = individual.copy()

    # Decide which tree(s) to mutate
    choice = random.random()

    if choice < 0.45:
        # Mutate steering tree only (45% chance)
        mutated.steering_tree = mutate(mutated.steering_tree)
    elif choice < 0.90:
        # Mutate throttle tree only (45% chance)
        mutated.throttle_tree = mutate(mutated.throttle_tree)
    else:
        # Mutate both trees (10% chance)
        mutated.steering_tree = mutate(mutated.steering_tree)
        mutated.throttle_tree = mutate(mutated.throttle_tree)

    # Reset fitness since the individual changed
    mutated.fitness = 0.0
    mutated.laps_completed = 0
    mutated.avg_progress = 0.0

    return mutated


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING INDIVIDUAL CLASS")
    print("=" * 60)

    # Create random individual
    print("\n1. Creating random individual:")
    ind = create_random_individual(method="grow", depth=4)
    print(f"  {ind}")

    # Test get_actions
    print("\n2. Testing get_actions:")
    sensor_data = {
        "S0": 0.2, "S1": 0.4, "S2": 0.6, "S3": 0.8, "S4": 1.0,
        "S5": 0.8, "S6": 0.6, "S7": 0.4, "S8": 0.2,
        "SPEED": 0.5
    }
    steering, throttle = ind.get_actions(sensor_data)
    print(f"  Steering: {steering:.4f}")
    print(f"  Throttle: {throttle:.4f}")

    # Test copy
    print("\n3. Testing copy:")
    copy_ind = ind.copy()
    print(f"  Original: {repr(ind)}")
    print(f"  Copy:     {repr(copy_ind)}")
    print(f"  Same object? {ind is copy_ind}")

    # Test crossover
    print("\n4. Testing crossover:")
    parent1 = create_random_individual()
    parent2 = create_random_individual()
    print(f"  Parent 1: {repr(parent1)}")
    print(f"  Parent 2: {repr(parent2)}")

    child1, child2 = crossover_individuals(parent1, parent2)
    print(f"  Child 1:  {repr(child1)}")
    print(f"  Child 2:  {repr(child2)}")

    # Test mutation
    print("\n5. Testing mutation:")
    original = create_random_individual()
    print(f"  Original: {original.steering_tree}")
    mutated = mutate_individual(original)
    print(f"  Mutated:  {mutated.steering_tree}")

    # Test population creation
    print("\n6. Testing population creation:")
    population = create_initial_population(20, min_depth=2, max_depth=5)
    print(f"  Created {len(population)} individuals")

    sizes = [ind.total_size() for ind in population]
    depths = [ind.max_depth() for ind in population]
    print(f"  Size range: {min(sizes)} - {max(sizes)}")
    print(f"  Depth range: {min(depths)} - {max(depths)}")

    print("\n" + "=" * 60)
    print("All tests passed!")
