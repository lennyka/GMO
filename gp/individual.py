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

    The controller uses three GP trees:
    - steering_tree: Computes steering direction [-1, 1]
    - throttle_tree: Computes acceleration [0, 1]
    - brake_tree: Computes braking [0, 1]

    Attributes:
        steering_tree: GP tree for steering output
        throttle_tree: GP tree for throttle output (gas only)
        brake_tree: GP tree for brake output
        fitness: Fitness score (higher is better)
        laps_completed: Total laps completed across all tracks
        avg_progress: Average progress across all tracks
    """
    steering_tree: Node
    throttle_tree: Node
    brake_tree: Node = None  # Optional for backwards compatibility
    fitness: float = 0.0

    # Additional statistics for analysis
    laps_completed: int = 0
    avg_progress: float = 0.0
    best_lap_time: int = 0
    avg_speed: float = 0.0  # Average speed of best performance

    def __post_init__(self):
        """Initialize brake tree if not provided (for backwards compatibility)."""
        if self.brake_tree is None:
            self.brake_tree = generate_grow(3)  # Create a small random brake tree

    def get_actions(self, sensor_data: Dict[str, float]) -> Tuple[float, float, float]:
        """
        Get steering, throttle, and brake commands given sensor data.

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

    def copy(self) -> 'Individual':
        """
        Create a deep copy of this individual.

        Returns:
            A new Individual with copied trees
        """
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

    def total_size(self) -> int:
        """
        Get total number of nodes in all three trees.

        Returns:
            Combined node count
        """
        return (self.steering_tree.size() +
                self.throttle_tree.size() +
                self.brake_tree.size())

    def max_depth(self) -> int:
        """
        Get maximum depth of any tree.

        Returns:
            Maximum depth
        """
        return max(self.steering_tree.depth(),
                   self.throttle_tree.depth(),
                   self.brake_tree.depth())

    def __str__(self) -> str:
        """Human-readable representation."""
        return (
            f"Individual(fitness={self.fitness:.2f}, "
            f"laps={self.laps_completed}, "
            f"progress={self.avg_progress:.1%}, "
            f"speed={self.avg_speed:.2f})\n"
            f"  Steering: {self.steering_tree}\n"
            f"  Throttle: {self.throttle_tree}\n"
            f"  Brake:    {self.brake_tree}"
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
    Create a random individual with three random trees.

    Args:
        method: Tree generation method ("full" or "grow")
        depth: Tree depth

    Returns:
        A new random Individual
    """
    if method == "full":
        steering = generate_full(depth)
        throttle = generate_full(depth)
        brake = generate_full(depth)
    else:
        steering = generate_grow(depth)
        throttle = generate_grow(depth)
        brake = generate_grow(depth)

    return Individual(steering_tree=steering, throttle_tree=throttle, brake_tree=brake)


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

def crossover_individuals(parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
    """
    Perform crossover between two individuals.

    Crossover is performed independently on all three trees.
    This allows each tree to exchange genetic material.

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

    # Crossover brake trees
    brake1, brake2 = crossover(parent1.brake_tree, parent2.brake_tree)

    # Create offspring
    child1 = Individual(steering_tree=steering1, throttle_tree=throttle1, brake_tree=brake1)
    child2 = Individual(steering_tree=steering2, throttle_tree=throttle2, brake_tree=brake2)

    return child1, child2


def mutate_individual(individual: Individual) -> Individual:
    """
    Mutate an individual.

    Randomly chooses to mutate one of the three trees,
    or multiple trees (with lower probability).

    Args:
        individual: The individual to mutate

    Returns:
        A new mutated individual
    """
    # Create a copy to avoid modifying original
    mutated = individual.copy()

    # Decide which tree(s) to mutate
    choice = random.random()

    if choice < 0.33:
        # Mutate steering tree only (33% chance)
        mutated.steering_tree = mutate(mutated.steering_tree)
    elif choice < 0.66:
        # Mutate throttle tree only (33% chance)
        mutated.throttle_tree = mutate(mutated.throttle_tree)
    elif choice < 0.90:
        # Mutate brake tree only (24% chance)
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
