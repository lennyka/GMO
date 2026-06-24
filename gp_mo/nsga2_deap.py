"""
NSGA-II implementation using DEAP library.

This provides a production-ready multi-objective optimization using
the DEAP (Distributed Evolutionary Algorithms in Python) library.

DEAP provides optimized implementations of:
- NSGA-II selection
- Pareto front tracking
- Crowding distance calculation
- Various genetic operators

Reference: https://deap.readthedocs.io/
"""

import random
import time
import csv
import os
import pickle
from datetime import datetime
from typing import List, Tuple, Callable, Optional
from dataclasses import dataclass

try:
    from deap import base, creator, tools, algorithms
    DEAP_AVAILABLE = True
except ImportError:
    DEAP_AVAILABLE = False
    print("Warning: DEAP not installed. Run: pip install deap")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gp_mo.mo_individual import (
    MOIndividual, create_mo_initial_population,
    crossover_mo_individuals, mutate_mo_individual
)
from simulation.simulator import Simulator
from simulation.track import get_track
from config import (
    POPULATION_SIZE, NUM_GENERATIONS, TOURNAMENT_SIZE,
    CROSSOVER_PROB, MUTATION_PROB, TRACKS_TO_USE
)


@dataclass
class DEAPStats:
    """Statistics for one generation."""
    generation: int
    pareto_front_size: int
    best_progress: float
    best_speed: float
    min_tree_size: int
    avg_progress: float
    avg_speed: float
    avg_tree_size: float
    hypervolume: float
    time_seconds: float


class NSGA2DEAP:
    """
    NSGA-II evolution using DEAP library.

    This is a production-ready implementation that leverages DEAP's
    optimized multi-objective algorithms.

    Objectives (all MAXIMIZED):
    1. Progress: How far the car travels
    2. Speed: Average speed
    3. Simplicity: -tree_size (negative, so max = smaller)
    """

    def __init__(self,
                 population_size: int = POPULATION_SIZE,
                 num_generations: int = NUM_GENERATIONS,
                 crossover_prob: float = CROSSOVER_PROB,
                 mutation_prob: float = MUTATION_PROB,
                 tracks: List[str] = None,
                 log_results: bool = True,
                 visualize: bool = False):
        """
        Initialize DEAP-based NSGA-II.

        Args:
            population_size: Number of individuals
            num_generations: Number of generations
            crossover_prob: Crossover probability
            mutation_prob: Mutation probability
            tracks: Tracks to evaluate on
            log_results: Whether to save results
            visualize: Whether to show live visualization during training
        """
        if not DEAP_AVAILABLE:
            raise ImportError("DEAP is required. Install with: pip install deap")

        self.population_size = population_size
        self.num_generations = num_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tracks = tracks or TRACKS_TO_USE
        self.log_results = log_results
        self.visualize = visualize

        self.simulator = Simulator()
        self.population = []
        self.visualizer = None

        # Set up DEAP
        self._setup_deap()

        # Results logging
        self.run_dir = None
        if log_results:
            self._setup_logging()

    def _setup_deap(self):
        """Set up DEAP creator and toolbox."""
        # Create fitness class (3 objectives, all to maximize)
        # Weights: (1.0, 1.0, 1.0) means maximize all
        if not hasattr(creator, "FitnessMulti"):
            creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0, 1.0))

        # We'll wrap MOIndividual with DEAP fitness
        self.toolbox = base.Toolbox()

        # Register genetic operators
        self.toolbox.register("individual", self._create_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        self.toolbox.register("evaluate", self._evaluate)
        self.toolbox.register("mate", self._crossover)
        self.toolbox.register("mutate", self._mutate)
        self.toolbox.register("select", tools.selNSGA2)

    def _setup_logging(self):
        """Set up results directory."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join("results", f"nsga2_deap_{timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)

        self.csv_path = os.path.join(self.run_dir, "nsga2_deap_history.csv")
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'generation', 'pareto_front_size',
                'best_progress', 'best_speed', 'min_tree_size',
                'avg_progress', 'avg_speed', 'avg_tree_size',
                'hypervolume', 'time_seconds'
            ])

    def _create_individual(self) -> MOIndividual:
        """Create a new random individual."""
        ind = MOIndividual(
            steering_tree=None,
            throttle_tree=None,
            brake_tree=None
        )
        # __post_init__ will create random trees
        from gp.tree import generate_grow
        ind.steering_tree = generate_grow(random.randint(2, 6))
        ind.throttle_tree = generate_grow(random.randint(2, 6))
        ind.brake_tree = generate_grow(random.randint(2, 6))

        # Attach DEAP fitness - MUST be named 'fitness' for DEAP tools to work
        ind.fitness = creator.FitnessMulti()

        return ind

    def _evaluate(self, individual: MOIndividual) -> Tuple[float, float, float]:
        """
        Evaluate an individual and return objective values.

        Returns:
            Tuple of (progress, speed, -tree_size)
        """
        # Save DEAP fitness object before evaluation (set_objectives overwrites it)
        deap_fitness = individual.fitness

        total_progress = 0.0
        total_distance = 0.0
        total_time = 0
        total_laps = 0

        for track_name in self.tracks:
            track = get_track(track_name)
            result = self.simulator.evaluate(individual, track)

            total_progress += result.max_progress
            total_distance += result.total_distance
            total_time += result.steps_alive
            total_laps += result.laps_completed

        num_tracks = len(self.tracks)
        avg_progress = total_progress / num_tracks
        avg_speed = total_distance / total_time if total_time > 0 else 0.0
        tree_size = individual.total_size()

        # Store objectives in individual (this overwrites fitness with a float)
        individual.objectives = [avg_progress, avg_speed, -tree_size]
        individual.avg_progress = avg_progress
        individual.avg_speed = avg_speed
        individual.laps_completed = total_laps

        # Restore DEAP fitness object
        individual.fitness = deap_fitness

        return (avg_progress, avg_speed, -tree_size)

    def _crossover(self, ind1: MOIndividual, ind2: MOIndividual) -> Tuple[MOIndividual, MOIndividual]:
        """Crossover two individuals."""
        child1, child2 = crossover_mo_individuals(ind1, ind2)

        # Attach DEAP fitness - MUST be named 'fitness' for DEAP tools to work
        child1.fitness = creator.FitnessMulti()
        child2.fitness = creator.FitnessMulti()

        return child1, child2

    def _mutate(self, individual: MOIndividual) -> Tuple[MOIndividual]:
        """Mutate an individual."""
        mutated = mutate_mo_individual(individual)
        mutated.fitness = creator.FitnessMulti()
        return (mutated,)

    def _log_generation(self, stats: DEAPStats):
        """Log statistics to CSV."""
        if not self.log_results:
            return

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                stats.generation,
                stats.pareto_front_size,
                stats.best_progress,
                stats.best_speed,
                stats.min_tree_size,
                stats.avg_progress,
                stats.avg_speed,
                stats.avg_tree_size,
                stats.hypervolume,
                stats.time_seconds
            ])

    def _init_visualizer(self):
        """Initialize pygame visualizer if needed."""
        if self.visualize and self.visualizer is None:
            try:
                from visualization.trainer_viz import TrainingVisualizer
                self.visualizer = TrainingVisualizer()
            except ImportError as e:
                print(f"Warning: Could not load visualization: {e}")
                self.visualize = False

    def _evaluate_with_visualization(self, population: List[MOIndividual], generation: int):
        """Evaluate population with live visualization."""
        from simulation.car import Car
        from config import STUCK_TIMEOUT

        for track_name in self.tracks:
            track = get_track(track_name)
            num_checkpoints = len(track.checkpoints)

            # Create cars for all individuals
            cars = []
            for ind in population:
                car = Car()
                car.reset(track.start_pos, track.start_angle)
                cars.append(car)

            # Initialize tracking
            max_steps = 1000
            step = 0

            # Track results per individual (including progress tracking state)
            results = [{
                'max_progress': 0.0,
                'total_distance': 0.0,
                'steps_alive': 0,
                'laps_completed': 0,
                'max_checkpoint_idx': 0,
                'stuck_counter': 0
            } for _ in population]

            while step < max_steps:
                # Handle events
                if not self.visualizer.handle_events():
                    self.visualize = False
                    break

                if self.visualizer.is_paused():
                    self.visualizer.render(track, cars, generation, 0, 0)
                    continue

                # Update all cars
                alive_count = 0
                for i, (ind, car) in enumerate(zip(population, cars)):
                    if car.alive:
                        alive_count += 1
                        sensor_data = car.get_sensor_data(track)
                        steering, throttle, brake = ind.get_actions(sensor_data)
                        car.update(steering, throttle, brake)
                        car.check_collision(track)

                        # Track progress (same logic as Simulator)
                        progress, checkpoint_idx = track.get_progress(car.get_position())
                        current_lap_progress = results[i]['laps_completed'] + progress

                        if current_lap_progress > results[i]['max_progress']:
                            results[i]['max_progress'] = current_lap_progress
                            results[i]['stuck_counter'] = 0
                        else:
                            results[i]['stuck_counter'] += 1

                        # Detect lap completion
                        max_cp = results[i]['max_checkpoint_idx']
                        if (checkpoint_idx < num_checkpoints // 4 and
                            max_cp > num_checkpoints * 3 // 4):
                            results[i]['laps_completed'] += 1
                            results[i]['max_checkpoint_idx'] = checkpoint_idx
                        elif checkpoint_idx > max_cp or checkpoint_idx < num_checkpoints // 4:
                            if not (max_cp > num_checkpoints * 3 // 4 and
                                    checkpoint_idx < num_checkpoints // 4):
                                results[i]['max_checkpoint_idx'] = checkpoint_idx

                        # Check for stuck
                        if results[i]['stuck_counter'] >= STUCK_TIMEOUT:
                            car.alive = False

                        # Track stats
                        results[i]['steps_alive'] = step + 1
                        results[i]['total_distance'] += car.velocity

                # Get best progress for display
                best_progress = max(r['max_progress'] for r in results)
                avg_progress = sum(r['max_progress'] for r in results) / len(results)

                # Render
                self.visualizer.render(track, cars, generation, best_progress, avg_progress, alive_count)

                if alive_count == 0:
                    break

                step += 1

            # Update individual objectives from results
            for i, ind in enumerate(population):
                # Accumulate results (for multi-track)
                if not hasattr(ind, '_track_results'):
                    ind._track_results = {'progress': 0, 'distance': 0, 'time': 0, 'laps': 0}
                ind._track_results['progress'] += results[i]['max_progress']
                ind._track_results['distance'] += results[i]['total_distance']
                ind._track_results['time'] += results[i]['steps_alive']
                ind._track_results['laps'] += results[i]['laps_completed']

        # Finalize objectives after all tracks
        num_tracks = len(self.tracks)
        for ind in population:
            if hasattr(ind, '_track_results'):
                r = ind._track_results
                avg_progress = r['progress'] / num_tracks
                avg_speed = r['distance'] / r['time'] if r['time'] > 0 else 0.0
                tree_size = ind.total_size()
                ind.objectives = [avg_progress, avg_speed, -tree_size]
                ind.avg_progress = avg_progress
                ind.avg_speed = avg_speed
                ind.laps_completed = r['laps']
                del ind._track_results

    def compute_hypervolume(self, pareto_front: List[MOIndividual],
                            reference_point: Tuple[float, float, float] = None) -> float:
        """
        Compute hypervolume indicator for the Pareto front.

        The hypervolume is the volume of objective space dominated by
        the Pareto front, bounded by a reference point.

        Args:
            pareto_front: List of Pareto-optimal individuals
            reference_point: Reference point (default: origin)

        Returns:
            Hypervolume value
        """
        if not pareto_front:
            return 0.0

        # Use DEAP's hypervolume if available
        try:
            from deap.tools._hypervolume import hv

            # Extract objective values
            points = [ind.objectives for ind in pareto_front]

            # Default reference point (slightly worse than worst possible)
            if reference_point is None:
                reference_point = (0.0, 0.0, -200)  # For our objectives

            return hv.hypervolume(points, reference_point)
        except:
            # Fallback: simple approximation
            return len(pareto_front) * 0.1

    def compute_statistics(self, generation: int, elapsed_time: float) -> DEAPStats:
        """Compute generation statistics."""
        # Get Pareto front
        pareto_front = tools.sortNondominated(self.population, len(self.population), first_front_only=True)[0]

        progress_values = [ind.objectives[0] for ind in self.population]
        speed_values = [ind.objectives[1] for ind in self.population]
        size_values = [-ind.objectives[2] for ind in self.population]

        hypervolume = self.compute_hypervolume(pareto_front)

        return DEAPStats(
            generation=generation,
            pareto_front_size=len(pareto_front),
            best_progress=max(progress_values),
            best_speed=max(speed_values),
            min_tree_size=int(min(size_values)),
            avg_progress=sum(progress_values) / len(progress_values),
            avg_speed=sum(speed_values) / len(speed_values),
            avg_tree_size=sum(size_values) / len(size_values),
            hypervolume=hypervolume,
            time_seconds=elapsed_time
        )

    def print_progress(self, stats: DEAPStats):
        """Print generation progress."""
        print(
            f"Gen {stats.generation:3d}/{self.num_generations} | "
            f"Pareto: {stats.pareto_front_size:3d} | "
            f"Progress: {stats.best_progress:.2f} | "
            f"Speed: {stats.best_speed:.2f} | "
            f"MinSize: {stats.min_tree_size:3d} | "
            f"HV: {stats.hypervolume:.3f} | "
            f"Time: {stats.time_seconds:.1f}s"
        )

    def run(self, callback: Callable = None) -> List[MOIndividual]:
        """
        Run NSGA-II evolution using DEAP.

        Args:
            callback: Optional callback(generation, stats, pareto_front)

        Returns:
            Pareto front of best solutions
        """
        print("=" * 70)
        print("NSGA-II EVOLUTION (DEAP)")
        print("=" * 70)
        print(f"Population: {self.population_size}")
        print(f"Generations: {self.num_generations}")
        print(f"Tracks: {self.tracks}")
        print(f"Objectives: Progress, Speed, -TreeSize")
        print(f"Visualization: {'Enabled' if self.visualize else 'Disabled'}")
        if self.run_dir:
            print(f"Results dir: {self.run_dir}")
        print("=" * 70)

        # Initialize visualizer if enabled
        self._init_visualizer()

        # Create initial population
        print("Initializing population...")
        self.population = [self._create_individual() for _ in range(self.population_size)]

        # Evaluate initial population
        print("Evaluating initial population...")
        if self.visualize and self.visualizer:
            self._evaluate_with_visualization(self.population, generation=0)
            # Set fitness values from objectives
            for ind in self.population:
                ind.fitness.values = (ind.objectives[0], ind.objectives[1], ind.objectives[2])
        else:
            for ind in self.population:
                fitness_values = self._evaluate(ind)
                ind.fitness.values = fitness_values

        print("\nGeneration progress:")
        print("-" * 70)

        # Evolution loop
        for gen in range(self.num_generations + 1):
            start_time = time.time()

            if gen > 0:
                # Select parents using binary tournament (simpler, no crowding distance needed)
                # The real NSGA-II selection happens at the end with selNSGA2
                offspring = tools.selTournament(self.population, len(self.population), tournsize=2)
                offspring = [ind.copy() for ind in offspring]

                # Re-attach DEAP fitness objects after copy (copy() loses them)
                for ind in offspring:
                    ind.fitness = creator.FitnessMulti()

                # Apply crossover and mutation
                for i in range(0, len(offspring) - 1, 2):
                    if random.random() < self.crossover_prob:
                        offspring[i], offspring[i+1] = self._crossover(offspring[i], offspring[i+1])

                for i in range(len(offspring)):
                    if random.random() < self.mutation_prob:
                        offspring[i] = self._mutate(offspring[i])[0]

                # Evaluate all offspring (they all have fresh empty fitness objects)
                if self.visualize and self.visualizer:
                    self._evaluate_with_visualization(offspring, generation=gen)
                    # Set fitness values from objectives
                    for ind in offspring:
                        ind.fitness.values = (ind.objectives[0], ind.objectives[1], ind.objectives[2])
                else:
                    for ind in offspring:
                        fitness_values = self._evaluate(ind)
                        ind.fitness.values = fitness_values

                # Select next generation
                self.population = self.toolbox.select(self.population + offspring, self.population_size)

            elapsed = time.time() - start_time
            stats = self.compute_statistics(gen, elapsed)

            self.print_progress(stats)
            self._log_generation(stats)

            if callback:
                pareto_front = tools.sortNondominated(
                    self.population, len(self.population), first_front_only=True
                )[0]
                callback(gen, stats, pareto_front)

        # Get final Pareto front
        pareto_front = tools.sortNondominated(
            self.population, len(self.population), first_front_only=True
        )[0]

        print("-" * 70)
        print(f"\nEvolution complete!")
        print(f"Pareto front size: {len(pareto_front)}")
        print("\nPareto-optimal solutions:")
        for i, ind in enumerate(sorted(pareto_front, key=lambda x: -x.objectives[0])[:5]):
            print(f"  {i+1}. Progress: {ind.objectives[0]:.2f}, "
                  f"Speed: {ind.objectives[1]:.2f}, "
                  f"Size: {-ind.objectives[2]:.0f}")

        if self.run_dir:
            self._save_pareto_front(pareto_front)

        # Close visualizer
        if self.visualizer:
            self.visualizer.close()

        return pareto_front

    def _save_pareto_front(self, pareto_front: List[MOIndividual]):
        """Save Pareto front."""
        # Save pickle
        pkl_path = os.path.join(self.run_dir, "pareto_front.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(pareto_front, f)

        # Save CSV summary
        csv_path = os.path.join(self.run_dir, "pareto_solutions.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['progress', 'speed', 'tree_size', 'laps'])
            for ind in pareto_front:
                writer.writerow([
                    ind.objectives[0],
                    ind.objectives[1],
                    -ind.objectives[2],
                    ind.laps_completed
                ])

        print(f"Pareto front saved to {self.run_dir}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    if not DEAP_AVAILABLE:
        print("DEAP not installed. Run: pip install deap")
        sys.exit(1)

    # Quick test
    nsga2 = NSGA2DEAP(
        population_size=20,
        num_generations=5,
        tracks=["oval"],
        log_results=True
    )

    pareto_front = nsga2.run()
    print(f"\nFinal Pareto front has {len(pareto_front)} solutions")
