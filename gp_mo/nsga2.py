"""
NSGA-II (Non-dominated Sorting Genetic Algorithm II) from scratch.

This is an educational implementation of the NSGA-II algorithm for
multi-objective optimization of GP car controllers.

Key components:
1. Non-dominated sorting: Ranks population into Pareto fronts
2. Crowding distance: Maintains diversity within each front
3. Tournament selection: Based on rank and crowding distance
4. Elitism: Best fronts survive to next generation

Reference: Deb, K., et al. (2002). "A fast and elitist multiobjective
genetic algorithm: NSGA-II"
"""

import random
import time
import csv
import os
from datetime import datetime
from typing import List, Tuple, Callable, Optional
from dataclasses import dataclass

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


def _tree_key(node) -> tuple:
    """Exact structural key of a GP tree (ERC constants at full precision)."""
    value = node.value if node.primitive == "ERC" else None
    return (node.primitive, value, tuple(_tree_key(c) for c in node.children))


def _individual_key(ind: MOIndividual) -> tuple:
    """Two individuals are duplicates if all three trees and objectives match."""
    return (
        _tree_key(ind.steering_tree),
        _tree_key(ind.throttle_tree),
        _tree_key(ind.brake_tree),
        tuple(ind.objectives),
    )


def remove_duplicates(individuals: List[MOIndividual]) -> List[MOIndividual]:
    """
    Remove identical individuals, keeping the first occurrence and the order.

    Clones arise when a parent is copied into the offspring without crossover
    or mutation (or the variation does not change it). They never dominate
    each other, so they all land in the same front. Different controllers
    that happen to reach the same objective values are kept.
    """
    seen = set()
    unique = []
    for ind in individuals:
        key = _individual_key(ind)
        if key not in seen:
            seen.add(key)
            unique.append(ind)
    return unique


@dataclass
class NSGA2Stats:
    """Statistics for one generation of NSGA-II."""
    generation: int
    num_fronts: int              # Number of Pareto fronts
    front_sizes: List[int]       # Size of each front
    best_progress: float         # Best progress in population
    best_speed: float            # Best speed in population
    min_tree_size: int           # Smallest tree in population
    avg_progress: float
    avg_speed: float
    avg_tree_size: float
    time_seconds: float


class NSGA2Evolution:
    """
    NSGA-II evolution for multi-objective GP car racing.

    Optimizes three objectives:
    1. Progress (maximize): How far the car travels
    2. Speed (maximize): Average speed
    3. Tree simplicity (maximize -size): Smaller trees are better
    """

    # Initialization parameters for NSGA-II
    def __init__(self,
                 population_size: int = POPULATION_SIZE,    # Number of individuals in population
                 num_generations: int = NUM_GENERATIONS,    # Number of generations to evolve
                 tournament_size: int = TOURNAMENT_SIZE,    # Tournament selection size
                 crossover_prob: float = CROSSOVER_PROB,    # Crossover probability
                 mutation_prob: float = MUTATION_PROB,      # Mutation probability
                 tracks: List[str] = None,                  # Tracks to evaluate on
                 log_results: bool = True,                  # Whether to log results
                 visualize: bool = False):                  # Whether to visualize training
        
        self.population_size = population_size
        self.num_generations = num_generations
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tracks = tracks or TRACKS_TO_USE
        self.log_results = log_results
        self.visualize = visualize

        self.population: List[MOIndividual] = []
        self.simulator = Simulator()
        self.visualizer = None

        # Results logging
        self.run_dir = None
        if log_results:
            self._setup_logging()

    # Setup logging directory and CSV file for results
    def _setup_logging(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join("results", f"nsga2_{timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)

        # Initialize CSV
        self.csv_path = os.path.join(self.run_dir, "nsga2_history.csv")
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'generation', 'num_fronts', 'pareto_front_size',
                'best_progress', 'best_speed', 'min_tree_size',
                'avg_progress', 'avg_speed', 'avg_tree_size', 'time_seconds'
            ])

    # Log generation statistics to CSV
    def _log_generation(self, stats: NSGA2Stats):
        if not self.log_results:
            return

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                stats.generation,
                stats.num_fronts,
                stats.front_sizes[0] if stats.front_sizes else 0,
                stats.best_progress,
                stats.best_speed,
                stats.min_tree_size,
                stats.avg_progress,
                stats.avg_speed,
                stats.avg_tree_size,
                stats.time_seconds
            ])

    # =========================================================================
    # NSGA-II CORE ALGORITHMS
    # =========================================================================

    # Fast non-dominated sorting algorithm to divide population into Pareto fronts
    def fast_non_dominated_sort(self, population: List[MOIndividual]) -> List[List[MOIndividual]]:
        """
        Divides the population into Pareto fronts:
        - Front 0: Non-dominated solutions (Pareto optimal)
        - Front 1: Dominated only by Front 0
        - Front 2: Dominated by Fronts 0 and 1
        - etc.

        Args:
            population: List of individuals to sort

        Returns:
            List of fronts, where each front is a list of individuals
        """
        fronts = [[]]  # Start with empty first front

        # For each individual, track who dominates it and who it dominates
        domination_count = {}  # How many individuals dominate this one
        dominated_set = {}     # Set of individuals this one dominates

        for p in population:
            domination_count[id(p)] = 0
            dominated_set[id(p)] = []

            for q in population:
                if p is q:
                    continue

                if p.dominates(q):
                    # p dominates q, add q to p's dominated set
                    dominated_set[id(p)].append(q)
                elif q.dominates(p):
                    # q dominates p, increment p's domination count
                    domination_count[id(p)] += 1

            # If no one dominates p, it belongs to the first front
            if domination_count[id(p)] == 0:
                p.rank = 0
                fronts[0].append(p)

        # Build subsequent fronts
        i = 0
        while fronts[i]:
            next_front = []

            for p in fronts[i]:
                for q in dominated_set[id(p)]:
                    domination_count[id(q)] -= 1

                    if domination_count[id(q)] == 0:
                        q.rank = i + 1
                        next_front.append(q)

            i += 1
            fronts.append(next_front)

        # Remove empty last front
        if not fronts[-1]:
            fronts.pop()

        return fronts

    # Calculate crowding distance for individuals in a front
    def calculate_crowding_distance(self, front: List[MOIndividual]):
        """
        Crowding distance measures how close an individual is to its neighbors
        in objective space. Higher distance = more isolated = more diverse.
        """
        n = len(front)
        if n == 0:
            return

        # Initialize crowding distance
        for ind in front:
            ind.crowding_distance = 0.0

        # Calculate crowding distance for each objective
        num_objectives = len(front[0].objectives)

        for m in range(num_objectives):
            # Sort by this objective
            front.sort(key=lambda x: x.objectives[m])

            # Boundary points get infinite distance
            front[0].crowding_distance = float('inf')
            front[-1].crowding_distance = float('inf')

            # Calculate range for normalization
            obj_min = front[0].objectives[m]
            obj_max = front[-1].objectives[m]
            obj_range = obj_max - obj_min

            if obj_range == 0:
                continue

            # Calculate crowding distance for interior points
            for i in range(1, n - 1):
                distance = (front[i + 1].objectives[m] - front[i - 1].objectives[m]) / obj_range
                front[i].crowding_distance += distance

    # Tournament selection for multi-objective optimization based on rank and crowding distance
    def tournament_select(self, population: List[MOIndividual]) -> MOIndividual:
        """
        An individual wins if:
        1. It has a lower (better) rank, OR
        2. Same rank but higher crowding distance (more diverse)
        """
        tournament_size = min(self.tournament_size, len(population))
        tournament = random.sample(population, tournament_size)

        # Sort by NSGA-II criteria (rank, then crowding distance)
        tournament.sort()  # Uses __lt__ which compares rank then crowding

        return tournament[0]

    # =========================================================================
    # EVALUATION
    # =========================================================================

    # Evaluate an individual on all tracks and set its objectives
    def evaluate_individual(self, individual: MOIndividual):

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

        # Calculate average objectives
        num_tracks = len(self.tracks)
        avg_progress = total_progress / num_tracks
        avg_speed = total_distance / total_time if total_time > 0 else 0.0
        tree_size = individual.total_size()

        # Set multi-objective fitness
        individual.set_objectives(avg_progress, avg_speed, tree_size)
        individual.laps_completed = total_laps

    # Evaluate all individuals in the population, optionally with visualization
    def evaluate_population(self, population: List[MOIndividual], generation: int = 0):
        if self.visualize and self.visualizer:
            self._evaluate_with_visualization(population, generation)
        else:
            for ind in population:
                if ind.objectives[0] == 0.0 and ind.objectives[1] == 0.0:
                    # Not yet evaluated
                    self.evaluate_individual(ind)

    # Initialize the visualizer if visualization is enabled
    def _init_visualizer(self):
        if self.visualize and self.visualizer is None:
            try:
                from visualization.trainer_viz import TrainingVisualizer
                self.visualizer = TrainingVisualizer()
            except ImportError as e:
                print(f"Warning: Could not load visualization: {e}")
                self.visualize = False

    # Evaluate the population with live visualization of cars on tracks
    def _evaluate_with_visualization(self, population: List[MOIndividual], generation: int):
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
                ind.set_objectives(avg_progress, avg_speed, tree_size)
                ind.laps_completed = r['laps']
                del ind._track_results

    # =========================================================================
    # MAIN EVOLUTION LOOP
    # =========================================================================
 
    # Create offspring population using crossover and mutation
    def create_offspring(self, population: List[MOIndividual]) -> List[MOIndividual]:

        offspring = []

        while len(offspring) < len(population):
            # Tournament selection
            parent1 = self.tournament_select(population)
            parent2 = self.tournament_select(population)

            # Crossover
            if random.random() < self.crossover_prob:
                child1, child2 = crossover_mo_individuals(parent1, parent2)
            else:
                child1 = parent1.copy()
                child2 = parent2.copy()

            # Mutation
            if random.random() < self.mutation_prob:
                child1 = mutate_mo_individual(child1)
            if random.random() < self.mutation_prob:
                child2 = mutate_mo_individual(child2)

            offspring.append(child1)
            if len(offspring) < len(population):
                offspring.append(child2)

        return offspring

    # Select next generation using NSGA-II selection
    def select_next_generation(self,
                                population: List[MOIndividual],
                                target_size: int) -> List[MOIndividual]:
        """
        Args:
            population: Combined parent + offspring population
            target_size: Desired population size

        Returns:
            New population of target_size
        """
        # Fast non-dominated sort
        fronts = self.fast_non_dominated_sort(population)

        # Calculate crowding distance for each front
        for front in fronts:
            self.calculate_crowding_distance(front)

        # Fill new population front by front
        new_population = []
        front_idx = 0

        while len(new_population) + len(fronts[front_idx]) <= target_size:
            new_population.extend(fronts[front_idx])
            front_idx += 1

            if front_idx >= len(fronts):
                break

        # If we need more individuals, take from next front by crowding distance
        if len(new_population) < target_size and front_idx < len(fronts):
            remaining = target_size - len(new_population)
            front = fronts[front_idx]

            # Sort by crowding distance (descending)
            front.sort(key=lambda x: x.crowding_distance, reverse=True)

            new_population.extend(front[:remaining])

        return new_population

    # Compute statistics for the current generation
    def compute_statistics(self, generation: int, elapsed_time: float) -> NSGA2Stats:
        fronts = self.fast_non_dominated_sort(self.population)
        # Count distinct individuals so the logged Pareto size matches the saved front
        front_sizes = [len(remove_duplicates(f)) for f in fronts]

        progress_values = [ind.objectives[0] for ind in self.population]
        speed_values = [ind.objectives[1] for ind in self.population]
        size_values = [-ind.objectives[2] for ind in self.population]  # Negate back

        return NSGA2Stats(
            generation=generation,
            num_fronts=len(fronts),
            front_sizes=front_sizes,
            best_progress=max(progress_values),
            best_speed=max(speed_values),
            min_tree_size=int(min(size_values)),
            avg_progress=sum(progress_values) / len(progress_values),
            avg_speed=sum(speed_values) / len(speed_values),
            avg_tree_size=sum(size_values) / len(size_values),
            time_seconds=elapsed_time
        )

    # Print generation progress to console
    def print_progress(self, stats: NSGA2Stats):
        print(
            f"Gen {stats.generation:3d}/{self.num_generations} | "
            f"Fronts: {stats.num_fronts:2d} | "
            f"Pareto: {stats.front_sizes[0]:3d} | "
            f"Progress: {stats.best_progress:.2f} | "
            f"Speed: {stats.best_speed:.2f} | "
            f"MinSize: {stats.min_tree_size:3d} | "
            f"Time: {stats.time_seconds:.1f}s"
        )

    # Get the Pareto-optimal front (rank 0 individuals), without duplicates
    def get_pareto_front(self) -> List[MOIndividual]:
        fronts = self.fast_non_dominated_sort(self.population)
        return remove_duplicates(fronts[0]) if fronts else []

    # Run the NSGA-II evolution process
    def run(self, callback: Callable = None) -> List[MOIndividual]:
        
        print("=" * 70)
        print("NSGA-II MULTI-OBJECTIVE EVOLUTION")
        print("=" * 70)
        print(f"Population: {self.population_size}")
        print(f"Generations: {self.num_generations}")
        print(f"Tracks: {self.tracks}")
        print(f"Objectives: Progress, Speed, -TreeSize (all MAXIMIZE)")
        print(f"Visualization: {'Enabled' if self.visualize else 'Disabled'}")
        if self.run_dir:
            print(f"Results dir: {self.run_dir}")
        print("=" * 70)

        # Initialize visualizer if enabled
        self._init_visualizer()

        # Initialize population
        print("Initializing population...")
        self.population = create_mo_initial_population(
            self.population_size,
            min_depth=2,
            max_depth=6
        )

        # Evaluate initial population
        print("Evaluating initial population...")
        self.evaluate_population(self.population, generation=0)

        # Initial sorting and crowding distance
        fronts = self.fast_non_dominated_sort(self.population)
        for front in fronts:
            self.calculate_crowding_distance(front)

        print("\nGeneration progress:")
        print("-" * 70)

        # Evolution loop
        for gen in range(self.num_generations + 1):
            start_time = time.time()

            if gen > 0:
                # Create offspring
                offspring = self.create_offspring(self.population)

                # Evaluate offspring
                self.evaluate_population(offspring, generation=gen)

                # Combine parent and offspring
                combined = self.population + offspring

                # Select next generation
                self.population = self.select_next_generation(
                    combined, self.population_size
                )

            elapsed = time.time() - start_time
            stats = self.compute_statistics(gen, elapsed)

            self.print_progress(stats)
            self._log_generation(stats)

            if callback:
                callback(gen, stats, self.get_pareto_front())

        # Final results
        pareto_front = self.get_pareto_front()

        print("-" * 70)
        print(f"\nEvolution complete!")
        print(f"Pareto front size: {len(pareto_front)}")
        print("\nPareto-optimal solutions:")
        for i, ind in enumerate(sorted(pareto_front, key=lambda x: -x.objectives[0])[:5]):
            print(f"  {i+1}. Progress: {ind.objectives[0]:.2f}, "
                  f"Speed: {ind.objectives[1]:.2f}, "
                  f"Size: {-ind.objectives[2]:.0f}")

        # Save Pareto front
        if self.run_dir:
            self._save_pareto_front(pareto_front)

        # Close visualizer
        if self.visualizer:
            self.visualizer.close()

        return pareto_front

    # Save Pareto front to file
    def _save_pareto_front(self, pareto_front: List[MOIndividual]):
        import pickle

        # Save as pickle
        pkl_path = os.path.join(self.run_dir, "pareto_front.pkl")
        with open(pkl_path, 'wb') as f:
            pickle.dump(pareto_front, f)

        # Save summary as CSV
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