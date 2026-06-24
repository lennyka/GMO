"""
GP Evolution Engine.

This module implements the main evolutionary loop following the
standard GP algorithm (Koza) and Ebner & Tiede's approach:

1. Initialize population using ramped half-and-half
2. Evaluate all individuals on ALL tracks (average fitness)
3. For each generation:
   a. Select parents using tournament selection
   b. Apply crossover (swap subtrees between parents)
   c. Apply mutation (replace random subtree)
   d. Preserve elite individuals (best N individuals survive)
   e. Evaluate new population
   f. Log statistics
4. Return best individual

Key Parameters (from config.py):
- POPULATION_SIZE: Number of individuals
- NUM_GENERATIONS: Number of evolution cycles
- TOURNAMENT_SIZE: Selection pressure (larger = more selective)
- CROSSOVER_PROB: Probability of crossover (typically 0.7)
- MUTATION_PROB: Probability of mutation (typically 0.3)
- ELITISM: Number of best individuals to preserve
"""

import random
import time
import csv
import json
from datetime import datetime
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    POPULATION_SIZE, NUM_GENERATIONS,
    TOURNAMENT_SIZE, ELITISM,
    CROSSOVER_PROB, MUTATION_PROB,
    VERBOSE, LOG_INTERVAL
)
from gp.individual import (
    Individual, create_initial_population,
    crossover_individuals, mutate_individual
)
from simulation.simulator import Simulator
from simulation.track import get_track, get_all_tracks, TRACKS


@dataclass
class EvolutionStats:
    """Statistics for one generation."""
    generation: int
    best_fitness: float
    avg_fitness: float
    worst_fitness: float
    best_laps: int
    best_progress: float
    best_speed: float  # Speed of best individual (distance/time)
    avg_size: float
    time_seconds: float


class ResultsLogger:
    """
    Logs evolution results to CSV files for later analysis and plotting.

    Creates two files:
    - fitness_history.csv: Per-generation statistics
    - run_config.json: Configuration used for this run
    """

    # Initialization
    def __init__(self, output_dir: str = "results"):

        self.output_dir = output_dir
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(output_dir, f"run_{self.timestamp}")

        # Create output directory
        os.makedirs(self.run_dir, exist_ok=True)

        # CSV file path
        self.csv_path = os.path.join(self.run_dir, "fitness_history.csv")
        self.config_path = os.path.join(self.run_dir, "run_config.json")

        # Initialize CSV with headers
        self._init_csv()

    # Initialize CSV file with headers
    def _init_csv(self):
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'generation', 'best_fitness', 'avg_fitness', 'worst_fitness',
                'best_laps', 'best_progress', 'best_speed', 'avg_size', 'time_seconds'
            ])

    # Save configuration to JSON file
    def save_config(self, config: dict):
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2)

    # Log statistics for one generation
    def log_generation(self, stats: EvolutionStats):

        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                stats.generation,
                stats.best_fitness,
                stats.avg_fitness,
                stats.worst_fitness,
                stats.best_laps,
                stats.best_progress,
                stats.best_speed,
                stats.avg_size,
                stats.time_seconds
            ])

    # Get the path to this run's output directory
    def get_run_dir(self) -> str:
        return self.run_dir


class GPEvolution:
    """
    Main GP Evolution Engine.

    This class manages the entire evolutionary process:
    - Population initialization
    - Selection, crossover, and mutation
    - Fitness evaluation
    - Statistics tracking
    """

    def __init__(self,
                 population_size: int = POPULATION_SIZE,    # Number of individuals in population
                 num_generations: int = NUM_GENERATIONS,    # Number of generations to evolve
                 tournament_size: int = TOURNAMENT_SIZE,    # Tournament selection size
                 crossover_prob: float = CROSSOVER_PROB,    # Crossover probability
                 mutation_prob: float = MUTATION_PROB,      # Mutation probability
                 elitism: int = ELITISM,                    # Number of best individuals to preserve
                 tracks: List[str] = None,                  # List of track names to use
                 verbose: bool = VERBOSE,                   # Whether to print progress
                 visualize: bool = False,                   # Whether to show pygame visualization during training
                 log_results: bool = True):                 # Whether to log results to CSV files

        self.population_size = population_size
        self.num_generations = num_generations
        self.tournament_size = tournament_size
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.elitism = elitism
        self.verbose = verbose
        self.visualize = visualize
        self.log_results = log_results

        # Store track names for config
        self.track_names = tracks if tracks else TRACKS

        # Load tracks
        if tracks is None:
            self.tracks = get_all_tracks()
        else:
            self.tracks = [get_track(name) for name in tracks]

        # Create simulator
        self.simulator = Simulator()

        # Population and statistics
        self.population: List[Individual] = []
        self.best_individual: Optional[Individual] = None
        self.history: List[EvolutionStats] = []

        # Results logger (optional)
        self.logger: Optional[ResultsLogger] = None
        if self.log_results:
            self.logger = ResultsLogger()

        # Visualization (optional, lazy-loaded)
        self.visualizer = None

        # Callback for visualization (optional)
        self.generation_callback: Optional[Callable] = None

    # Create initial population using ramped half-and-half
    def initialize_population(self):
        if self.verbose:
            print(f"Initializing population of {self.population_size} individuals...")

        self.population = create_initial_population(self.population_size)

        if self.verbose:
            sizes = [ind.total_size() for ind in self.population]
            print(f"  Population created. Size range: {min(sizes)}-{max(sizes)} nodes")

    # Initialize pygame visualizer if needed
    def _init_visualizer(self):
        if self.visualize and self.visualizer is None:
            try:
                from visualization.trainer_viz import TrainingVisualizer
                self.visualizer = TrainingVisualizer()
            except ImportError as e:
                print(f"Warning: Could not load visualization: {e}")
                self.visualize = False

    # Save run configuration to logger
    def _save_config(self):
        if self.logger:
            config = {
                "population_size": self.population_size,
                "num_generations": self.num_generations,
                "tournament_size": self.tournament_size,
                "crossover_prob": self.crossover_prob,
                "mutation_prob": self.mutation_prob,
                "elitism": self.elitism,
                "tracks": self.track_names,
                "timestamp": self.logger.timestamp
            }
            self.logger.save_config(config)

    # Evaluate fitness of all individuals in the population
    def evaluate_population(self, generation: int = 0):

        # If visualization is enabled, evaluate with live display
        if self.visualize and self.visualizer:
            self._evaluate_with_visualization(generation)
        else:
            # Standard evaluation without visualization
            for individual in self.population:
                self.simulator.evaluate_on_all_tracks(individual, self.tracks)

    # Evaluate population with live pygame visualization
    def _evaluate_with_visualization(self, generation: int):
        from simulation.car import Car

        # Use first track for visualization
        track = self.tracks[0]

        # Create cars for all individuals
        cars = []
        for _ in self.population:
            car = Car()
            car.reset(track.start_pos, track.start_angle)
            cars.append(car)

        # Run simulation with visualization
        max_steps = 500  # Shorter for visualization
        step = 0

        while step < max_steps:
            # Check for quit event
            if not self.visualizer.handle_events():
                self.visualize = False
                break

            # Skip if paused
            if self.visualizer.is_paused():
                self.visualizer.render(track, cars, generation, 0, 0)
                continue

            # Update all cars
            alive_count = 0
            for i, (car, individual) in enumerate(zip(cars, self.population)):
                if car.alive:
                    # Get sensor data and actions
                    sensor_data = car.get_sensor_data(track)
                    steering, throttle, brake = individual.get_actions(sensor_data)

                    # Update car
                    car.update(steering, throttle, brake)
                    car.check_collision(track)

                    if car.alive:
                        alive_count += 1

            # Render
            best_fitness = max(ind.fitness for ind in self.population) if any(ind.fitness > 0 for ind in self.population) else 0
            avg_fitness = sum(ind.fitness for ind in self.population) / len(self.population) if self.population else 0
            self.visualizer.render(track, cars, generation, best_fitness, avg_fitness, alive_count)

            step += 1

            # End early if all cars dead
            if alive_count == 0:
                break

        # Now do proper full evaluation (without viz) to get accurate fitness
        for individual in self.population:
            self.simulator.evaluate_on_all_tracks(individual, self.tracks)

    # Select an individual using tournament selection
    def tournament_select(self) -> Individual:
        """
        Randomly choose TOURNAMENT_SIZE individuals and return the best one.
        This provides selection pressure while maintaining diversity.

        Returns:
            The winner of the tournament
        """
        # Adapt tournament size if population is smaller
        actual_tournament_size = min(self.tournament_size, len(self.population))

        # Randomly select tournament participants
        tournament = random.sample(self.population, actual_tournament_size)

        # Return the one with highest fitness
        return max(tournament, key=lambda ind: ind.fitness)

    # Select two parents for reproduction
    def select_parents(self) -> Tuple[Individual, Individual]:

        parent1 = self.tournament_select()
        parent2 = self.tournament_select()

        # Make sure we don't select the same individual twice
        attempts = 0
        while parent2 is parent1 and attempts < 10:
            parent2 = self.tournament_select()
            attempts += 1

        return parent1, parent2

    # Create offspring from two parents using crossover and mutation
    def create_offspring(self, parent1: Individual, parent2: Individual) -> List[Individual]:

        offspring = []

        # ---------------------------------------------------------
        # CROSSOVER
        # With probability CROSSOVER_PROB, perform subtree crossover
        # ---------------------------------------------------------
        if random.random() < self.crossover_prob:
            child1, child2 = crossover_individuals(parent1, parent2)
            offspring = [child1, child2]
        else:
            # No crossover - just copy parents
            offspring = [parent1.copy(), parent2.copy()]

        # ---------------------------------------------------------
        # MUTATION
        # With probability MUTATION_PROB, mutate each offspring
        # ---------------------------------------------------------
        for i in range(len(offspring)):
            if random.random() < self.mutation_prob:
                offspring[i] = mutate_individual(offspring[i])

        return offspring

    # Get the elite individuals (best N) from current population
    def get_elite(self) -> List[Individual]:

        # Sort by fitness (descending)
        sorted_pop = sorted(self.population, key=lambda ind: ind.fitness, reverse=True)

        # Return copies of the elite
        return [ind.copy() for ind in sorted_pop[:self.elitism]]

    # Create the next generation through selection and reproduction
    def evolve_generation(self) -> List[Individual]:

        new_population = []

        # ---------------------------------------------------------
        # ELITISM: Preserve best individuals unchanged
        # ---------------------------------------------------------
        elite = self.get_elite()
        new_population.extend(elite)

        # ---------------------------------------------------------
        # FILL REST OF POPULATION through reproduction
        # ---------------------------------------------------------
        while len(new_population) < self.population_size:
            # Select parents
            parent1, parent2 = self.select_parents()

            # Create offspring
            offspring = self.create_offspring(parent1, parent2)

            # Add offspring to new population
            for child in offspring:
                if len(new_population) < self.population_size:
                    new_population.append(child)

        return new_population

    # Compute statistics for the current generation
    def compute_statistics(self, generation: int, elapsed_time: float) -> EvolutionStats:

        fitnesses = [ind.fitness for ind in self.population]
        sizes = [ind.total_size() for ind in self.population]

        best_ind = max(self.population, key=lambda ind: ind.fitness)

        return EvolutionStats(
            generation=generation,
            best_fitness=max(fitnesses),
            avg_fitness=sum(fitnesses) / len(fitnesses),
            worst_fitness=min(fitnesses),
            best_laps=best_ind.laps_completed,
            best_progress=best_ind.avg_progress,
            best_speed=best_ind.avg_speed,
            avg_size=sum(sizes) / len(sizes),
            time_seconds=elapsed_time
        )

    # Print generation statistics
    def print_progress(self, stats: EvolutionStats):
        # Format progress info (now can be > 1.0 for multiple laps)
        if stats.best_laps > 0:
            # Show laps + fraction (e.g., "2.35 laps" for 2 laps + 35% of third)
            lap_str = f"{stats.best_progress:.2f} laps"
        else:
            # Show as percentage for less than 1 lap
            lap_str = f"{stats.best_progress:.1%} progress"

        print(
            f"Gen {stats.generation:3d}/{self.num_generations} | "
            f"Best: {stats.best_fitness:8.1f} | "
            f"Avg: {stats.avg_fitness:8.1f} | "
            f"{lap_str:15} | "
            f"Speed: {stats.best_speed:4.2f} | "
            f"Size: {stats.avg_size:5.1f} | "
            f"Time: {stats.time_seconds:.1f}s"
        )

    # Run the full evolutionary process
    def run(self, callback: Callable = None) -> Individual:
        
        if self.verbose:
            print("=" * 70)
            print("STARTING GP EVOLUTION")
            print("=" * 70)
            print(f"Population: {self.population_size}")
            print(f"Generations: {self.num_generations}")
            print(f"Tracks: {[t.name for t in self.tracks]}")
            print(f"Visualization: {'Enabled' if self.visualize else 'Disabled'}")
            print(f"Logging: {'Enabled' if self.log_results else 'Disabled'}")
            if self.logger:
                print(f"Results dir: {self.logger.get_run_dir()}")
            print("=" * 70)

        # ---------------------------------------------------------
        # Initialize visualization and logging
        # ---------------------------------------------------------
        self._init_visualizer()
        self._save_config()

        # ---------------------------------------------------------
        # STEP 1: Initialize population
        # ---------------------------------------------------------
        self.initialize_population()

        # ---------------------------------------------------------
        # STEP 2: Evaluate initial population
        # ---------------------------------------------------------
        if self.verbose:
            print("\nEvaluating initial population...")

        start_time = time.time()
        self.evaluate_population(generation=0)
        elapsed = time.time() - start_time

        # Compute and store initial statistics
        stats = self.compute_statistics(0, elapsed)
        self.history.append(stats)

        # Log to file
        if self.logger:
            self.logger.log_generation(stats)

        # Track best individual
        self.best_individual = max(self.population, key=lambda ind: ind.fitness).copy()

        if self.verbose:
            print("\nGeneration progress:")
            print("-" * 70)
            self.print_progress(stats)

        # ---------------------------------------------------------
        # STEP 3: Main evolution loop
        # ---------------------------------------------------------
        for generation in range(1, self.num_generations + 1):
            gen_start = time.time()

            # Create next generation
            self.population = self.evolve_generation()

            # Evaluate new population (with optional visualization)
            self.evaluate_population(generation=generation)

            # Compute statistics
            elapsed = time.time() - gen_start
            stats = self.compute_statistics(generation, elapsed)
            self.history.append(stats)

            # Log to file
            if self.logger:
                self.logger.log_generation(stats)

            # Update best individual
            gen_best = max(self.population, key=lambda ind: ind.fitness)
            if gen_best.fitness > self.best_individual.fitness:
                self.best_individual = gen_best.copy()

            # Print progress
            if self.verbose and generation % LOG_INTERVAL == 0:
                self.print_progress(stats)

            # Call callback if provided
            if callback:
                callback(generation, self.population, self.best_individual)

        # ---------------------------------------------------------
        # STEP 4: Cleanup visualization
        # ---------------------------------------------------------
        if self.visualizer:
            self.visualizer.close()

        # ---------------------------------------------------------
        # STEP 5: Final summary
        # ---------------------------------------------------------
        if self.verbose:
            print("-" * 70)
            print("\nEVOLUTION COMPLETE!")
            print(f"\nBest individual:")
            print(f"  Fitness: {self.best_individual.fitness:.2f}")
            print(f"  Laps: {self.best_individual.laps_completed}")
            print(f"  Progress: {self.best_individual.avg_progress:.1%}")
            print(f"\n  Steering: {self.best_individual.steering_tree}")
            print(f"  Throttle: {self.best_individual.throttle_tree}")
            if self.logger:
                print(f"\n  Results saved to: {self.logger.get_run_dir()}")
            print("=" * 70)

        return self.best_individual

    # Get fitness history for plotting
    def get_fitness_history(self) -> Tuple[List[float], List[float]]:

        best = [s.best_fitness for s in self.history]
        avg = [s.avg_fitness for s in self.history]
        return best, avg