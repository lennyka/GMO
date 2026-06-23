"""
Simulator for GP Car Racing.

This module handles:
- Running a single car on a track
- Tracking progress, laps, and collisions
- Computing fitness scores

Fitness Function Design:
========================
The fitness function has multiple components to guide evolution:

1. PROGRESS SCORE (0-1000 points):
   - Rewards how far the car travels along the track
   - Helps early evolution when cars can't complete laps yet

2. LAP BONUS (10000 points per lap):
   - Huge reward for completing laps
   - Encourages evolution to prioritize lap completion

3. SPEED BONUS:
   - Rewards faster average speed
   - Helps differentiate between cars that complete laps

4. MULTI-TRACK EVALUATION:
   - Cars are tested on ALL 5 tracks
   - Final fitness = average across tracks
   - Prevents overfitting to a single track (key insight from paper)
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    MAX_STEPS_PER_EVALUATION, STUCK_TIMEOUT,
    FITNESS_PROGRESS_WEIGHT, FITNESS_LAP_BONUS,
    FITNESS_SPEED_WEIGHT, FITNESS_LAP_TIME_BONUS,
    TRACKS_TO_USE
)
from simulation.car import Car
from simulation.track import Track, get_track, get_all_tracks


@dataclass
class SimulationResult:
    """
    Results from running one car on one track.

    This captures all the information needed to compute fitness
    and analyze car behavior.
    """
    # Progress tracking
    max_progress: float = 0.0           # Furthest progress along track (0.0 to 1.0)
    total_distance: float = 0.0         # Total distance traveled in pixels
    laps_completed: int = 0             # Number of full laps completed

    # Time tracking
    steps_alive: int = 0                # How many steps before crash/timeout
    best_lap_steps: int = 999999        # Fastest lap time in steps

    # Speed metrics
    avg_speed: float = 0.0              # Average velocity while alive

    # Status
    crashed: bool = False               # Did car go off track?
    timed_out: bool = False             # Did simulation reach max steps?
    stuck: bool = False                 # Did car get stuck (no progress)?

    # Track info
    track_name: str = ""                # Name of the track


@dataclass
class Simulator:
    """
    Runs car simulations and computes fitness.

    The simulator handles:
    - Running a GP individual on a track
    - Tracking progress using checkpoints
    - Detecting lap completion
    - Computing fitness scores
    """

    def evaluate(self,
                 individual,
                 track: Track,
                 max_steps: int = MAX_STEPS_PER_EVALUATION) -> SimulationResult:
        """
        Evaluate an individual on a single track.

        This is the core simulation loop:
        1. Reset car to track start
        2. For each step:
           a. Get sensor data
           b. Get actions from GP trees
           c. Update car physics
           d. Check for collision
           e. Track progress and laps
        3. Return results

        Args:
            individual: The GP individual to evaluate
            track: The track to run on
            max_steps: Maximum simulation steps

        Returns:
            SimulationResult with all metrics
        """
        # Initialize result
        result = SimulationResult(track_name=track.name)

        # Create and reset car
        car = Car()
        car.reset(track.start_pos, track.start_angle)

        # Progress tracking
        last_progress = 0.0
        max_checkpoint_idx = 0
        lap_start_step = 0
        stuck_counter = 0

        # Speed tracking
        total_speed = 0.0

        # =================================================================
        # MAIN SIMULATION LOOP
        # =================================================================
        for step in range(max_steps):
            # ---------------------------------------------------------
            # 1. GET SENSOR DATA
            # This is what the GP trees "see"
            # ---------------------------------------------------------
            sensor_data = car.get_sensor_data(track)

            # ---------------------------------------------------------
            # 2. GET ACTIONS FROM GP CONTROLLER
            # The GP trees output steering, throttle, and brake commands
            # ---------------------------------------------------------
            steering, throttle, brake = individual.get_actions(sensor_data)

            # ---------------------------------------------------------
            # 3. UPDATE CAR PHYSICS
            # Apply steering, throttle, and brake to move the car
            # ---------------------------------------------------------
            car.update(steering, throttle, brake)

            # ---------------------------------------------------------
            # 4. CHECK FOR COLLISION
            # If car goes off track, simulation ends
            # ---------------------------------------------------------
            if car.check_collision(track):
                result.crashed = True
                result.steps_alive = step
                break

            # ---------------------------------------------------------
            # 5. TRACK PROGRESS
            # Calculate how far along the track the car has traveled
            # Progress is within current lap (0.0 to 1.0)
            # ---------------------------------------------------------
            progress, checkpoint_idx = track.get_progress(car.get_position())

            # Calculate total progress including completed laps
            # Each lap adds 1.0, current progress is fraction of current lap
            current_lap_progress = result.laps_completed + progress

            # Update maximum progress (now accounts for multiple laps)
            if current_lap_progress > result.max_progress:
                result.max_progress = current_lap_progress
                stuck_counter = 0  # Reset stuck counter on progress
            else:
                stuck_counter += 1

            # ---------------------------------------------------------
            # 6. DETECT LAP COMPLETION
            # A lap is completed when checkpoint index wraps around
            # (goes from high to low, crossing the start/finish line)
            # ---------------------------------------------------------
            num_checkpoints = len(track.checkpoints)

            # Detect wrap-around (crossed start/finish)
            # This happens when we go from a high checkpoint to a low one
            if (checkpoint_idx < num_checkpoints // 4 and
                max_checkpoint_idx > num_checkpoints * 3 // 4):
                # Completed a lap!
                result.laps_completed += 1
                lap_time = step - lap_start_step

                # Track best lap time
                if lap_time < result.best_lap_steps:
                    result.best_lap_steps = lap_time

                lap_start_step = step
                max_checkpoint_idx = checkpoint_idx  # Reset for next lap

            # Update max checkpoint (but handle wrap-around)
            if checkpoint_idx > max_checkpoint_idx or checkpoint_idx < num_checkpoints // 4:
                if not (max_checkpoint_idx > num_checkpoints * 3 // 4 and
                        checkpoint_idx < num_checkpoints // 4):
                    max_checkpoint_idx = checkpoint_idx

            # ---------------------------------------------------------
            # 7. CHECK FOR STUCK
            # If no progress for STUCK_TIMEOUT steps, end simulation
            # ---------------------------------------------------------
            if stuck_counter >= STUCK_TIMEOUT:
                result.stuck = True
                result.steps_alive = step
                break

            # ---------------------------------------------------------
            # 8. ACCUMULATE METRICS
            # ---------------------------------------------------------
            total_speed += car.velocity
            result.total_distance += car.velocity
            result.steps_alive = step

            last_progress = progress

        else:
            # Loop completed without break = timed out
            result.timed_out = True
            result.steps_alive = max_steps

        # =================================================================
        # CALCULATE FINAL METRICS
        # =================================================================
        if result.steps_alive > 0:
            result.avg_speed = total_speed / result.steps_alive

        return result

    def calculate_fitness(self, result: SimulationResult) -> float:
        """
        Convert simulation result to a fitness score.

        Fitness Design Philosophy:
        - PRIORITIZE DISTANCE over speed (cars that go far are better)
        - Only reward speed AFTER completing a lap
        - Reward survival (staying alive longer = more chances to progress)
        - Light penalty for not moving (but don't punish careful driving)

        Fitness Components:
        1. Progress score: How far along the track (PRIMARY - 0-1000 points)
        2. Survival bonus: Reward for staying alive longer
        3. Lap bonus: Big reward for completing laps
        4. Speed/Time bonus: ONLY if lap completed (conditional)
        5. Stuck penalty: Light penalty only for truly stuck cars

        Args:
            result: SimulationResult from evaluate()

        Returns:
            Fitness score (higher is better)
        """
        fitness = 0.0

        # ---------------------------------------------------------
        # COMPONENT 1: Progress Score (0-1000 points) - PRIMARY
        # This is the MAIN fitness component
        # Rewards traveling further along the track
        # Critical for early evolution when cars can't complete laps
        # ---------------------------------------------------------
        progress_score = result.max_progress * FITNESS_PROGRESS_WEIGHT
        fitness += progress_score

        # ---------------------------------------------------------
        # COMPONENT 2: Survival Bonus (up to 200 points)
        # Rewards staying alive longer
        # This encourages careful driving over reckless speed
        # ---------------------------------------------------------
        max_steps = MAX_STEPS_PER_EVALUATION
        survival_ratio = result.steps_alive / max_steps
        survival_bonus = survival_ratio * 200  # Up to 200 points for staying alive
        fitness += survival_bonus

        # ---------------------------------------------------------
        # COMPONENT 3: Lap Completion Bonus (10000 per lap)
        # Huge bonus for completing laps - this is the ultimate goal
        # Multiple laps give multiple bonuses
        # ---------------------------------------------------------
        lap_bonus = result.laps_completed * FITNESS_LAP_BONUS
        fitness += lap_bonus

        # ---------------------------------------------------------
        # COMPONENT 4: Speed & Time Bonus - ONLY IF LAP COMPLETED
        # We only reward speed AFTER proving the car can complete a lap
        # This prevents evolution from selecting "go fast and crash" strategies
        # ---------------------------------------------------------
        if result.laps_completed > 0:
            # Speed bonus (only for lap completers)
            speed_bonus = result.avg_speed * FITNESS_SPEED_WEIGHT
            fitness += speed_bonus

            # Lap time bonus (faster laps = more points)
            if result.best_lap_steps < 999999:
                # Normalize by typical lap time (~500 steps)
                time_bonus = FITNESS_LAP_TIME_BONUS * (500 / result.best_lap_steps)
                fitness += time_bonus

        # ---------------------------------------------------------
        # COMPONENT 5: Stuck/Idle Penalty (LIGHT)
        # Only penalize cars that truly don't move at all
        # We don't want to punish careful, slow driving
        # ---------------------------------------------------------
        MIN_ACCEPTABLE_SPEED = 0.3  # Lower threshold - only penalize truly stuck
        if result.avg_speed < MIN_ACCEPTABLE_SPEED:
            # Light penalty for not moving
            speed_ratio = result.avg_speed / MIN_ACCEPTABLE_SPEED
            stuck_penalty = 200 * (1 - speed_ratio)  # Reduced from 500 to 200
            fitness -= stuck_penalty

        return max(0.0, fitness)  # Don't allow negative fitness

    def evaluate_on_all_tracks(self, individual, tracks: List[Track] = None) -> float:
        """
        Evaluate an individual on multiple tracks and return average fitness.

        This is the main fitness function used during evolution.
        Testing on multiple tracks prevents overfitting to a single track.

        Args:
            individual: The GP individual to evaluate
            tracks: List of tracks to test on (default: all tracks)

        Returns:
            Average fitness across all tracks
        """
        if tracks is None:
            tracks = [get_track(name) for name in TRACKS_TO_USE]

        total_fitness = 0.0
        total_laps = 0
        total_progress = 0.0
        total_distance = 0.0
        total_time = 0
        best_lap_time = 999999

        for track in tracks:
            # Run simulation on this track
            result = self.evaluate(individual, track)

            # Calculate fitness for this track
            fitness = self.calculate_fitness(result)
            total_fitness += fitness

            # Accumulate stats for the individual
            total_laps += result.laps_completed
            total_progress += result.max_progress
            total_distance += result.total_distance
            total_time += result.steps_alive

            # Track best lap time
            if result.best_lap_steps < best_lap_time:
                best_lap_time = result.best_lap_steps

        # Calculate averages
        num_tracks = len(tracks)
        avg_fitness = total_fitness / num_tracks

        # Calculate average speed (distance / time)
        avg_speed = total_distance / total_time if total_time > 0 else 0.0

        # Store stats in individual for later analysis
        individual.fitness = avg_fitness
        individual.laps_completed = total_laps
        individual.avg_progress = total_progress / num_tracks
        individual.avg_speed = avg_speed
        individual.best_lap_time = best_lap_time if best_lap_time < 999999 else 0

        return avg_fitness

    def run_with_callback(self,
                          individual,
                          track: Track,
                          callback,
                          max_steps: int = MAX_STEPS_PER_EVALUATION) -> SimulationResult:
        """
        Run simulation with a callback for visualization.

        The callback is called each step with (car, step, sensor_data).
        This allows real-time visualization of the simulation.

        Args:
            individual: The GP individual to evaluate
            track: The track to run on
            callback: Function called each step: callback(car, step, sensor_data)
            max_steps: Maximum simulation steps

        Returns:
            SimulationResult with all metrics
        """
        result = SimulationResult(track_name=track.name)

        car = Car()
        car.reset(track.start_pos, track.start_angle)

        last_progress = 0.0
        max_checkpoint_idx = 0
        lap_start_step = 0
        stuck_counter = 0
        total_speed = 0.0

        for step in range(max_steps):
            sensor_data = car.get_sensor_data(track)

            # Call visualization callback
            callback(car, step, sensor_data)

            steering, throttle, brake = individual.get_actions(sensor_data)
            car.update(steering, throttle, brake)

            if car.check_collision(track):
                result.crashed = True
                result.steps_alive = step
                break

            progress, checkpoint_idx = track.get_progress(car.get_position())

            # Calculate total progress including completed laps
            current_lap_progress = result.laps_completed + progress

            if current_lap_progress > result.max_progress:
                result.max_progress = current_lap_progress
                stuck_counter = 0
            else:
                stuck_counter += 1

            num_checkpoints = len(track.checkpoints)
            if (checkpoint_idx < num_checkpoints // 4 and
                max_checkpoint_idx > num_checkpoints * 3 // 4):
                result.laps_completed += 1
                lap_time = step - lap_start_step
                if lap_time < result.best_lap_steps:
                    result.best_lap_steps = lap_time
                lap_start_step = step
                max_checkpoint_idx = checkpoint_idx

            if checkpoint_idx > max_checkpoint_idx or checkpoint_idx < num_checkpoints // 4:
                if not (max_checkpoint_idx > num_checkpoints * 3 // 4 and
                        checkpoint_idx < num_checkpoints // 4):
                    max_checkpoint_idx = checkpoint_idx

            if stuck_counter >= STUCK_TIMEOUT:
                result.stuck = True
                result.steps_alive = step
                break

            total_speed += car.velocity
            result.total_distance += car.velocity
            result.steps_alive = step

        else:
            result.timed_out = True
            result.steps_alive = max_steps

        if result.steps_alive > 0:
            result.avg_speed = total_speed / result.steps_alive

        return result


# =============================================================================
# TESTING
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("TESTING SIMULATOR")
    print("=" * 60)

    # Import Individual for testing
    from gp.individual import create_random_individual

    # Create simulator
    sim = Simulator()

    # Create a random individual
    print("\n1. Creating random individual...")
    individual = create_random_individual()
    print(f"   {repr(individual)}")

    # Test on single track
    print("\n2. Testing on oval track...")
    track = get_track("oval")
    result = sim.evaluate(individual, track)

    print(f"   Track: {result.track_name}")
    print(f"   Progress: {result.max_progress:.1%}")
    print(f"   Laps: {result.laps_completed}")
    print(f"   Steps alive: {result.steps_alive}")
    print(f"   Avg speed: {result.avg_speed:.2f}")
    print(f"   Crashed: {result.crashed}")
    print(f"   Stuck: {result.stuck}")

    fitness = sim.calculate_fitness(result)
    print(f"   Fitness: {fitness:.2f}")

    # Test on all tracks
    print("\n3. Testing on all tracks...")
    avg_fitness = sim.evaluate_on_all_tracks(individual)
    print(f"   Average fitness: {avg_fitness:.2f}")
    print(f"   Total laps: {individual.laps_completed}")
    print(f"   Avg progress: {individual.avg_progress:.1%}")

    # Test multiple random individuals
    print("\n4. Testing 10 random individuals...")
    fitnesses = []
    for i in range(10):
        ind = create_random_individual()
        fit = sim.evaluate_on_all_tracks(ind)
        fitnesses.append(fit)
        print(f"   Individual {i+1}: fitness={fit:.2f}, laps={ind.laps_completed}")

    print(f"\n   Best fitness: {max(fitnesses):.2f}")
    print(f"   Avg fitness: {sum(fitnesses)/len(fitnesses):.2f}")
    print(f"   Worst fitness: {min(fitnesses):.2f}")

    print("\n" + "=" * 60)
    print("Simulator tests complete!")
