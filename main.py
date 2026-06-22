"""
GP Car Racing - Main Entry Point

Evolve car controllers using Genetic Programming.
Based on Ebner & Tiede's paper "Evolving Driving Controllers using Genetic Programming"

Usage:
    python main.py                          # Run with defaults
    python main.py --pop 200 --gen 100      # Custom population and generations
    python main.py --no-viz                 # Run without visualization
    python main.py --tracks oval chicane    # Use specific tracks
    python main.py --replay                 # Replay best individual after evolution

Controls (during visualization):
    SPACE: Pause/Resume
    S: Toggle sensors
    +/-: Speed up/slow down
    ESC: Quit
"""

import argparse
import sys
import os
import pickle
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    POPULATION_SIZE, NUM_GENERATIONS,
    TRACKS_TO_USE, WINDOW_WIDTH, WINDOW_HEIGHT
)
from gp.evolution import GPEvolution
from gp.individual import Individual
from simulation.track import get_track, get_all_tracks, TRACKS
from simulation.simulator import Simulator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evolve car controllers using Genetic Programming",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                        Run with default settings
  python main.py --pop 50 --gen 30      Quick test run
  python main.py --viz                  Enable live visualization during training
  python main.py --tracks oval          Train on single track
  python main.py --replay               Replay best individual after training
  python main.py --plot results/run_*   Generate plots from saved results
        """
    )

    parser.add_argument(
        "--pop", type=int, default=POPULATION_SIZE,
        help=f"Population size (default: {POPULATION_SIZE})"
    )

    parser.add_argument(
        "--gen", type=int, default=NUM_GENERATIONS,
        help=f"Number of generations (default: {NUM_GENERATIONS})"
    )

    parser.add_argument(
        "--tracks", nargs="+", default=TRACKS_TO_USE,
        choices=TRACKS,
        help=f"Tracks to use for training (default: all)"
    )

    parser.add_argument(
        "--viz", action="store_true",
        help="Enable live visualization during training (slower but visual feedback)"
    )

    parser.add_argument(
        "--no-log", action="store_true",
        help="Disable results logging to CSV"
    )

    parser.add_argument(
        "--replay", action="store_true",
        help="Replay best individual on all tracks after evolution"
    )

    parser.add_argument(
        "--save", type=str, default="best_individual.pkl",
        help="File to save best individual (default: best_individual.pkl)"
    )

    parser.add_argument(
        "--load", type=str, default=None,
        help="Load and replay a saved individual (skips evolution)"
    )

    parser.add_argument(
        "--plot", type=str, default=None,
        help="Generate plots from a saved results directory (e.g., results/run_20231215_143022)"
    )

    return parser.parse_args()


def run_evolution(args) -> Individual:
    """
    Run the GP evolution process.

    Args:
        args: Command line arguments

    Returns:
        Best evolved individual
    """
    print("=" * 70)
    print("GP CAR RACING - GENETIC PROGRAMMING EVOLUTION")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Population size: {args.pop}")
    print(f"  Generations: {args.gen}")
    print(f"  Tracks: {args.tracks}")
    print(f"  Live Visualization: {'Enabled' if args.viz else 'Disabled'}")
    print(f"  Results Logging: {'Disabled' if args.no_log else 'Enabled'}")
    print("=" * 70)

    # Create evolution engine
    gp = GPEvolution(
        population_size=args.pop,
        num_generations=args.gen,
        tracks=args.tracks,
        verbose=True,
        visualize=args.viz,
        log_results=not args.no_log
    )

    # Run evolution
    start_time = time.time()
    best = gp.run()
    elapsed = time.time() - start_time

    print(f"\nTotal evolution time: {elapsed:.1f} seconds")

    # Save best individual
    if args.save:
        with open(args.save, 'wb') as f:
            pickle.dump(best, f)
        print(f"Best individual saved to: {args.save}")

    return best, gp


def replay_individual(individual: Individual, tracks: list):
    """
    Replay an individual on tracks with visualization.

    Args:
        individual: The GP individual to replay
        tracks: List of track names to replay on
    """
    try:
        from visualization.renderer import ReplayVisualizer
    except ImportError:
        print("Pygame not available for visualization.")
        return

    print("\n" + "=" * 70)
    print("REPLAYING BEST INDIVIDUAL")
    print("=" * 70)
    print("\nControls:")
    print("  SPACE: Pause/Resume")
    print("  S: Toggle sensors")
    print("  +/-: Speed up/slow down")
    print("  ESC: Quit")
    print("=" * 70)

    visualizer = ReplayVisualizer()

    for track_name in tracks:
        print(f"\nReplaying on track: {track_name}")
        track = get_track(track_name)

        if not visualizer.replay(individual, track, max_steps=2000):
            break  # Window closed

    visualizer.close()


def load_individual(filepath: str) -> Individual:
    """
    Load a saved individual from file.

    Args:
        filepath: Path to the pickle file

    Returns:
        Loaded Individual
    """
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def print_individual_info(individual: Individual):
    """Print detailed information about an individual."""
    print("\n" + "=" * 70)
    print("BEST INDIVIDUAL DETAILS")
    print("=" * 70)
    print(f"\nFitness: {individual.fitness:.2f}")
    print(f"Total laps: {individual.laps_completed}")
    print(f"Average progress: {individual.avg_progress:.1%}")
    print(f"\nSteering tree ({individual.steering_tree.size()} nodes):")
    print(f"  {individual.steering_tree}")
    print(f"\nThrottle tree ({individual.throttle_tree.size()} nodes):")
    print(f"  {individual.throttle_tree}")
    print("=" * 70)


def test_individual(individual: Individual, tracks: list):
    """
    Test an individual on tracks and print results.

    Args:
        individual: The GP individual to test
        tracks: List of track names
    """
    print("\n" + "=" * 70)
    print("TESTING INDIVIDUAL ON ALL TRACKS")
    print("=" * 70)

    simulator = Simulator()

    for track_name in tracks:
        track = get_track(track_name)
        result = simulator.evaluate(individual, track)
        fitness = simulator.calculate_fitness(result)

        print(f"\n{track_name}:")
        print(f"  Progress: {result.max_progress:.1%}")
        print(f"  Laps: {result.laps_completed}")
        print(f"  Steps alive: {result.steps_alive}")
        print(f"  Avg speed: {result.avg_speed:.2f}")
        print(f"  Fitness: {fitness:.2f}")
        if result.crashed:
            print(f"  Status: CRASHED")
        elif result.stuck:
            print(f"  Status: STUCK")
        elif result.timed_out:
            print(f"  Status: COMPLETED (timeout)")


def main():
    """Main entry point."""
    args = parse_args()

    # If plotting results from a saved run
    if args.plot:
        from visualization.plots import plot_results
        print(f"Generating plots from: {args.plot}")
        plot_results(args.plot)
        return

    # If loading a saved individual
    if args.load:
        print(f"Loading individual from: {args.load}")
        individual = load_individual(args.load)
        print_individual_info(individual)
        test_individual(individual, args.tracks)

        if args.replay:
            replay_individual(individual, args.tracks)
        return

    # Run evolution
    best, gp = run_evolution(args)

    # Print best individual details
    print_individual_info(best)

    # Test on all tracks
    test_individual(best, args.tracks)

    # Replay if requested
    if args.replay:
        replay_individual(best, args.tracks)


if __name__ == "__main__":
    main()
