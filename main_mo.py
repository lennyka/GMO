"""
Main entry point for Multi-Objective GP Car Racing.

This script runs NSGA-II evolution to evolve car controllers
with multiple objectives:
- Maximize progress (distance traveled)
- Maximize speed
- Minimize tree size (complexity)

Usage:
    # Run NSGA-II from scratch
    python main_mo.py --pop 50 --gen 20 --tracks oval

    # Run DEAP version
    python main_mo.py --pop 50 --gen 20 --deap

    # Compare both implementations
    python main_mo.py --pop 30 --gen 10 --compare

    # Plot Pareto front from previous run
    python main_mo.py --plot results/nsga2_20260623_120000

    # Replay a solution from Pareto front
    python main_mo.py --replay results/nsga2_20260623_120000 --solution 0
"""

import argparse
import pickle
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gp_mo.nsga2 import NSGA2Evolution
from visualization.pareto_viz import plot_pareto_front, plot_pareto_3d


def run_nsga2_scratch(args):
    """Run NSGA-II from scratch implementation."""
    print("\n" + "=" * 70)
    print("Running NSGA-II (from scratch)")
    print("=" * 70)

    nsga2 = NSGA2Evolution(
        population_size=args.pop,
        num_generations=args.gen,
        tracks=args.tracks,
        log_results=not args.no_log,
        visualize=args.viz
    )

    pareto_front = nsga2.run()
    return pareto_front, nsga2.run_dir


def run_nsga2_deap(args):
    """Run NSGA-II using DEAP."""
    try:
        from gp_mo.nsga2_deap import NSGA2DEAP
    except ImportError as e:
        print(f"Error: {e}")
        print("Install DEAP with: pip install deap")
        return None, None

    print("\n" + "=" * 70)
    print("Running NSGA-II (DEAP)")
    print("=" * 70)

    nsga2 = NSGA2DEAP(
        population_size=args.pop,
        num_generations=args.gen,
        tracks=args.tracks,
        log_results=not args.no_log,
        visualize=args.viz
    )

    pareto_front = nsga2.run()
    return pareto_front, nsga2.run_dir


def compare_implementations(args):
    """Compare scratch vs DEAP implementations."""
    print("\n" + "=" * 70)
    print("COMPARING NSGA-II IMPLEMENTATIONS")
    print("=" * 70)

    # Run scratch version
    print("\n[1/2] Running from-scratch implementation...")
    pareto_scratch, dir_scratch = run_nsga2_scratch(args)

    # Run DEAP version
    print("\n[2/2] Running DEAP implementation...")
    pareto_deap, dir_deap = run_nsga2_deap(args)

    # Compare results
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)

    if pareto_scratch:
        print(f"\nFrom Scratch:")
        print(f"  Pareto front size: {len(pareto_scratch)}")
        print(f"  Best progress: {max(ind.objectives[0] for ind in pareto_scratch):.2f}")
        print(f"  Best speed: {max(ind.objectives[1] for ind in pareto_scratch):.2f}")

    if pareto_deap:
        print(f"\nDEAP:")
        print(f"  Pareto front size: {len(pareto_deap)}")
        print(f"  Best progress: {max(ind.objectives[0] for ind in pareto_deap):.2f}")
        print(f"  Best speed: {max(ind.objectives[1] for ind in pareto_deap):.2f}")

    return pareto_scratch, pareto_deap


def plot_results(results_dir):
    """Plot Pareto front from saved results."""
    # Load Pareto front
    pkl_path = os.path.join(results_dir, "pareto_front.pkl")

    if not os.path.exists(pkl_path):
        print(f"Error: {pkl_path} not found")
        return

    with open(pkl_path, 'rb') as f:
        pareto_front = pickle.load(f)

    print(f"Loaded Pareto front with {len(pareto_front)} solutions")

    # Generate plots
    plot_pareto_front(pareto_front, results_dir)
    plot_pareto_3d(pareto_front, results_dir)

    print(f"Plots saved to {results_dir}")


def replay_solution(results_dir, solution_idx):
    """Replay a solution from the Pareto front."""
    from visualization.renderer import Renderer
    from simulation.track import get_track
    from simulation.car import Car

    # Load Pareto front
    pkl_path = os.path.join(results_dir, "pareto_front.pkl")

    if not os.path.exists(pkl_path):
        print(f"Error: {pkl_path} not found")
        return

    with open(pkl_path, 'rb') as f:
        pareto_front = pickle.load(f)

    # Sort by progress
    pareto_front = sorted(pareto_front, key=lambda x: -x.objectives[0])

    if solution_idx >= len(pareto_front):
        print(f"Error: Solution index {solution_idx} out of range (max: {len(pareto_front) - 1})")
        return

    individual = pareto_front[solution_idx]
    print(f"Replaying solution {solution_idx}:")
    print(f"  Progress: {individual.objectives[0]:.2f}")
    print(f"  Speed: {individual.objectives[1]:.2f}")
    print(f"  Tree size: {-individual.objectives[2]:.0f}")

    # Replay on tracks
    import pygame
    from config import WINDOW_WIDTH, WINDOW_HEIGHT

    # Create renderer (it initializes pygame internally)
    renderer = Renderer(WINDOW_WIDTH, WINDOW_HEIGHT)

    for track_name in ["oval", "chicane"]:
        print(f"\nTrack: {track_name} (Press SPACE for next, ESC to quit)")
        track = get_track(track_name)

        car = Car()
        car.reset(track.start_pos, track.start_angle)

        step = 0
        max_steps = 1000
        next_track = False

        while renderer.running and step < max_steps and car.alive and not next_track:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    renderer.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        renderer.running = False
                    elif event.key == pygame.K_SPACE:
                        next_track = True

            # Get actions from individual
            sensor_data = car.get_sensor_data(track)
            steering, throttle, brake = individual.get_actions(sensor_data)
            car.update(steering, throttle, brake)
            car.check_collision(track)

            # Draw
            renderer.draw_track(track)
            renderer.draw_car(car, (0, 255, 0), draw_sensors=True)

            # Info text
            info = f"Track: {track_name} | Step: {step} | Speed: {car.velocity:.1f} | Progress: {individual.objectives[0]:.2f}"
            text = renderer.font.render(info, True, (255, 255, 255))
            renderer.screen.blit(text, (10, 10))

            renderer.update()
            step += 1

        if not renderer.running:
            break

    renderer.close()


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Objective GP Car Racing with NSGA-II",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Evolution parameters
    parser.add_argument("--pop", type=int, default=50,
                        help="Population size (default: 50)")
    parser.add_argument("--gen", type=int, default=20,
                        help="Number of generations (default: 20)")
    parser.add_argument("--tracks", nargs="+",
                        default=["oval", "chicane"],
                        help="Tracks to use (default: oval chicane)")

    # Implementation choice
    parser.add_argument("--deap", action="store_true",
                        help="Use DEAP implementation instead of scratch")
    parser.add_argument("--compare", action="store_true",
                        help="Run both implementations and compare")

    # Output options
    parser.add_argument("--no-log", action="store_true",
                        help="Disable results logging")
    parser.add_argument("--viz", action="store_true",
                        help="Enable live visualization during training")

    # Post-run options
    parser.add_argument("--plot", type=str, metavar="DIR",
                        help="Plot Pareto front from results directory")
    parser.add_argument("--replay", type=str, metavar="DIR",
                        help="Replay solution from results directory")
    parser.add_argument("--solution", type=int, default=0,
                        help="Solution index to replay (default: 0 = best progress)")

    args = parser.parse_args()

    # Handle post-run options
    if args.plot:
        plot_results(args.plot)
        return

    if args.replay:
        replay_solution(args.replay, args.solution)
        return

    # Run evolution
    if args.compare:
        compare_implementations(args)
    elif args.deap:
        pareto_front, run_dir = run_nsga2_deap(args)
    else:
        pareto_front, run_dir = run_nsga2_scratch(args)

    # Show summary
    if pareto_front and run_dir:
        print("\n" + "=" * 70)
        print("EVOLUTION COMPLETE")
        print("=" * 70)
        print(f"Results saved to: {run_dir}")
        print(f"\nTo plot results:")
        print(f"  python main_mo.py --plot {run_dir}")
        print(f"\nTo replay best solution:")
        print(f"  python main_mo.py --replay {run_dir} --solution 0")


if __name__ == "__main__":
    main()
