"""
Plotting utilities for GP Car Racing.

Creates matplotlib plots from evolution results:
- Fitness over generations (best, average, worst)
- Tree size over generations
- Lap completion progress

Usage:
    python -m visualization.plots results/run_20231215_143022

Or from code:
    from visualization.plots import plot_results
    plot_results("results/run_20231215_143022")
"""

import os
import csv
import json
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

# Load results from a run directory
def load_results(run_dir: str) -> Tuple[Dict, List[Dict]]:

    # Load config
    config_path = os.path.join(run_dir, "run_config.json")
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Load fitness history
    csv_path = os.path.join(run_dir, "fitness_history.csv")
    generations = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            generations.append({
                'generation': int(row['generation']),
                'best_fitness': float(row['best_fitness']),
                'avg_fitness': float(row['avg_fitness']),
                'worst_fitness': float(row['worst_fitness']),
                'best_laps': int(row['best_laps']),
                'best_progress': float(row['best_progress']),
                'avg_size': float(row['avg_size']),
                'time_seconds': float(row['time_seconds'])
            })

    return config, generations

# Plotting functions for fitness, progress, tree size, and time per generation
def plot_fitness(generations: List[Dict], save_path: Optional[str] = None,
                 show: bool = True) -> plt.Figure:

    gens = [g['generation'] for g in generations]
    best = [g['best_fitness'] for g in generations]
    avg = [g['avg_fitness'] for g in generations]
    worst = [g['worst_fitness'] for g in generations]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(gens, best, 'g-', linewidth=2, label='Best Fitness')
    ax.plot(gens, avg, 'b-', linewidth=1.5, label='Average Fitness')
    ax.plot(gens, worst, 'r--', linewidth=1, alpha=0.7, label='Worst Fitness')

    # Fill between best and worst
    ax.fill_between(gens, worst, best, alpha=0.1, color='blue')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Fitness', fontsize=12)
    ax.set_title('Fitness Evolution Over Generations', fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved fitness plot to: {save_path}")

    if show:
        plt.show()

    return fig

# Plot best progress and laps over generations
def plot_progress(generations: List[Dict], save_path: Optional[str] = None,
                  show: bool = True) -> plt.Figure:

    gens = [g['generation'] for g in generations]
    progress = [g['best_progress'] * 100 for g in generations]  # Convert to percentage
    laps = [g['best_laps'] for g in generations]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Progress plot
    ax1.plot(gens, progress, 'b-', linewidth=2)
    ax1.set_ylabel('Best Progress (%)', fontsize=12)
    ax1.set_title('Track Progress Over Generations', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 105)

    # Laps plot
    ax2.bar(gens, laps, color='green', alpha=0.7)
    ax2.set_xlabel('Generation', fontsize=12)
    ax2.set_ylabel('Laps Completed', fontsize=12)
    ax2.set_title('Best Laps Completed Per Generation', fontsize=14)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved progress plot to: {save_path}")

    if show:
        plt.show()

    return fig

# Plot average tree size over generations
def plot_tree_size(generations: List[Dict], save_path: Optional[str] = None,
                   show: bool = True) -> plt.Figure:

    gens = [g['generation'] for g in generations]
    sizes = [g['avg_size'] for g in generations]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(gens, sizes, 'purple', linewidth=2)
    ax.fill_between(gens, 0, sizes, alpha=0.2, color='purple')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Average Tree Size (nodes)', fontsize=12)
    ax.set_title('Average Tree Size Over Generations', fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved tree size plot to: {save_path}")

    if show:
        plt.show()

    return fig

# Plot time per generation
def plot_time(generations: List[Dict], save_path: Optional[str] = None,
              show: bool = True) -> plt.Figure:

    gens = [g['generation'] for g in generations]
    times = [g['time_seconds'] for g in generations]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(gens, times, color='orange', alpha=0.7)
    ax.axhline(y=sum(times)/len(times), color='red', linestyle='--',
               label=f'Average: {sum(times)/len(times):.2f}s')

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel('Time (seconds)', fontsize=12)
    ax.set_title('Time Per Generation', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved time plot to: {save_path}")

    if show:
        plt.show()

    return fig

# Generate all plots for a run
def plot_all(run_dir: str, save: bool = True, show: bool = True):

    print(f"Loading results from: {run_dir}")
    config, generations = load_results(run_dir)

    print(f"\nRun Configuration:")
    print(f"  Population: {config.get('population_size', 'N/A')}")
    print(f"  Generations: {config.get('num_generations', 'N/A')}")
    print(f"  Tracks: {config.get('tracks', 'N/A')}")

    # Generate plots
    fitness_path = os.path.join(run_dir, "fitness_plot.png") if save else None
    progress_path = os.path.join(run_dir, "progress_plot.png") if save else None
    size_path = os.path.join(run_dir, "tree_size_plot.png") if save else None
    time_path = os.path.join(run_dir, "time_plot.png") if save else None

    plot_fitness(generations, fitness_path, show=False)
    plot_progress(generations, progress_path, show=False)
    plot_tree_size(generations, size_path, show=False)
    plot_time(generations, time_path, show=False)

    if show:
        plt.show()

    print(f"\nAll plots generated!")
    if save:
        print(f"Saved to: {run_dir}")

# Plot all results for a run
def plot_results(run_dir: str):
    plot_all(run_dir, save=True, show=True)