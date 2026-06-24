"""
Pareto Front Visualization for Multi-Objective GP.

This module provides visualization tools for analyzing Pareto fronts:
- 2D scatter plots (pairwise objectives)
- 3D scatter plot (all three objectives)
- Parallel coordinates plot
- Hypervolume evolution plot
"""

import os
from typing import List, Optional

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from mpl_toolkits.mplot3d import Axes3D
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not installed")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_pareto_front(pareto_front: List, output_dir: str = None, show: bool = True):
    """
    Plot 2D projections of the Pareto front.

    Creates three subplots:
    1. Progress vs Speed
    2. Progress vs Tree Size
    3. Speed vs Tree Size

    Args:
        pareto_front: List of MOIndividual objects
        output_dir: Directory to save plot (optional)
        show: Whether to display the plot
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib required for plotting")
        return

    if not pareto_front:
        print("Empty Pareto front")
        return

    # Extract objectives
    progress = [ind.objectives[0] for ind in pareto_front]
    speed = [ind.objectives[1] for ind in pareto_front]
    tree_size = [-ind.objectives[2] for ind in pareto_front]  # Negate back

    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Pareto Front - 2D Projections', fontsize=14, fontweight='bold')

    # Plot 1: Progress vs Speed
    ax1 = axes[0]
    scatter1 = ax1.scatter(progress, speed, c=tree_size, cmap='viridis_r',
                           s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax1.set_xlabel('Progress (laps)', fontsize=11)
    ax1.set_ylabel('Speed', fontsize=11)
    ax1.set_title('Progress vs Speed', fontsize=12)
    ax1.grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=ax1, label='Tree Size')

    # Plot 2: Progress vs Tree Size
    ax2 = axes[1]
    scatter2 = ax2.scatter(progress, tree_size, c=speed, cmap='plasma',
                           s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax2.set_xlabel('Progress (laps)', fontsize=11)
    ax2.set_ylabel('Tree Size (nodes)', fontsize=11)
    ax2.set_title('Progress vs Tree Size', fontsize=12)
    ax2.grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=ax2, label='Speed')

    # Plot 3: Speed vs Tree Size
    ax3 = axes[2]
    scatter3 = ax3.scatter(speed, tree_size, c=progress, cmap='coolwarm',
                           s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    ax3.set_xlabel('Speed', fontsize=11)
    ax3.set_ylabel('Tree Size (nodes)', fontsize=11)
    ax3.set_title('Speed vs Tree Size', fontsize=12)
    ax3.grid(True, alpha=0.3)
    plt.colorbar(scatter3, ax=ax3, label='Progress')

    plt.tight_layout()

    if output_dir:
        path = os.path.join(output_dir, 'pareto_front_2d.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_pareto_3d(pareto_front: List, output_dir: str = None, show: bool = True):
    """
    Plot 3D visualization of the Pareto front.

    Args:
        pareto_front: List of MOIndividual objects
        output_dir: Directory to save plot (optional)
        show: Whether to display the plot
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib required for plotting")
        return

    if not pareto_front:
        print("Empty Pareto front")
        return

    # Extract objectives
    progress = [ind.objectives[0] for ind in pareto_front]
    speed = [ind.objectives[1] for ind in pareto_front]
    tree_size = [-ind.objectives[2] for ind in pareto_front]

    # Create 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Color by dominance rank or just use progress for color
    colors = progress

    scatter = ax.scatter(progress, speed, tree_size,
                         c=colors, cmap='viridis',
                         s=60, alpha=0.8, edgecolors='black', linewidth=0.5)

    ax.set_xlabel('Progress (laps)', fontsize=11)
    ax.set_ylabel('Speed', fontsize=11)
    ax.set_zlabel('Tree Size', fontsize=11)
    ax.set_title('Pareto Front - 3D View', fontsize=14, fontweight='bold')

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
    cbar.set_label('Progress')

    # Highlight extreme points
    max_progress_idx = progress.index(max(progress))
    max_speed_idx = speed.index(max(speed))
    min_size_idx = tree_size.index(min(tree_size))

    ax.scatter([progress[max_progress_idx]], [speed[max_progress_idx]],
               [tree_size[max_progress_idx]], c='red', s=200, marker='*',
               label='Best Progress', edgecolors='black')
    ax.scatter([progress[max_speed_idx]], [speed[max_speed_idx]],
               [tree_size[max_speed_idx]], c='blue', s=200, marker='*',
               label='Best Speed', edgecolors='black')
    ax.scatter([progress[min_size_idx]], [speed[min_size_idx]],
               [tree_size[min_size_idx]], c='green', s=200, marker='*',
               label='Smallest Tree', edgecolors='black')

    ax.legend(loc='upper left')

    plt.tight_layout()

    if output_dir:
        path = os.path.join(output_dir, 'pareto_front_3d.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_parallel_coordinates(pareto_front: List, output_dir: str = None, show: bool = True):
    """
    Plot parallel coordinates visualization of Pareto front.

    Each solution is a line connecting its objective values.
    Good for visualizing trade-offs across many objectives.

    Args:
        pareto_front: List of MOIndividual objects
        output_dir: Directory to save plot (optional)
        show: Whether to display the plot
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib required for plotting")
        return

    if not pareto_front:
        print("Empty Pareto front")
        return

    # Extract and normalize objectives
    progress = np.array([ind.objectives[0] for ind in pareto_front])
    speed = np.array([ind.objectives[1] for ind in pareto_front])
    tree_size = np.array([-ind.objectives[2] for ind in pareto_front])

    # Normalize to [0, 1]
    def normalize(arr):
        if arr.max() == arr.min():
            return np.zeros_like(arr)
        return (arr - arr.min()) / (arr.max() - arr.min())

    progress_norm = normalize(progress)
    speed_norm = normalize(speed)
    size_norm = 1 - normalize(tree_size)  # Invert so higher = better (smaller tree)

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    x = [0, 1, 2]  # Objective positions
    labels = ['Progress\n(higher=better)', 'Speed\n(higher=better)', 'Simplicity\n(higher=smaller)']

    # Plot each solution as a line
    for i in range(len(pareto_front)):
        y = [progress_norm[i], speed_norm[i], size_norm[i]]
        color = plt.cm.viridis(progress_norm[i])
        ax.plot(x, y, color=color, alpha=0.5, linewidth=1.5)

    # Highlight best in each objective
    best_progress_idx = np.argmax(progress_norm)
    best_speed_idx = np.argmax(speed_norm)
    best_size_idx = np.argmax(size_norm)

    for idx, color, label in [(best_progress_idx, 'red', 'Best Progress'),
                               (best_speed_idx, 'blue', 'Best Speed'),
                               (best_size_idx, 'green', 'Simplest')]:
        y = [progress_norm[idx], speed_norm[idx], size_norm[idx]]
        ax.plot(x, y, color=color, alpha=1.0, linewidth=3, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Normalized Value', fontsize=11)
    ax.set_title('Pareto Front - Parallel Coordinates', fontsize=14, fontweight='bold')
    ax.set_ylim(-0.1, 1.1)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if output_dir:
        path = os.path.join(output_dir, 'pareto_parallel.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_evolution_history(csv_path: str, output_dir: str = None, show: bool = True):
    """
    Plot evolution history from CSV log file.

    Shows how objectives evolved over generations.

    Args:
        csv_path: Path to CSV history file
        output_dir: Directory to save plot (optional)
        show: Whether to display the plot
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib required for plotting")
        return

    import csv

    # Read CSV
    generations = []
    pareto_sizes = []
    best_progress = []
    best_speed = []
    min_tree_size = []

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            generations.append(int(row['generation']))
            pareto_sizes.append(int(row.get('pareto_front_size', row.get('num_fronts', 0))))
            best_progress.append(float(row['best_progress']))
            best_speed.append(float(row['best_speed']))
            min_tree_size.append(int(row['min_tree_size']))

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('NSGA-II Evolution History', fontsize=14, fontweight='bold')

    # Plot 1: Best Progress
    ax1 = axes[0, 0]
    ax1.plot(generations, best_progress, 'b-', linewidth=2, marker='o', markersize=4)
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Best Progress')
    ax1.set_title('Best Progress Over Generations')
    ax1.grid(True, alpha=0.3)

    # Plot 2: Best Speed
    ax2 = axes[0, 1]
    ax2.plot(generations, best_speed, 'g-', linewidth=2, marker='s', markersize=4)
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Best Speed')
    ax2.set_title('Best Speed Over Generations')
    ax2.grid(True, alpha=0.3)

    # Plot 3: Min Tree Size
    ax3 = axes[1, 0]
    ax3.plot(generations, min_tree_size, 'r-', linewidth=2, marker='^', markersize=4)
    ax3.set_xlabel('Generation')
    ax3.set_ylabel('Min Tree Size')
    ax3.set_title('Minimum Tree Size Over Generations')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Pareto Front Size
    ax4 = axes[1, 1]
    ax4.plot(generations, pareto_sizes, 'm-', linewidth=2, marker='d', markersize=4)
    ax4.set_xlabel('Generation')
    ax4.set_ylabel('Pareto Front Size')
    ax4.set_title('Pareto Front Size Over Generations')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_dir:
        path = os.path.join(output_dir, 'evolution_history.png')
        plt.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")

    if show:
        plt.show()
    else:
        plt.close()


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Test with mock data
    print("Testing Pareto visualization...")

    # Create mock Pareto front
    class MockIndividual:
        def __init__(self, progress, speed, size):
            self.objectives = [progress, speed, -size]

    pareto_front = [
        MockIndividual(0.8, 2.5, 20),
        MockIndividual(0.7, 3.0, 25),
        MockIndividual(0.6, 3.5, 15),
        MockIndividual(0.9, 2.0, 30),
        MockIndividual(0.5, 4.0, 10),
        MockIndividual(0.75, 2.8, 22),
        MockIndividual(0.85, 2.3, 28),
    ]

    # Plot
    plot_pareto_front(pareto_front)
    plot_pareto_3d(pareto_front)
    plot_parallel_coordinates(pareto_front)

    print("Done!")
