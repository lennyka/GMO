"""
Multi-Objective Genetic Programming for Car Racing.

This module implements NSGA-II (Non-dominated Sorting Genetic Algorithm II)
for evolving car controllers with multiple objectives:
- Objective 1: Maximize distance/progress
- Objective 2: Maximize speed (distance/time)
- Objective 3: Minimize tree size (complexity)

Two implementations are provided:
1. nsga2.py - NSGA-II from scratch (educational)
2. nsga2_deap.py - NSGA-II using DEAP library (production)
"""

from .nsga2 import NSGA2Evolution
from .mo_individual import MOIndividual

__all__ = ['NSGA2Evolution', 'MOIndividual']
