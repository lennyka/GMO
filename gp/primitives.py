"""
GP Primitives for Car Racing Controller.

This module defines all the building blocks (primitives) that can be used
to construct GP expression trees. Following Ebner & Tiede's approach:

- Terminal nodes (arity 0): Sensors, speed, and random constants
- Function nodes (arity 1-2): Mathematical operations

The trees will output values in range [-1, 1] for throttle and [0, 1] for steering and breaking.
"""

import random
import math
from typing import Callable, Dict, Any

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ERC_MIN, ERC_MAX, NUM_SENSORS


# =============================================================================
# FUNCTION PRIMITIVES (Internal Nodes)
# Each function has a name, arity (number of arguments), and implementation
# =============================================================================


def add(a: float, b: float) -> float:
    return a + b

def sub(a: float, b: float) -> float:
    return a - b


def mul(a: float, b: float) -> float:
    return a * b


def protected_div(a: float, b: float) -> float:
    if abs(b) < 1e-10:
        return 1.0
    return a / b


def neg(a: float) -> float:
    return -a


def abs_val(a: float) -> float:
    return abs(a)


def max2(a: float, b: float) -> float:
    return max(a, b)


def min2(a: float, b: float) -> float:
    return min(a, b)


# =============================================================================
# FUNCTION REGISTRY
# Maps function names to (function, arity) pairs
# =============================================================================

FUNCTIONS: Dict[str, tuple] = {
    # Arithmetic operations (arity 2)
    "add": (add, 2),
    "sub": (sub, 2),
    "mul": (mul, 2),
    "div": (protected_div, 2),

    # Comparison operations (arity 2)
    "max": (max2, 2),
    "min": (min2, 2),

    # Unary operations (arity 1)
    "neg": (neg, 1),
    "abs": (abs_val, 1),
}

# List of function names for random selection
FUNCTION_NAMES = list(FUNCTIONS.keys())


# =============================================================================
# TERMINAL PRIMITIVES (Leaf Nodes)
# These are the inputs to the GP tree
# =============================================================================

# Sensor terminal names: S0, S1, S2, ..., S8
# Each sensor returns distance to track boundary (normalized 0-1)
SENSOR_TERMINALS = [f"S{i}" for i in range(NUM_SENSORS)]

# Speed terminal: returns current car speed (normalized 0-1)
SPEED_TERMINAL = "SPEED"

# Ephemeral Random Constant: a random value generated once per node
ERC_TERMINAL = "ERC"

# All terminal types
TERMINALS = SENSOR_TERMINALS + [SPEED_TERMINAL, ERC_TERMINAL]

# Get primitive by name
def get_primitive(name: str) -> tuple:
    """
    Args:
        name: The primitive name (e.g., "add", "S0", "ERC")

    Returns:
        For functions: (function, arity)
        For terminals: (None, 0)
    """
    if name in FUNCTIONS:
        return FUNCTIONS[name]
    else:
        # Terminals have arity 0
        return (None, 0)

# Get the arity of a primitive
def get_arity(name: str) -> int:

    if name in FUNCTIONS:
        return FUNCTIONS[name][1]
    return 0  # Terminals have arity 0

# Check if a primitive is a function (internal node)
def is_function(name: str) -> bool:

    return name in FUNCTIONS

# Check if a primitive is a terminal (leaf node)
def is_terminal(name: str) -> bool:
    return name in TERMINALS

# Get a random function
def get_random_function() -> str:
    return random.choice(FUNCTION_NAMES)

# Get a random terminal
def get_random_terminal() -> str:
    return random.choice(TERMINALS)

# Generate an Ephemeral Random Constant (ERC) 
def generate_erc() -> float:
    """
    ERCs are random constants that are generated once when the node
    is created and remain constant throughout the tree's lifetime.
    """
    return random.uniform(ERC_MIN, ERC_MAX)


# Evaluate a primitive given its name, arguments, and sensor data
def evaluate_primitive(name: str, args: list, sensor_data: Dict[str, float]) -> float:
    """
    Args:
        name: The primitive name
        args: List of evaluated child values (for functions)
        sensor_data: Dictionary mapping sensor names to values
                    {"S0": 0.5, "S1": 0.8, ..., "SPEED": 0.3}

    Returns:
        The computed value
    """
    if name in FUNCTIONS:
        # It's a function - apply it to the arguments
        func, arity = FUNCTIONS[name]
        if arity == 1:
            return func(args[0])
        else:  # arity == 2
            return func(args[0], args[1])

    elif name in SENSOR_TERMINALS:
        # It's a sensor - look up value in sensor_data
        return sensor_data.get(name, 0.0)

    elif name == SPEED_TERMINAL:
        # It's the speed sensor
        return sensor_data.get("SPEED", 0.0)

    elif name == ERC_TERMINAL:
        # ERCs should have their value stored in the node, not here
        # This should not be called for ERC (value is in node.value)
        raise ValueError("ERC should be evaluated using node.value, not this function")

    else:
        raise ValueError(f"Unknown primitive: {name}")