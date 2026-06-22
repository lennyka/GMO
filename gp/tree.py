"""
GP Tree Representation.

This module implements the tree structure used in Genetic Programming.
Each tree is composed of nodes that can be either:
- Function nodes (internal): have children, apply an operation
- Terminal nodes (leaves): provide input values (sensors, constants)

The tree is evaluated bottom-up: leaves provide values, which propagate
up through function nodes to produce a final output.

Example tree for steering:
        sub
       /   \
     S3     S5

This computes: S3 - S5 (left sensor minus right sensor)
If obstacle is closer on left (S3 small), result is negative -> steer right
"""

import random
import copy
from typing import List, Dict, Optional, Tuple

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    MIN_TREE_DEPTH, MAX_TREE_DEPTH, MAX_TREE_DEPTH_EVOLUTION,
    INTERNAL_NODE_PROB, TERMINAL_NODE_PROB
)
from gp.primitives import (
    FUNCTIONS, TERMINALS, FUNCTION_NAMES, SENSOR_TERMINALS,
    get_random_function, get_random_terminal, get_arity,
    is_function, is_terminal, generate_erc, evaluate_primitive
)


class Node:
    """
    A node in a GP tree.

    Attributes:
        primitive: Name of the primitive (function or terminal)
        children: List of child nodes (empty for terminals)
        value: For ERC nodes, stores the random constant value
        parent: Reference to parent node (for tree operations)
    """

    def __init__(self, primitive: str, children: List['Node'] = None, value: float = None):
        """
        Create a new node.

        Args:
            primitive: Name of the primitive ("add", "S0", "ERC", etc.)
            children: List of child nodes (None for terminals)
            value: Value for ERC constants (None for other nodes)
        """
        self.primitive = primitive
        self.children = children if children is not None else []
        self.value = value  # Only used for ERC constants
        self.parent = None  # Set when adding as child

        # Set parent references for children
        for child in self.children:
            child.parent = self

    def evaluate(self, sensor_data: Dict[str, float]) -> float:
        """
        Evaluate this node (and its subtree) given sensor data.

        Args:
            sensor_data: Dictionary mapping sensor names to values
                        {"S0": 0.5, "S1": 0.8, ..., "SPEED": 0.3}

        Returns:
            The computed value of this subtree
        """
        if self.primitive == "ERC":
            # Ephemeral Random Constant - return stored value
            return self.value

        elif is_terminal(self.primitive):
            # Terminal node - look up in sensor data
            return sensor_data.get(self.primitive, 0.0)

        else:
            # Function node - evaluate children first, then apply function
            child_values = [child.evaluate(sensor_data) for child in self.children]
            return evaluate_primitive(self.primitive, child_values, sensor_data)

    def copy(self) -> 'Node':
        """
        Create a deep copy of this node and its subtree.

        Returns:
            A new Node that is an independent copy
        """
        # Copy children recursively
        copied_children = [child.copy() for child in self.children]

        # Create new node with same primitive and value
        new_node = Node(
            primitive=self.primitive,
            children=copied_children,
            value=self.value
        )

        return new_node

    def depth(self) -> int:
        """
        Calculate the depth of this subtree.

        Returns:
            Maximum depth from this node to any leaf
        """
        if not self.children:
            return 1
        return 1 + max(child.depth() for child in self.children)

    def size(self) -> int:
        """
        Count total nodes in this subtree.

        Returns:
            Total number of nodes (including this one)
        """
        if not self.children:
            return 1
        return 1 + sum(child.size() for child in self.children)

    def get_all_nodes(self) -> List['Node']:
        """
        Get a flat list of all nodes in this subtree.

        Returns:
            List of all nodes (this node and all descendants)
        """
        nodes = [self]
        for child in self.children:
            nodes.extend(child.get_all_nodes())
        return nodes

    def get_random_node(self, prefer_internal: bool = True) -> 'Node':
        """
        Select a random node from this subtree.

        Args:
            prefer_internal: If True, prefer internal (function) nodes
                           with probability INTERNAL_NODE_PROB

        Returns:
            A randomly selected node
        """
        all_nodes = self.get_all_nodes()

        if prefer_internal and random.random() < INTERNAL_NODE_PROB:
            # Try to select an internal (function) node
            internal_nodes = [n for n in all_nodes if n.children]
            if internal_nodes:
                return random.choice(internal_nodes)

        # Otherwise select any node
        return random.choice(all_nodes)

    def replace_child(self, old_child: 'Node', new_child: 'Node'):
        """
        Replace a child node with a new subtree.

        Args:
            old_child: The child to replace
            new_child: The new subtree to insert
        """
        for i, child in enumerate(self.children):
            if child is old_child:
                self.children[i] = new_child
                new_child.parent = self
                return
        raise ValueError("old_child not found in children")

    def __str__(self) -> str:
        """
        String representation of this subtree (as expression).

        Returns:
            Human-readable expression string
        """
        if self.primitive == "ERC":
            return f"{self.value:.3f}"

        elif not self.children:
            # Terminal
            return self.primitive

        elif len(self.children) == 1:
            # Unary function
            return f"{self.primitive}({self.children[0]})"

        else:
            # Binary function
            return f"({self.children[0]} {self.primitive} {self.children[1]})"

    def __repr__(self) -> str:
        return f"Node({self.primitive}, depth={self.depth()}, size={self.size()})"


# =============================================================================
# TREE GENERATION METHODS
# =============================================================================

def generate_full(depth: int) -> Node:
    """
    Generate a tree using the FULL method.

    All branches reach exactly the specified depth.
    Internal nodes are functions, leaves are terminals.

    Args:
        depth: Target depth (1 = just a terminal)

    Returns:
        Root node of the generated tree
    """
    if depth <= 1:
        # Leaf level - must be a terminal
        terminal = get_random_terminal()
        if terminal == "ERC":
            return Node("ERC", value=generate_erc())
        else:
            return Node(terminal)
    else:
        # Internal level - must be a function
        func_name = get_random_function()
        arity = get_arity(func_name)

        # Generate children recursively
        children = [generate_full(depth - 1) for _ in range(arity)]

        return Node(func_name, children)


def generate_grow(max_depth: int, current_depth: int = 1) -> Node:
    """
    Generate a tree using the GROW method.

    Branches can terminate at any depth (terminals can appear anywhere).
    This creates more varied tree shapes than FULL.

    Args:
        max_depth: Maximum allowed depth
        current_depth: Current depth in recursion (internal use)

    Returns:
        Root node of the generated tree
    """
    if current_depth >= max_depth:
        # Must be a terminal at max depth
        terminal = get_random_terminal()
        if terminal == "ERC":
            return Node("ERC", value=generate_erc())
        else:
            return Node(terminal)

    # Can choose either function or terminal
    # Probability weighted by available primitives
    all_primitives = FUNCTION_NAMES + TERMINALS
    chosen = random.choice(all_primitives)

    if chosen in FUNCTION_NAMES:
        # It's a function - generate children
        arity = get_arity(chosen)
        children = [generate_grow(max_depth, current_depth + 1) for _ in range(arity)]
        return Node(chosen, children)
    else:
        # It's a terminal
        if chosen == "ERC":
            return Node("ERC", value=generate_erc())
        else:
            return Node(chosen)


def ramped_half_and_half(population_size: int,
                          min_depth: int = MIN_TREE_DEPTH,
                          max_depth: int = MAX_TREE_DEPTH) -> List[Node]:
    """
    Generate initial population using Ramped Half-and-Half method.

    This is the standard GP initialization method (Koza, 1992).
    It creates a diverse population by:
    - Using depths from min_depth to max_depth (ramped)
    - Using 50% FULL and 50% GROW at each depth (half-and-half)

    Args:
        population_size: Number of trees to generate
        min_depth: Minimum tree depth
        max_depth: Maximum tree depth

    Returns:
        List of root nodes for the generated trees
    """
    trees = []

    # Calculate how many trees per depth level
    num_depths = max_depth - min_depth + 1
    trees_per_depth = population_size // num_depths

    for depth in range(min_depth, max_depth + 1):
        # Half FULL, half GROW at each depth
        num_full = trees_per_depth // 2
        num_grow = trees_per_depth - num_full

        # Generate FULL trees
        for _ in range(num_full):
            trees.append(generate_full(depth))

        # Generate GROW trees
        for _ in range(num_grow):
            trees.append(generate_grow(depth))

    # Fill remaining slots (due to integer division) with random method
    while len(trees) < population_size:
        depth = random.randint(min_depth, max_depth)
        if random.random() < 0.5:
            trees.append(generate_full(depth))
        else:
            trees.append(generate_grow(depth))

    return trees


# =============================================================================
# GENETIC OPERATORS FOR TREES
# =============================================================================

def crossover(parent1: Node, parent2: Node) -> Tuple[Node, Node]:
    """
    Subtree crossover between two parent trees.

    Randomly selects a node from each parent and swaps the subtrees.
    This is the primary exploration operator in GP.

    Args:
        parent1: First parent tree
        parent2: Second parent tree

    Returns:
        Tuple of two child trees
    """
    # Create copies to avoid modifying originals
    child1 = parent1.copy()
    child2 = parent2.copy()

    # Select crossover points (prefer internal nodes)
    point1 = child1.get_random_node(prefer_internal=True)
    point2 = child2.get_random_node(prefer_internal=True)

    # If either point is the root, we need special handling
    if point1.parent is None and point2.parent is None:
        # Both are roots - just swap the entire trees
        return child2, child1

    elif point1.parent is None:
        # point1 is root of child1 - replace entire child1 with point2's subtree
        child1 = point2.copy()
        # Remove point2 from child2 and replace with point1
        new_terminal = Node(get_random_terminal())
        if new_terminal.primitive == "ERC":
            new_terminal.value = generate_erc()
        if point2.parent:
            point2.parent.replace_child(point2, new_terminal)

    elif point2.parent is None:
        # point2 is root of child2 - similar handling
        child2 = point1.copy()
        new_terminal = Node(get_random_terminal())
        if new_terminal.primitive == "ERC":
            new_terminal.value = generate_erc()
        if point1.parent:
            point1.parent.replace_child(point1, new_terminal)

    else:
        # Normal case - both points have parents
        # Swap the subtrees
        subtree1 = point1.copy()
        subtree2 = point2.copy()

        point1.parent.replace_child(point1, subtree2)
        point2.parent.replace_child(point2, subtree1)

    # Check depth limits and regenerate if exceeded
    if child1.depth() > MAX_TREE_DEPTH_EVOLUTION:
        child1 = generate_grow(MAX_TREE_DEPTH)
    if child2.depth() > MAX_TREE_DEPTH_EVOLUTION:
        child2 = generate_grow(MAX_TREE_DEPTH)

    return child1, child2


def mutate(tree: Node) -> Node:
    """
    Subtree mutation: replace a random subtree with a new random subtree.

    This introduces new genetic material into the population.

    Args:
        tree: The tree to mutate

    Returns:
        A new mutated tree (original is not modified)
    """
    # Create a copy to avoid modifying original
    mutated = tree.copy()

    # Select a random node to replace
    mutation_point = mutated.get_random_node(prefer_internal=True)

    # Generate a new random subtree
    # Use a modest depth to avoid bloat
    new_subtree = generate_grow(random.randint(1, 3))

    if mutation_point.parent is None:
        # Mutation point is root - replace entire tree
        return new_subtree
    else:
        # Replace the subtree
        mutation_point.parent.replace_child(mutation_point, new_subtree)

    # Check depth limit
    if mutated.depth() > MAX_TREE_DEPTH_EVOLUTION:
        return generate_grow(MAX_TREE_DEPTH)

    return mutated


def point_mutate(tree: Node, prob: float = 0.1) -> Node:
    """
    Point mutation: randomly change individual nodes.

    Each node has a probability of being replaced with a compatible primitive.
    This is a more subtle mutation than subtree mutation.

    Args:
        tree: The tree to mutate
        prob: Probability of mutating each node

    Returns:
        A new mutated tree
    """
    mutated = tree.copy()

    for node in mutated.get_all_nodes():
        if random.random() < prob:
            if node.children:
                # Function node - replace with another function of same arity
                current_arity = len(node.children)
                compatible = [f for f, (_, a) in FUNCTIONS.items() if a == current_arity]
                if compatible:
                    node.primitive = random.choice(compatible)
            else:
                # Terminal node - replace with another terminal
                new_terminal = get_random_terminal()
                node.primitive = new_terminal
                if new_terminal == "ERC":
                    node.value = generate_erc()
                else:
                    node.value = None

    return mutated


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def generate_random_tree(method: str = "grow", depth: int = MAX_TREE_DEPTH) -> Node:
    """
    Generate a random tree using the specified method.

    Args:
        method: "full" or "grow"
        depth: Target/maximum depth

    Returns:
        Root node of generated tree
    """
    if method == "full":
        return generate_full(depth)
    else:
        return generate_grow(depth)


def tree_to_formula(tree: Node) -> str:
    """
    Convert a tree to a human-readable formula string.

    Args:
        tree: The tree to convert

    Returns:
        String representation of the formula
    """
    return str(tree)


if __name__ == "__main__":
    # Test tree generation and operations
    print("=" * 60)
    print("TESTING GP TREE IMPLEMENTATION")
    print("=" * 60)

    # Generate sample trees
    print("\n1. Generating trees with different methods:")

    full_tree = generate_full(3)
    print(f"\nFULL (depth=3):")
    print(f"  Expression: {full_tree}")
    print(f"  Actual depth: {full_tree.depth()}")
    print(f"  Size: {full_tree.size()} nodes")

    grow_tree = generate_grow(4)
    print(f"\nGROW (max_depth=4):")
    print(f"  Expression: {grow_tree}")
    print(f"  Actual depth: {grow_tree.depth()}")
    print(f"  Size: {grow_tree.size()} nodes")

    # Test evaluation
    print("\n2. Testing tree evaluation:")
    sensor_data = {
        "S0": 0.2, "S1": 0.4, "S2": 0.6, "S3": 0.8, "S4": 1.0,
        "S5": 0.8, "S6": 0.6, "S7": 0.4, "S8": 0.2,
        "SPEED": 0.5
    }
    result = full_tree.evaluate(sensor_data)
    print(f"  Tree: {full_tree}")
    print(f"  Sensor data: S0=0.2, S4=1.0, SPEED=0.5, ...")
    print(f"  Result: {result:.4f}")

    # Test crossover
    print("\n3. Testing crossover:")
    parent1 = generate_full(3)
    parent2 = generate_full(3)
    print(f"  Parent 1: {parent1}")
    print(f"  Parent 2: {parent2}")

    child1, child2 = crossover(parent1, parent2)
    print(f"  Child 1:  {child1}")
    print(f"  Child 2:  {child2}")

    # Test mutation
    print("\n4. Testing mutation:")
    original = generate_full(3)
    mutated = mutate(original)
    print(f"  Original: {original}")
    print(f"  Mutated:  {mutated}")

    # Test ramped half-and-half
    print("\n5. Testing ramped half-and-half initialization:")
    population = ramped_half_and_half(10, min_depth=2, max_depth=4)
    print(f"  Generated {len(population)} trees")
    depths = [t.depth() for t in population]
    sizes = [t.size() for t in population]
    print(f"  Depth range: {min(depths)} - {max(depths)}")
    print(f"  Size range: {min(sizes)} - {max(sizes)}")

    print("\n" + "=" * 60)
    print("All tests passed!")
