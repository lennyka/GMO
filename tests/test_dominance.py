"""Pareto dominance (MOIndividual.dominates). All objectives are maximized."""
import pytest

from tests.helpers import make_ind


def test_better_in_all_objectives_dominates():
    a, b = make_ind(3, 3, -5), make_ind(1, 1, -10)
    assert a.dominates(b)
    assert not b.dominates(a)


def test_equal_in_some_better_in_one_dominates():
    a, b = make_ind(2, 2, -5), make_ind(2, 2, -6)
    assert a.dominates(b)
    assert not b.dominates(a)


def test_identical_points_do_not_dominate_each_other():
    a, b = make_ind(2, 2, -5), make_ind(2, 2, -5)
    assert not a.dominates(b)
    assert not b.dominates(a)


@pytest.mark.parametrize("pa, pb", [
    ((3, 1, -5), (1, 3, -5)),   # trade-off between progress and speed
    ((3, 3, -10), (1, 1, -5)),  # better driving but bigger tree
])
def test_trade_off_means_neither_dominates(pa, pb):
    a, b = make_ind(*pa), make_ind(*pb)
    assert not a.dominates(b)
    assert not b.dominates(a)


def test_individual_does_not_dominate_itself():
    a = make_ind(1, 2, -3)
    assert not a.dominates(a)


def test_set_objectives_negates_tree_size_so_smaller_trees_win():
    small, big = make_ind(0, 0, 0), make_ind(0, 0, 0)
    small.set_objectives(progress=1.0, speed=2.0, tree_size=5)
    big.set_objectives(progress=1.0, speed=2.0, tree_size=9)
    assert small.objectives == [1.0, 2.0, -5]
    assert small.dominates(big)
    assert not big.dominates(small)
