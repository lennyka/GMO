"""Non-dominated sorting and crowding distance in the from-scratch NSGA-II."""
import math

import pytest

from gp_mo.nsga2 import NSGA2Evolution
from tests.helpers import make_ind


@pytest.fixture
def nsga():
    return NSGA2Evolution(population_size=4, num_generations=0, log_results=False)


# --- fast non-dominated sort -------------------------------------------------

def test_sort_known_fronts(nsga):
    a, b, e = make_ind(3, 3), make_ind(1, 4), make_ind(4, 1)  # non-dominated
    c = make_ind(2, 2)                                        # dominated by a
    d = make_ind(1, 1)                                        # dominated by all
    fronts = nsga.fast_non_dominated_sort([d, c, b, a, e])

    assert [{id(x) for x in f} for f in fronts] == [
        {id(a), id(b), id(e)},
        {id(c)},
        {id(d)},
    ]
    assert (a.rank, b.rank, e.rank, c.rank, d.rank) == (0, 0, 0, 1, 2)


def test_sort_all_non_dominated_gives_one_front(nsga):
    pop = [make_ind(i, 5 - i) for i in range(6)]
    fronts = nsga.fast_non_dominated_sort(pop)
    assert len(fronts) == 1
    assert len(fronts[0]) == 6


def test_sort_chain_gives_one_front_per_point(nsga):
    pop = [make_ind(i, i, i - 10) for i in range(4)]
    fronts = nsga.fast_non_dominated_sort(pop)
    assert [len(f) for f in fronts] == [1, 1, 1, 1]
    assert [f[0].objectives[0] for f in fronts] == [3, 2, 1, 0]


def test_sort_duplicates_share_a_front(nsga):
    a, a2, worse = make_ind(2, 2), make_ind(2, 2), make_ind(1, 1)
    fronts = nsga.fast_non_dominated_sort([a, a2, worse])
    assert {id(x) for x in fronts[0]} == {id(a), id(a2)}
    assert fronts[1] == [worse]


def test_sort_every_individual_in_exactly_one_front(nsga):
    pop = [make_ind(x, y) for x, y in
           [(1, 5), (2, 3), (4, 2), (5, 1), (1, 1), (2, 2), (0, 0), (3, 3)]]
    fronts = nsga.fast_non_dominated_sort(pop)
    flat = [id(x) for f in fronts for x in f]
    assert sorted(flat) == sorted(id(x) for x in pop)


# --- crowding distance -------------------------------------------------------

def test_crowding_distance_known_values(nsga):
    # Front on two objectives; each objective spans a range of 4.
    p1, p2, p3, p4 = make_ind(1, 5), make_ind(2, 3), make_ind(4, 2), make_ind(5, 1)
    nsga.calculate_crowding_distance([p3, p1, p4, p2])

    assert math.isinf(p1.crowding_distance)
    assert math.isinf(p4.crowding_distance)
    # p2: (4-1)/4 + (5-2)/4 = 1.5 ; p3: (5-2)/4 + (3-1)/4 = 1.25
    assert p2.crowding_distance == pytest.approx(1.5)
    assert p3.crowding_distance == pytest.approx(1.25)


def test_crowding_distance_three_objectives(nsga):
    pts = [make_ind(0, 4, -4), make_ind(1, 3, -2), make_ind(3, 1, -1), make_ind(4, 0, 0)]
    nsga.calculate_crowding_distance(list(pts))
    assert math.isinf(pts[0].crowding_distance)
    assert math.isinf(pts[3].crowding_distance)
    # pts[1]: 3/4 + 3/4 + 3/4 ; pts[2]: 3/4 + 3/4 + 2/4
    assert pts[1].crowding_distance == pytest.approx(2.25)
    assert pts[2].crowding_distance == pytest.approx(2.0)


@pytest.mark.parametrize("n", [1, 2])
def test_crowding_distance_small_fronts_are_all_boundary(nsga, n):
    front = [make_ind(i, -i) for i in range(n)]
    nsga.calculate_crowding_distance(front)
    assert all(math.isinf(x.crowding_distance) for x in front)


def test_crowding_distance_empty_front_is_noop(nsga):
    nsga.calculate_crowding_distance([])


def test_crowding_distance_resets_previous_values(nsga):
    front = [make_ind(1, 5), make_ind(2, 3), make_ind(5, 1)]
    for x in front:
        x.crowding_distance = 99.0
    nsga.calculate_crowding_distance(front)
    middle = [x for x in front if x.objectives == [2, 3]][0]
    # (5-1)/4 + (5-1)/4 = 2.0
    assert middle.crowding_distance == pytest.approx(2.0)


def test_crowding_distance_zero_range_objective_is_skipped(nsga):
    # Objective 1 is constant: it must not cause a divide-by-zero.
    front = [make_ind(0, 7), make_ind(1, 7), make_ind(4, 7)]
    nsga.calculate_crowding_distance(front)
    middle = [x for x in front if x.objectives[0] == 1][0]
    assert middle.crowding_distance == pytest.approx(1.0)
