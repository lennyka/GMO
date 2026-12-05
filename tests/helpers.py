from gp.tree import generate_grow
from gp_mo.mo_individual import MOIndividual


def make_ind(*objectives):
    """Build an MOIndividual with fixed objective values (all maximized)."""
    return MOIndividual(
        steering_tree=generate_grow(2),
        throttle_tree=generate_grow(2),
        brake_tree=generate_grow(2),
        objectives=list(objectives),
    )
