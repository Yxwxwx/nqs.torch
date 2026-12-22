"""Marginal proposals for summing one independent oscillator exactly."""

from .vibronic import PilotMixture, ProductGuide


def spectator_guide(law, site: int):
    """Drop a site from a proposal while retaining its column as a zero placeholder.

    The pilot table is a joint distribution. When rows coincide after the
    marginalization their masses add, with no new top-k selection. A global
    occupation cutoff would change the spectator law and is not supported.
    """
    if isinstance(law, PilotMixture):
        base = spectator_guide(law.base, site)
        states = law.states.clone()
        states[:, site] = 0
        return PilotMixture(base, states, law.p, mass=law.mass, limit=len(states))
    if not isinstance(law, ProductGuide) or law.total is not None:
        raise ValueError("need independent local cutoffs in a product mixture")
    if not 0 <= site < law.tables.shape[1]:
        raise ValueError("invalid oscillator index")
    tables = law.tables.clone()
    tables[:, site] = 0
    tables[:, site, 0] = 1
    return ProductGuide(law.weights, tables)
