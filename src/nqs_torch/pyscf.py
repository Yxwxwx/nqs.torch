"""Active-space integrals. The PySCF dependency is loaded only on extraction."""

from ._pyscf.ao2mo.integrals import (
    get_dhf_integrals,
    get_ghf_integrals,
    get_rhf_integrals,
    get_uhf_integrals,
)

__all__ = ["get_dhf_integrals", "get_ghf_integrals", "get_rhf_integrals", "get_uhf_integrals"]
