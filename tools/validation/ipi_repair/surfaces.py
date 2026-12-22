"""Bra rows in the symmetry-restricted two-surface sector, for joint importance draws."""

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp


class SurfaceRows:
    def __init__(self, system):
        self.system = system
        self.u, self.f = system.u, system.f
        self.Z = np.eye(len(self.u))
        self.n = len(self.f)
        self.sector = SimpleNamespace(
            U=self.Z, ee=np.zeros(len(self.u)), ep=[system.f @ (system.h0 @ system.f)], hp=system.h0
        )
        self.witness = system.witnesses

    def canonical(self, ids):
        i, j = divmod(ids, self.n)
        return ids, (self.system.phase[j] == 1 - 2 * i).astype(float)

    def rows(self, ids, tau):
        i, j = divmod(ids, self.n)
        rows = []
        cols = []
        values = []
        for a, b, m in self.system.operators(tau):
            # b can be DIA, convert before advanced indexing.
            z = b.tocsr()[j].tocoo()
            for k in range(2):
                rows.append(z.row)
                cols.append(k * self.n + z.col)
                values.append(m * a[i[z.row], k] * z.data)
        mat = sp.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(len(ids), 2 * self.n),
        )
        mat.eliminate_zeros()
        return mat
