"""A molecular vibrational label survives insertion of lower bath modes."""

import pytest
import torch

from tools.validation.ipi_phase6.banks import _surface_products
from tools.validation.ipi_phase6.path import free_index
from tools.validation.ipi_phase6.systems import pyrazine, pyrazine_label


def test_positive_parity_bands_are_selected_by_occupation():
    for n, combination in ((4, 6), (8, 48), (12, 60), (24, 61)):
        op = pyrazine(n, 16)
        lower = op.local_matrices()[0]
        _, vectors = torch.linalg.eigh(lower)
        for target, pairs in (
            ("plus0", (0, 0)),
            ("nu6a", (1, 0)),
            ("nu1", (0, 1)),
            ("nu6a_nu1", (1, 1)),
        ):
            label = (1, *pairs) + (0,) * (n - 3)
            assert pyrazine_label(target, n) == label
            anchor = _surface_products(op, target, 2)[0]
            expected = vectors[torch.arange(n), :, list(label)]
            torch.testing.assert_close(
                (anchor * expected).sum(1).abs(), torch.ones(n, dtype=torch.double)
            )
        assert free_index(op, "nu6a_nu1") == combination
        ranks = [free_index(op, t) for t in ("plus0", "nu6a", "nu1", "nu6a_nu1")]
        assert ranks == sorted(set(ranks))
        print(n, ranks)
    with pytest.raises(ValueError, match="band"):
        _surface_products(pyrazine(4, 16), "nu6", 2)
