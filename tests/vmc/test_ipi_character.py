import pytest
import torch


def test_parent_weight_respects_complex_phase_and_norm_uncertainty():
    from tools.validation.ipi_phase6.bath_character import overlap_floor, parent_floor

    # Construct vectors that attain the ray triangle inequality.
    trial = torch.tensor([4j, 3], dtype=torch.complex128)
    normal = torch.tensor([3j, -4], dtype=torch.complex128)
    root = (4 * trial - 3 * normal) / 25
    w = abs(complex(root[0])) ** 2
    for phase in (1, -3j, 2 + 1j):
        a = complex((trial * phase)[0])
        norm2 = 25 * abs(phase) ** 2
        assert parent_floor(a, norm2, 16 / 25) == pytest.approx(w)
        assert parent_floor(a, norm2 * 1.05, 16 / 25) <= w
    assert overlap_floor(0.2, 0.3) == 0
    for invalid in (-0.1, 1.01, float("nan")):
        with pytest.raises(ValueError):
            overlap_floor(0.6, invalid)
    with pytest.raises(ValueError):
        parent_floor(1.1, 1, 1)
    with pytest.raises(ValueError):
        parent_floor(1, 0, 1)
