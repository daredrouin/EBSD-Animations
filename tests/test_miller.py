import numpy as np
import pytest

from crystallography.miller import miller_plane_normal, normalize_miller


def test_normalize_miller_gcd_and_sign():
    assert normalize_miller((2, 2, 0)) == (1, 1, 0)
    assert normalize_miller((-1, 0, 0)) == (1, 0, 0)
    assert normalize_miller((0, -2, 0)) == (0, 1, 0)


def test_normalize_rejects_zero():
    with pytest.raises(ValueError):
        normalize_miller((0, 0, 0))


def test_cubic_plane_normal_unit():
    n = miller_plane_normal((1, 1, 1))
    np.testing.assert_allclose(np.linalg.norm(n), 1.0)
    np.testing.assert_allclose(n, np.ones(3) / np.sqrt(3.0))


def test_100_normal_axis_aligned():
    n = miller_plane_normal((1, 0, 0), a=2.5)
    np.testing.assert_allclose(n, [1.0, 0.0, 0.0])
