import numpy as np
import pytest

from crystallography.miller import (
    cube_plane_intersection,
    cubic_family_midplane_polygons,
    cubic_plane_family,
    format_miller,
    interplanar_spacing_cubic,
    miller_plane_normal,
    normalize_miller,
)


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


def test_format_miller():
    assert format_miller((1, 0, 0)) == "(100)"
    assert format_miller((1, 1, 0), family=True) == "{110}"
    assert format_miller((1, -1, 0)) == "(1-10)"


def test_interplanar_spacing_cubic():
    assert interplanar_spacing_cubic((1, 0, 0), a=2.0) == pytest.approx(2.0)
    assert interplanar_spacing_cubic((1, 1, 1), a=1.0) == pytest.approx(1.0 / np.sqrt(3.0))


def test_cubic_plane_family_counts():
    # Unique orientations (opposites collapsed)
    assert len(cubic_plane_family((1, 0, 0))) == 3
    assert len(cubic_plane_family((1, 1, 0))) == 6
    assert len(cubic_plane_family((1, 1, 1))) == 4
    # Full signed families
    assert len(cubic_plane_family((1, 0, 0), include_opposite=True)) == 6
    assert len(cubic_plane_family((1, 1, 0), include_opposite=True)) == 12
    assert len(cubic_plane_family((1, 1, 1), include_opposite=True)) == 8


def test_cubic_plane_family_members_100():
    fam = set(cubic_plane_family((1, 0, 0)))
    assert fam == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


def test_cube_plane_intersection_100_midplane():
    poly = cube_plane_intersection([1.0, 0.0, 0.0], [0.5, 0.5, 0.5], a=1.0)
    assert poly.shape[0] == 4
    # All vertices have x ≈ 0.5 and lie on the unit cube faces in y/z
    np.testing.assert_allclose(poly[:, 0], 0.5)
    assert np.all((poly[:, 1] >= -1e-9) & (poly[:, 1] <= 1.0 + 1e-9))
    assert np.all((poly[:, 2] >= -1e-9) & (poly[:, 2] <= 1.0 + 1e-9))


def test_cube_plane_intersection_111_midplane():
    poly = cube_plane_intersection([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], a=1.0)
    # Hexagon through the cube center for (111)
    assert poly.shape[0] == 6


def test_cube_plane_misses_cube():
    poly = cube_plane_intersection([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], a=1.0)
    assert poly.shape == (0, 3)


def test_family_midplane_polygons():
    items = cubic_family_midplane_polygons((1, 0, 0), a=1.0)
    assert len(items) == 3
    for hkl, verts in items:
        assert verts.shape[0] >= 3
        assert hkl in {(1, 0, 0), (0, 1, 0), (0, 0, 1)}
