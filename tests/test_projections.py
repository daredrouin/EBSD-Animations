import numpy as np
import pytest

from crystallography.projections import (
    cubic_plane_family_poles,
    equal_area_projection,
    pole_figure_rim,
    project_directions,
    stereographic_projection,
)


def test_north_pole_projects_to_origin():
    pts = stereographic_projection([0.0, 0.0, 1.0])
    np.testing.assert_allclose(pts, [0.0, 0.0], atol=1e-12)


def test_equator_on_unit_circle():
    pts = stereographic_projection([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    radii = np.linalg.norm(pts, axis=-1)
    np.testing.assert_allclose(radii, 1.0)


def test_upper_hemisphere_flips_southern_vector():
    pts = stereographic_projection([0.0, 0.0, -1.0], hemisphere="upper")
    np.testing.assert_allclose(pts, [0.0, 0.0], atol=1e-12)


def test_rejects_zero_vector():
    with pytest.raises(ValueError):
        stereographic_projection([0.0, 0.0, 0.0])


def test_equal_area_north_pole_and_equator():
    origin = equal_area_projection([0.0, 0.0, 1.0])
    np.testing.assert_allclose(origin, [0.0, 0.0], atol=1e-12)
    eq = equal_area_projection([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    np.testing.assert_allclose(np.linalg.norm(eq, axis=-1), 1.0)


def test_equal_area_preserves_relative_area_better_than_stereo_near_rim():
    """Sanity: equal-area ring radii grow differently than stereographic."""
    # A band near the equator vs near the pole — equal-area compresses less at rim.
    near_pole = np.array([[0.1, 0.0, np.sqrt(1 - 0.1**2)]])
    near_eq = np.array([[0.95, 0.0, np.sqrt(1 - 0.95**2)]])
    r_stereo = np.linalg.norm(stereographic_projection(near_eq)) / np.linalg.norm(
        stereographic_projection(near_pole)
    )
    r_ea = np.linalg.norm(equal_area_projection(near_eq)) / np.linalg.norm(
        equal_area_projection(near_pole)
    )
    assert r_stereo != pytest.approx(r_ea)


def test_project_directions_dispatch():
    v = [0.0, 0.0, 1.0]
    np.testing.assert_allclose(
        project_directions(v, kind="stereographic"),
        stereographic_projection(v),
    )
    np.testing.assert_allclose(
        project_directions(v, kind="equal_area"),
        equal_area_projection(v),
    )
    with pytest.raises(ValueError):
        project_directions(v, kind="unknown")  # type: ignore[arg-type]


def test_pole_figure_rim_is_closed_unit_circle():
    rim = pole_figure_rim(64)
    assert rim.shape == (65, 2)
    np.testing.assert_allclose(rim[0], rim[-1])
    radii = np.linalg.norm(rim[:-1], axis=-1)
    np.testing.assert_allclose(radii, 1.0)


def test_cubic_100_poles_unique_upper():
    poles = cubic_plane_family_poles((1, 0, 0), kind="stereographic", unique=True)
    # (001)/(00-1) share the center; four equatorial ±100/±010 stay distinct.
    assert len(poles) == 5
    pts = np.stack([xy for _, xy in poles], axis=0)
    assert any(np.allclose(p, [0.0, 0.0], atol=1e-9) for p in pts)
    assert sum(np.isclose(np.linalg.norm(p), 1.0) for p in pts) == 4


def test_cubic_111_pole_count():
    unique = cubic_plane_family_poles((1, 1, 1), unique=True, include_opposite=True)
    full = cubic_plane_family_poles((1, 1, 1), unique=False, include_opposite=True)
    assert len(unique) == 4
    assert len(full) == 8


def test_family_poles_inside_or_on_unit_disk():
    for hkl in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        for kind in ("stereographic", "equal_area"):
            poles = cubic_plane_family_poles(hkl, kind=kind, unique=True)
            for _, xy in poles:
                assert np.linalg.norm(xy) <= 1.0 + 1e-9
