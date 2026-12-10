import numpy as np
import pytest

from crystallography.projections import stereographic_projection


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
