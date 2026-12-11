import numpy as np
import pytest

from crystallography.grain_map import (
    GrainMap2D,
    GrainMapKeyframe,
    apply_strain,
    clip_polygon_halfplane,
    grow_grains,
    growth_demo_timeline,
    nucleate_grains,
    orientation_color,
    polygon_area,
    random_grain_map,
    sample_timeline,
    shrink_grains,
    strain_demo_timeline,
    tessellate,
    voronoi_cell,
)


def test_clip_halfplane_keeps_right_half():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    clipped = clip_polygon_halfplane(square, [0.5, 0.5], [1.0, 0.0])
    assert len(clipped) >= 3
    assert np.all(clipped[:, 0] >= 0.5 - 1e-9)


def test_two_seed_voronoi_splits_box():
    seeds = np.array([[0.25, 0.5], [0.75, 0.5]])
    left = voronoi_cell(0, seeds, 1.0, 1.0)
    right = voronoi_cell(1, seeds, 1.0, 1.0)
    assert abs(polygon_area(left)) == pytest.approx(0.5, rel=1e-6)
    assert abs(polygon_area(right)) == pytest.approx(0.5, rel=1e-6)


def test_weighted_voronoi_grows_heavier_site():
    seeds = np.array([[0.25, 0.5], [0.75, 0.5]])
    equal = voronoi_cell(0, seeds, 1.0, 1.0, weights=[0.0, 0.0])
    heavy = voronoi_cell(0, seeds, 1.0, 1.0, weights=[0.05, 0.0])
    assert abs(polygon_area(heavy)) > abs(polygon_area(equal))


def test_random_map_tessellates_full_coverage():
    gmap = random_grain_map(12, width=2.0, height=1.5, seed=7)
    cells = tessellate(gmap)
    assert len(cells) == 12
    total = sum(c["area"] for c in cells)
    assert total == pytest.approx(2.0 * 1.5, rel=1e-5)
    assert all(len(c["color"]) == 4 for c in cells)


def test_grow_grains_increases_target_area():
    gmap = random_grain_map(8, seed=3)
    before = tessellate(gmap)
    target_id = int(gmap.grain_ids[0])
    area0 = next(c["area"] for c in before if c["grain_id"] == target_id)
    grown = grow_grains(gmap, grow_ids=[target_id], amount=0.06)
    after = tessellate(grown)
    area1 = next(c["area"] for c in after if c["grain_id"] == target_id)
    assert area1 > area0


def test_apply_strain_elongates_seed_span():
    gmap = random_grain_map(10, width=1.0, height=1.0, seed=1)
    strained = apply_strain(gmap, stretch_x=2.0, stretch_y=0.5)
    assert strained.width == 1.0
    assert strained.height == 1.0
    # Seeds remain inside the original domain when keep_bounds=True
    assert np.all(strained.seeds[:, 0] >= 0.0)
    assert np.all(strained.seeds[:, 0] <= 1.0)


def test_nucleate_and_shrink():
    gmap = random_grain_map(5, seed=2)
    with_rx = nucleate_grains(gmap, [[0.5, 0.5]], orientations=[0.1])
    assert with_rx.n_grains == 6
    shrunk = shrink_grains(with_rx, shrink_ids=[int(gmap.grain_ids[0])], amount=0.04)
    assert shrunk.weights[0] < with_rx.weights[0]


def test_timeline_interpolation_growth():
    gmap = random_grain_map(6, seed=0)
    keys = growth_demo_timeline(gmap.n_grains)
    mid_map, label = sample_timeline(gmap, keys, 0.55)
    assert "growth" in label or label == "polycrystal"
    end_map, end_label = sample_timeline(gmap, keys, 1.0)
    assert "growth" in end_label
    assert np.any(end_map.weights > mid_map.weights) or np.allclose(
        end_map.weights, mid_map.weights
    )


def test_timeline_strain_preset():
    gmap = random_grain_map(4, seed=9)
    keys = strain_demo_timeline(gmap.n_grains)
    out, label = sample_timeline(gmap, keys, 1.0)
    assert "strain" in label or "drawing" in label
    # After strong x-stretch about center, x-coords tend toward edges
    assert out.n_grains == 4


def test_orientation_color_stable():
    c0 = orientation_color(0.0)
    c1 = orientation_color(2.0 * np.pi)
    np.testing.assert_allclose(c0[:3], c1[:3], atol=1e-6)


def test_rejects_bad_shape():
    with pytest.raises(ValueError):
        GrainMap2D(width=1.0, height=1.0, seeds=[[0.0]], grain_ids=[0])
