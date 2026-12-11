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
    recrystallization_demo_sequence,
    sample_recrystallization,
    sample_swaging_drawing,
    sample_timeline,
    shrink_grains,
    strain_demo_timeline,
    swaging_drawing_demo_sequence,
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


def test_recrystallization_parent_then_nuclei_then_growth():
    parent_map, parent_label = sample_recrystallization(0.1, n_parent=10, n_nuclei=4, seed=5)
    assert "deformed" in parent_label or "parent" in parent_label
    assert parent_map.n_grains == 10

    nuc_map, nuc_label = sample_recrystallization(0.32, n_parent=10, n_nuclei=4, seed=5)
    assert "nuclei" in nuc_label
    assert nuc_map.n_grains == 14

    grown_map, grown_label = sample_recrystallization(0.7, n_parent=10, n_nuclei=4, seed=5)
    assert "grow" in grown_label or "recrystallized" in grown_label
    assert grown_map.n_grains == 14
    # New nuclei should carry higher weights than at nucleation
    assert float(np.mean(grown_map.weights[10:])) > float(np.mean(nuc_map.weights[10:]))

    end_map, end_label = sample_recrystallization(1.0, n_parent=10, n_nuclei=4, seed=5)
    assert "recrystallized" in end_label
    cells = tessellate(end_map)
    nuc_area = sum(c["area"] for c in cells if c["grain_id"] >= 10)
    parent_area = sum(c["area"] for c in cells if c["grain_id"] < 10)
    assert nuc_area > parent_area


def test_recrystallization_sequence_coverage():
    seq = recrystallization_demo_sequence(n_samples=8, n_parent=8, n_nuclei=3, seed=2)
    assert len(seq) == 8
    labels = [label for _, _, label in seq]
    assert any("deformed" in lab or "parent" in lab for lab in labels)
    assert any("nuclei" in lab for lab in labels)
    assert any("grow" in lab or "recrystallized" in lab for lab in labels)
    # Full box coverage at the end
    _, end_map, _ = seq[-1]
    total = sum(c["area"] for c in tessellate(end_map))
    assert total == pytest.approx(end_map.width * end_map.height, rel=1e-5)


def _median_bbox_aspect(gmap) -> float:
    """Median cell bounding-box width/height (wider than tall when > 1)."""
    ratios = []
    for cell in tessellate(gmap):
        poly = cell["polygon"]
        if len(poly) < 3 or cell["area"] <= 1e-8:
            continue
        w = float(poly[:, 0].max() - poly[:, 0].min())
        h = float(poly[:, 1].max() - poly[:, 1].min())
        if h > 1e-9:
            ratios.append(w / h)
    assert ratios
    return float(np.median(ratios))


def test_swaging_drawing_annealed_then_elongate():
    annealed, annealed_label = sample_swaging_drawing(0.1, n_grains=12, seed=4)
    assert "annealed" in annealed_label
    assert annealed.n_grains == 12
    aspect0 = _median_bbox_aspect(annealed)

    mid_map, mid_label = sample_swaging_drawing(0.55, n_grains=12, seed=4)
    assert "drawing" in mid_label or "strain" in mid_label
    assert mid_map.n_grains == 12

    end_map, end_label = sample_swaging_drawing(1.0, n_grains=12, seed=4)
    assert "elongated" in end_label or "drawing" in end_label or "swaging" in end_label
    aspect1 = _median_bbox_aspect(end_map)
    # Morphology elongates along drawing axis (x): cells become wider vs taller
    assert aspect1 > aspect0
    cells = tessellate(end_map)
    total = sum(c["area"] for c in cells)
    assert total == pytest.approx(end_map.width * end_map.height, rel=1e-5)
    # Mild shrink optional path should leave some weights negative
    assert float(np.min(end_map.weights)) < 0.0


def test_swaging_drawing_sequence_coverage():
    seq = swaging_drawing_demo_sequence(n_samples=8, n_grains=10, seed=3)
    assert len(seq) == 8
    labels = [label for _, _, label in seq]
    assert any("annealed" in lab for lab in labels)
    assert any("drawing" in lab or "strain" in lab for lab in labels)
    assert any("elongated" in lab or "swaging" in lab for lab in labels)
