import numpy as np
import pytest

from volume.boundary import surface


def test_face_connectivity_and_spacing():
    box = np.ones((3, 3, 3), bool)
    points = surface(box, (1, 2, 3))
    assert points.shape == (26, 3)
    assert list(points.max(axis=0)) == [2, 4, 6]
    box[0, 0, 0] = False
    assert len(surface(box)) == 25
    with pytest.raises(ValueError):
        surface(box, (1, 0, 1))


def test_directed_matches_exhaustive_distances():
    from volume.boundary import directed

    rng = np.random.default_rng(22)
    x, y = rng.normal(size=(17, 3)), rng.normal(size=(31, 3))
    expected = np.linalg.norm(x[:, None] - y[None, :], axis=-1).min(axis=1)
    np.testing.assert_allclose(directed(x, y), expected)
    with pytest.raises(ValueError):
        directed(x, y[:0])


def test_symmetric_distances_and_empty_regions():
    from volume.boundary import distances

    a = np.array([[0, 0, 0], [2, 0, 0]])
    b = a[:1]
    assert (
        distances(a, b)
        == distances(b, a)
        == {
            "hd95_mm": 1.9,
            "mean_surface_mm": 0.5,
            "within_1mm": 2 / 3,
            "within_2mm": 1.0,
            "within_4mm": 1.0,
        }
    )
    for other in (a, a[:0]):
        assert all(v is None for v in distances(a[:0], other).values())


def test_tolerances_are_inclusive_in_physical_space():
    from volume.boundary import distances

    a = np.zeros((3, 3, 3), bool)
    a[0, 0, 0] = True
    b = np.roll(a, 1, axis=2)
    metrics = distances(surface(a, (1, 1, 4)), surface(b, (1, 1, 4)))
    assert metrics["within_2mm"] == 0
    assert metrics["within_4mm"] == 1


def test_cropped_shell_preserves_global_coordinates():
    from volume.boundary import cropped_surface

    box = np.zeros((27, 45, 19), bool)
    for area in (np.s_[0:0], np.s_[5:11, 3:9, 9:19], np.s_[-1:, :2, :1]):
        box[area] = True
        np.testing.assert_array_equal(cropped_surface(box), surface(box))


def test_bias_can_hide_opposite_errors():
    from volume.boundary import compare

    t = np.zeros((20, 10, 10), bool)
    t[:10] = True
    row = compare(~t, t, surface(t))
    assert row["dice"] == row["bias_ml"] == row["absolute_error_ml"] == 0
    assert row["missed_ml"] == row["extra_ml"] == 1
