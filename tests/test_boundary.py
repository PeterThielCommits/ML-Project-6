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
