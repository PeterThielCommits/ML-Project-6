import pytest
import torch

from volume import calibration_metrics as metrics


def test_native_capacity():
    counts = torch.zeros(40, dtype=torch.uint8)
    counts[38] = 48
    blocks = metrics.native_blocks(torch.ones(40), counts)
    assert blocks.total.sum() == 155 * 16
    assert blocks.positive.sum() == 48
    for index in (38, 39):
        invalid = counts.clone()
        invalid[index] += 1
        with pytest.raises(ValueError, match="occupancy"):
            metrics.native_blocks(torch.ones(40), invalid)
