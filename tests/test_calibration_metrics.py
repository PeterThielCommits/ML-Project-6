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


def test_expanded_scores():
    z = torch.tensor([-1000.0, 0.0, 1.2, 1000.0], dtype=torch.double)
    counts = torch.tensor([1.0, 1.0, 2.0, 0.0])
    total = torch.tensor([1.0, 2.0, 3.0, 1.0])
    result = metrics.scores(metrics.Blocks(z, counts, total))
    logits = z[[0, 1, 1, 2, 2, 2, 3]]
    y = torch.tensor([1, 1, 0, 1, 1, 0, 0], dtype=torch.double)
    assert result["brier"] == pytest.approx(((logits.sigmoid() - y) ** 2).mean())
    assert result["log_loss"] == pytest.approx(
        torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    )


def test_endpoints_and_midpoint():
    blocks = metrics.Blocks(
        torch.tensor([-999.0, 0.0, 999.0], dtype=torch.double),
        torch.tensor([0.0, 1.0, 1.0]),
        torch.tensor([1.0, 2.0, 3.0]),
    )
    table = metrics.histogram(blocks, 2)
    assert table.tolist() == [[1, 0, 0, 1], [5, 2, 4, 1]]
    assert metrics.ece(table) == pytest.approx(2 / 6)


def test_small_cell_suppression_preserves_error():
    table = torch.tensor([[100, 30, 10, 4], [100, 40, 40, 5]], dtype=torch.double)
    result = metrics.reliability(table)
    assert result["ece"] == 0.1
    assert result["curve"] == [dict(bin=1, voxels=100, observed=0.4, predicted=0.4)]


def test_newton_against_autograd():
    z, k, n = torch.tensor(
        [[-1.0, 0.5, 2.0], [2.0, 3.0, 7.0], [8.0, 9.0, 10.0]], dtype=torch.double
    )
    beta = torch.tensor([1.0, -0.3], dtype=torch.double, requires_grad=True)

    def loss(b):
        return metrics.log_total(b[0] * z + b[1], k, n)

    grad, hessian = metrics.derivatives(metrics.Blocks(z, k, n), beta)
    torch.testing.assert_close(grad, torch.autograd.functional.jacobian(loss, beta))
    torch.testing.assert_close(hessian, torch.autograd.functional.hessian(loss, beta))


def test_recover_known_log_odds():
    z = torch.tensor([-2.0, 0.0, 0.5, 1.0], dtype=torch.double)
    total = torch.full_like(z, 64)
    blocks = metrics.Blocks(z, (1.3 * z - 0.6).sigmoid() * total, total)
    assert metrics.fit([blocks, blocks]) == pytest.approx([1.3, -0.6])
    with pytest.raises(ValueError, match="both classes"):
        metrics.fit([blocks._replace(positive=total)])
