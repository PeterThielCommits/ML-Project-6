import torch

from volume import stress_inputs as inputs


def test_noise_coupling():
    x = torch.arange(16.0).reshape(1, 2, 2, 4)
    state = torch.random.get_rng_state()
    mild, strong = inputs.noise_pair(x, 19)
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close((mild - x) * 5, strong - x, atol=5e-6, rtol=0)
    assert torch.equal(strong, inputs.noise_pair(x, 19)[1])
    assert strong.flatten()[0] == 0


def test_gain_endpoints_and_background():
    x = torch.tensor([[1.0, 2.0, -1.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(
        inputs.ramp(x), torch.tensor([[0.7, 2.0, -1.3], [0.0, 0.0, 0.0]])
    )


def test_reflected_coordinates():
    x = torch.arange(24.0).reshape(1, 2, 3, 4)
    cases = list(inputs.conditions(x, 17))
    assert len(cases) == 4
    _, reflected, inverse = cases[-1]
    assert torch.equal(reflected[0, 0], x[0, 1])
    assert torch.equal(inputs.orient(reflected[None], inverse), x[None])
