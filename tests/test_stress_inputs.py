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
