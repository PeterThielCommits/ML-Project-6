"""Run a fixed-target stress study on phantom-v1 test volumes."""

from .data import phantom
from .stress_inputs import conditions, orient
from .stress_maps import observe
from .stress_metrics import cosine, drift


def subject(index, model, control, threshold, seed):
    x, y = phantom(index)
    base = observe(model, x, threshold)
    cases = [("clean", x, False), *conditions(x, seed), ("random_weights", x, False)]
    rows = {}
    for name, image, flip in cases:
        net = control if name == "random_weights" else model
        result = (
            base
            if name == "clean"
            else observe(net, image, threshold, orient(base.target, flip))
        )
        rows[name] = dict(
            **drift(base.probability, orient(result.probability, flip), y, threshold),
            saliency=cosine(base.saliency, orient(result.saliency, flip)),
            cam=cosine(base.cam, orient(result.cam, flip)),
        )
    return dict(
        index=index,
        fallback=base.fallback,
        target=int(base.target.sum()),
        conditions=rows,
    )
