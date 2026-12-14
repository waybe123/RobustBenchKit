import numpy as np
import torch
import pytest
from robustbenchkit import (
    CorruptionEngine,
    DistributionShiftEngine,
    ModelAdapter,
    CalibrationEngine,
    SelectivePredictor,
    OODDetector,
    ReliabilityRegressionChecker,
    RobustnessEvaluator,
)


@pytest.mark.parametrize("kind", CorruptionEngine.names)
def test_corruption(kind):
    x = np.random.default_rng(4).random((4, 8, 8, 3))
    before = x.copy()
    c = CorruptionEngine()
    a = c.apply(x, kind, 1)
    np.testing.assert_array_equal(a, c.apply(x, kind, 1))
    assert not np.allclose(a, c.apply(x, kind, 5))
    np.testing.assert_array_equal(x, before)


def test_metrics():
    z = np.array([[3.0, 0], [0, 2], [0, 1], [1, 0]])
    y = np.array([0, 1, 0, 0])
    for method in ["temperature", "isotonic", "platt"]:
        p = CalibrationEngine().fit(z, y, method).predict(z)
        np.testing.assert_allclose(p.sum(1), 1)
        assert CalibrationEngine.metrics(p, y)["ece"] >= 0
    assert SelectivePredictor().fit(p, y).evaluate(p, y)["aurc"] >= 0
    assert OODDetector(z).scores(z, z)["neighbor"].max() == 0
    assert DistributionShiftEngine().apply(z, y, "scale")[0][0, 0] > 3
    r = dict(accuracy=1, ece=0.1, conditions=[])
    assert ReliabilityRegressionChecker().check(r, dict(r, ece=0.2)) == ["negative_ece"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_train(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CPU build")
    m = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.BatchNorm1d(64),
        torch.nn.Dropout(),
        torch.nn.Linear(64, 2),
    ).to(device)
    x = torch.rand(16, 8, 8, device=device)
    y = torch.arange(16, device=device) % 2
    opt = torch.optim.Adam(m.parameters())
    torch.nn.functional.cross_entropy(m(x), y).backward()
    opt.step()
    mean = m[1].running_mean.clone()
    ModelAdapter(m).mc_dropout(x)
    torch.testing.assert_close(m[1].running_mean, mean)
    r = RobustnessEvaluator(m, ["blur"], [1, 3]).evaluate(
        (x.cpu().numpy(), y.cpu().numpy())
    )
    assert len(r.corruption_metrics) == 2
