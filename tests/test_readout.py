"""Physical and numerical contracts for the fixed-feature experiment."""

import numpy as np
import pytest
import torch

from src.model import Potential, evaluate
from src.readout import fit_readout


def test_constant_charge_with_only_bias_feature():
    # With all hidden units zero the sole useful basis function is x(1-x).
    backbone = Potential("hard")
    with torch.no_grad():
        for parameter in backbone.parameters():
            parameter.zero_()
    fitted, info = fit_readout(backbone, np.full(63, 2.0))
    x = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    phi, field, rho = evaluate(fitted, x)
    np.testing.assert_allclose(phi, [0, 0.09, 0.25, 0.09, 0], atol=1e-14)
    np.testing.assert_allclose(field, [-1, -.8, 0, .8, 1], atol=1e-14)
    np.testing.assert_allclose(rho, 2.0, atol=1e-14)
    assert info["rank"] == 1
    assert not evaluate(backbone, x)[0].any()


def test_fit_requires_one_finite_value_per_collocation_point():
    net = Potential("hard")
    for vector in (np.ones(64), np.ones((63, 1)), np.full(63, np.nan)):
        with pytest.raises(ValueError, match="63 finite"):
            fit_readout(net, vector)
    for cutoff in (np.nan, 0.0, 1.0):
        with pytest.raises(ValueError, match="rcond"):
            fit_readout(net, np.ones(63), cutoff)
    with pytest.raises(ValueError, match="hard PINN"):
        fit_readout(Potential("soft"), np.ones(63))


def test_random_features_need_no_checkpoint_and_can_be_cast(tmp_path):
    from src.predict import predict
    x = np.array([0, .25, .5, 1])
    phi, field = predict("sine", "random", 7, x, tmp_path)
    np.testing.assert_allclose(phi, [0, np.sqrt(.5), 1, 0], atol=1e-7)
    np.testing.assert_allclose(field, [-np.pi, -np.pi*np.sqrt(.5), 0, np.pi], atol=1e-7)
    values = predict("sine", "random", 7, x, tmp_path, precision="float32")
    assert all(y.dtype == np.float32 for y in values)
    np.testing.assert_allclose(values, (phi, field), atol=1e-4)


def test_multiscale_sweep_uses_one_comparable_reference_and_five_cutoffs():
    from pathlib import Path
    from src.readout import readout_sweep
    folder = Path(__file__).resolve().parents[1] / "docs" / "results"
    rows = readout_sweep(folder, "multi", 19)
    baseline, = [r for r in rows if r["method"] == "hard"]
    assert baseline["phi_rel_l2"] == pytest.approx(0.00242119, rel=1e-4)
    for method in ("refit", "random"):
        agg = [r for r in rows if r["method"] == method]
        assert [r["rcond"] for r in agg] == [1e-4, 1e-6, 1e-8, 1e-10, 1e-12]
        assert all(0 < r["rank"] <= 33 and r["ad_rms"] > 0 for r in agg)
        assert agg[2]["phi_rel_l2"] < baseline["phi_rel_l2"]
    random, = [r for r in rows if r["method"] == "random" and r["rcond"] == 1e-8]
    assert random["field32_rel_l2"] > 100 * random["field_rel_l2"]
