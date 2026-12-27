import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.equation import GRID, SEEDS, metrics
from src.model import ad_residual, evaluate, restore
from src.report import collect


ROOT = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture(scope="module")
def release():
    torch.set_num_threads(1)
    config, cases = collect(ROOT / "results")
    assert config["seeds"] == list(SEEDS) and not config["quick"]
    return cases


@pytest.mark.parametrize("case", ["sine", "multi"])
@pytest.mark.parametrize("method", ["hard", "soft"])
@pytest.mark.parametrize("seed", SEEDS)
def test_release_checkpoint(release, case, method, seed):
    net = restore(ROOT / "results", case, method, seed)
    phi, field, charge = evaluate(net, GRID)
    record = release[case]["runs"][method + str(seed)]
    np.testing.assert_allclose(phi, record["phi"], atol=1e-10)
    np.testing.assert_allclose(field, record["field"], atol=1e-10)
    measured = metrics(case, phi, field)
    measured["ad_rms"] = ad_residual(case, charge)
    for key, value in measured.items():
        assert value == pytest.approx(record["scores"][key], abs=1e-9, rel=1e-7)
    assert record["scores"]["objective_calls"] == len(record["loss"])


def test_viewer_data(release):
    text = (ROOT / "index.html").read_text(encoding="utf-8")
    assert "{{PAYLOAD}}" not in text
    embedded = json.loads(text.split('id="payload">', 1)[1].split("</script>", 1)[0])
    for case in release:
        for key, row in release[case]["runs"].items():
            for q in ("phi", "field"):
                values = embedded["cases"][case]["runs"][key][q]
                np.testing.assert_allclose(values, row[q][::4], atol=1e-11)
