import numpy as np
import pytest
from src.inverse import spectrum


def test_full_sine_basis_solves_an_unseen_mode_at_non_grid_locations():
    x = np.arange(1, 64)/64
    q = np.array([0., .24, .51, .825, 1.])
    omega = 9*np.pi
    p, e = spectrum(omega**2 * np.sin(omega*x), q)
    np.testing.assert_allclose(p, np.sin(omega*q), atol=1e-13)
    np.testing.assert_allclose(e, -omega*np.cos(omega*q), atol=1e-11)


def test_recover_single_charge_mode_from_off_grid_potential():
    from src.inverse import forward_matrix, invert
    points = np.array([[.1, .5], [.2, .75], [.6, .8], [.85, .9]])
    matrix = forward_matrix(points, order=2)
    y = 3*np.sin(2*np.pi*points[:, 0])*np.sin(np.pi*points[:, 1])/(5*np.pi**2)
    got = invert(matrix, y[None], penalty=0.)
    np.testing.assert_allclose(got, [[0., 0., 3., 0.]], atol=1e-10)
    with pytest.raises(ValueError):
        invert(matrix, y[None], penalty=-1.)


def test_inverse_audit_keeps_sensor_noise_and_unresolved_energy_visible():
    from src.inverse import audit
    result, example = audit(starts=(7,), steps=3)
    assert len(result) == 3 * 3 * 2 * 4
    assert all(np.isfinite(r["rho"]) and r["rho"] >= r["floor"]-1e-10 for r in result)
    exact = next(r for r in result if r["sensors"] == 64 and r["noise"] == 0
                 and r["method"] == "minimum" and r["family"] == "smooth")
    assert exact["rho"] < 1e-10 and exact["rank"] == 25
    assert len(example) > 0


def test_variable_medium_l_domain_converges_under_refinement():
    from src.inverse import l_error
    assert l_error(32) / l_error(64) == pytest.approx(4, abs=.12)
    with pytest.raises(ValueError):
        l_error(31)


def test_report_keeps_independent_sources_separate_from_grid_refinement():
    from src.study import tables
    data = tables(steps=2)
    assert len(data["inverse"]) == 72
    assert len(data["trials"]) == 216
    assert all(r["field"] < 1e-12 for r in data["line"] if r["method"] == "sine")
    assert data["notch"][-1]["phi"] < .0002


def test_offline_export_matches_the_numeric_record(tmp_path):
    import csv
    from src.export import publish
    publish({"sample": [{"trial": 4, "value": 0.125}]}, tmp_path)
    with (tmp_path / "sample.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"trial": "4", "value": "0.125"}]
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"value":0.125' in html and "@@TABLES@@" not in html
