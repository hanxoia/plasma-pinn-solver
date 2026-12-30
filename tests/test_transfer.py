import numpy as np
from src.transfer import operator, spectral_inverse


def test_unit_dielectric_matches_exact_discrete_sine_inverse():
    n = 19
    a = operator(n, "unit")
    rng = np.random.default_rng(3)
    b = rng.normal(size=n*n)
    assert (a-a.T).nnz == 0
    np.testing.assert_allclose(a @ (spectral_inverse(n) @ b), b, atol=1e-11)


def test_projection_reproduces_in_span_and_gate_catches_early_exit():
    from src.transfer import coarse_map, solve
    n = 12
    a = operator(n, "smooth")
    basis = np.random.default_rng(33).normal(size=(n*n, 5))
    truth = basis[:, 1] - 2*basis[:, 4]
    b = a @ truth
    guess = coarse_map(a, basis)(b)
    np.testing.assert_allclose(guess, truth, atol=1e-10)
    assert solve(a, b, guess, None)[1] == 0
    _, count, residual, safe = solve(a, b, np.zeros_like(b), None, limit=1)
    assert count == 1 and residual > 1e-8 and not safe


def test_fixed_source_has_same_reference_for_all_four_paths():
    from src.transfer import experiment
    rows = experiment(31, samples=1)
    assert len(rows) == 12
    assert all(row["passed"] and row["relative"] < 1e-5 for row in rows)
    assert {r["group"] for r in rows} == {"smooth", "frequency", "inclusion"}
    assert {r["initial"] for r in rows if r["method"] == "CG"} == {1.0}


def test_independent_result_check_does_not_accept_broken_scores(tmp_path):
    from src.export import verify_table
    p = tmp_path / "reference.csv"
    q = tmp_path / "computed.csv"
    p.write_text("case,mae\nforward,0.10000\n")
    q.write_text("case,mae\nforward,0.1000000001\n")
    verify_table(p, q)
    for bad in ["case,mae\nforward,0.25\n", "case,mae\nreverse,0.1\n", "case,mae\n"]:
        q.write_text(bad)
        with np.testing.assert_raises(ValueError):
            verify_table(p, q)


def test_cross_platform_checks_allow_cg_roundoff_but_enforce_true_residual(tmp_path):
    from src.export import verify_table
    ref, out = tmp_path/'a.csv', tmp_path/'b.csv'
    header = "method,iterations,residual,passed,relative\n"
    ref.write_text(header+"CG,880,9e-9,True,1e-9\n")
    out.write_text(header+"CG,881,8e-9,True,2e-9\n")
    verify_table(ref, out)
    for row in ("CG,880,1.1e-8,True,1e-9", "CG,900,9e-9,True,1e-9",
                "CG,880,9e-9,False,1e-9", "CG,880,9e-9,True,1e-4"):
        out.write_text(header+row+"\n")
        with np.testing.assert_raises(ValueError):
            verify_table(ref, out)


def test_individual_cg_path_can_vary_more_than_the_group_median(tmp_path):
    from src.export import verify_table
    ref, out = tmp_path/'ref.csv', tmp_path/'out.csv'
    for key in ('iterations', 'steps'):
        ref.write_text(f"method,{key}\nCG,393\n")
        out.write_text(f"method,{key}\nCG,389\n")
        if key == 'iterations':
            verify_table(ref, out)
        else:
            with np.testing.assert_raises(ValueError):
                verify_table(ref, out)
