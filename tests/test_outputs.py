"""Tests for the output layer: today snapshot, report headline, CLI isolation."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from hedge_delta import cli, report, strategies, today


def _out(win: bool, ci_hi: float = 0.0003, d_cvar: float = -0.0047, checks_ok: bool = True) -> dict:
    robust = pd.DataFrame({"check": ["costs x2", "basis 60bp"], "d_cvar": [-0.004, -0.005], "d_sharpe": [0.16, 0.16]})
    checks = {"primary_cvar_ci_below_0": win, "beats_trend_dd_and_cvar": checks_ok, "episode_wins_4_of_6": True,
              "holds_2x_costs": True, "holds_60bp_basis": True}
    return {"primary": {"d_sharpe": 0.164, "d_sharpe_ci": (0.021, 0.310), "d_cvar": d_cvar,
                        "d_cvar_ci": (-0.0092, ci_hi), "n_days": 2817},
            "verdict": {"win": win, "checks": checks, "episode_wins": 5}, "robust": robust}


def test_hedge_ratio_equals_synthetic_put_for_identical_inputs(make_market):
    # Arrange
    market = make_market(n_days=120, r_usd=0.04, r_jpy=0.01, basis=0.003)
    sigma = pd.Series(0.09, index=market.close.index)
    params = strategies.SyntheticPutParams(kappa=0.02)
    log: list = []
    rule = strategies.synthetic_put(market, sigma, params, log=log)
    state = {"h_held": 0.0}

    # Act
    for i in range(60):
        rule(i, state)
    _, h, strike, tau, sig = log[-1]
    snap = today.snapshot(float(market.close.iloc[59]), 0.04, 0.01, 0.003, sig, strike, tau, 0.02, None)

    # Assert
    assert snap["hedge_ratio"] == pytest.approx(h, abs=1e-12)


def test_forward_gamma_is_slope_of_forward_delta_hedge_ratio():
    # Arrange
    S, K, tau, sig, rd, rf, eps = 150.0, 148.0, 0.8, 0.09, 0.01, 0.043, 1e-4

    # Act
    g = float(today.forward_gamma(S, K, tau, sig, rd, rf))
    from hedge_delta import gk
    h = lambda s: -gk.put_forward_delta(s, K, tau, sig, rd, rf)  # noqa: E731
    slope = -(h(S + eps) - h(S - eps)) / (2 * eps)

    # Assert
    assert g == pytest.approx(slope, rel=1e-6)


def test_headline_names_the_null_precisely_when_interval_includes_zero():
    # Arrange
    out = _out(win=False)

    # Act
    text = report.headline(out)

    # Assert
    assert text.startswith("Did not clear the pre-registered bar")
    assert "includes zero" in text and "+0.03" in text and "−0.47" in text
    assert "ΔSharpe +0.16, interval +0.02 to +0.31" in text
    assert "honest" not in text and "—" not in text


def test_headline_reports_win_when_rule_is_met():
    # Arrange
    out = _out(win=True, ci_hi=-0.0001)

    # Act
    text = report.headline(out)

    # Assert
    assert text.startswith("Cleared the pre-registered bar")
    assert "Did not" not in text


def test_placeholder_run_refuses_outputs_root(tmp_path, monkeypatch, capsys):
    # Arrange
    monkeypatch.chdir(tmp_path)

    # Act
    rc = cli.main(["run", "--placeholder-rates", "--out", "outputs"])

    # Assert
    assert rc == 2
    assert not (tmp_path / "outputs").exists()
    assert "Refusing" in capsys.readouterr().err


def test_placeholder_run_defaults_to_placeholder_subdirectory(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    pd.DataFrame({"close": [1.0, 2.0]}, index=pd.bdate_range("2020-01-01", periods=2)).to_parquet(tmp_path / "data" / "usdjpy_daily.parquet")
    from hedge_delta import charts, study
    monkeypatch.setattr(study, "run_all", lambda *a, **k: {"stub": 1})
    monkeypatch.setattr(charts, "make_all", lambda out, d, ph: [])
    monkeypatch.setattr(report, "write", lambda out, d, ph, x=None: d / "results.md")
    monkeypatch.setattr(report, "headline", lambda out: "stub")

    # Act
    rc = cli.main(["run", "--placeholder-rates"])

    # Assert
    assert rc == 0
    assert (tmp_path / "outputs" / "placeholder" / "run.pkl").exists()
    assert not (tmp_path / "outputs" / "run.pkl").exists()


def test_run_refuses_to_overwrite_existing_pickle(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "run.pkl").write_bytes(pickle.dumps({"keep": True}))

    # Act
    rc = cli.main(["run"])

    # Assert
    assert rc == 2
    assert pickle.loads((tmp_path / "outputs" / "run.pkl").read_bytes()) == {"keep": True}


def test_render_loads_pickle_and_does_not_rerun_the_study(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "run.pkl").write_bytes(pickle.dumps({"stub": 1}))
    from hedge_delta import charts, study
    seen = {}
    monkeypatch.setattr(study, "run_all", lambda *a, **k: pytest.fail("render must not re-run the study"))
    monkeypatch.setattr(charts, "make_all", lambda out, d, ph: seen.update(out=out, placeholder=ph) or [])
    monkeypatch.setattr(report, "write", lambda out, d, ph, x=None: d / "results.md")
    monkeypatch.setattr(report, "headline", lambda out: "stub")

    # Act
    rc = cli.main(["render"])

    # Assert
    assert rc == 0 and seen == {"out": {"stub": 1}, "placeholder": False}


def test_today_ignores_kappa_from_placeholder_results_and_labels_default(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "results.json").write_text(json.dumps({"placeholder": True, "kappa": 0.03}))

    # Act
    rc = cli.main(["today", "--spot", "150", "--r-usd", "0.04", "--r-jpy", "0.01", "--sigma", "0.09",
                   "--out", str(tmp_path / "page")])
    page = (tmp_path / "page" / "today.html").read_text(encoding="utf-8")

    # Assert
    assert rc == 0
    assert "0.02 (default)" in page and "0.03" not in page
    assert "If reset today" in page
