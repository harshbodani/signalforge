import pandas as pd
import pytest

from signalforge.cli import main


def test_markets_lists_presets(capsys):
    assert main(["markets"]) == 0
    out = capsys.readouterr().out
    assert "india_equity" in out and "approximate" in out


def test_demo_with_market_and_options(tmp_path, capsys):
    rc = main(
        [
            "demo",
            "--market",
            "india_equity",
            "--conformal",
            "--vol-target",
            "0.1",
            "--rebalance-every",
            "5",
            "--synthetic-news",
            "--model",
            "logit",
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0 and (tmp_path / "signals_latest.csv").exists()
    sig = pd.read_csv(tmp_path / "signals_latest.csv")
    assert "price" in sig.columns and (sig["weight"] >= 0).all()  # India preset is long-only
    assert "synthetic" in capsys.readouterr().out


def test_compare_and_capacity(capsys):
    assert main(["compare", "--synthetic", "--splits", "3"]) == 0
    assert "logit" in capsys.readouterr().out
    assert main(["capacity", "--synthetic", "--splits", "3", "--capitals", "1e6", "1e8"]) == 0
    assert "pct_days_over_participation_cap" in capsys.readouterr().out


def test_orders_dry_run_and_safety(tmp_path, capsys):
    main(["demo", "--splits", "3", "--model", "logit", "--out", str(tmp_path)])
    sig = str(tmp_path / "signals_latest.csv")
    assert main(["orders", "--signals", sig, "--capital", "100000"]) == 0
    assert "nothing sent" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["orders", "--signals", sig, "--capital", "100000", "--max-gross", "0.01"])


def test_submit_needs_keys(tmp_path, monkeypatch):
    main(["demo", "--splits", "3", "--model", "logit", "--out", str(tmp_path)])
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET_KEY", raising=False)
    with pytest.raises(ValueError):
        main(
            [
                "orders",
                "--signals",
                str(tmp_path / "signals_latest.csv"),
                "--capital",
                "1000",
                "--submit",
            ]
        )
