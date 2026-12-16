from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def _run(select=None, checks=()):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    if select:
        for label, value in select.items():
            [w for w in at.selectbox if w.label == label][0].set_value(value)
    for label in checks:
        [c for c in at.checkbox if c.label.startswith(label)][0].check()
    [b for b in at.button if b.label == "Run pipeline"][0].click().run()
    return at


def test_dashboard_default_run():
    at = _run()
    assert not at.exception, at.exception
    assert [m.label for m in at.metric][:2] == ["Net Sharpe", "CAGR (net)"]


def test_dashboard_india_with_options():
    at = _run({"Market preset": "india_equity"}, checks=["Conformal"])
    assert not at.exception, at.exception
    assert not at.error
