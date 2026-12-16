import pandas as pd
import pytest

from signalforge import PipelineConfig, run_pipeline
from signalforge.data import make_synthetic_prices
from signalforge.labels import forward_returns
from signalforge.markets import get_market
from signalforge.metrics import information_coefficient
from signalforge.sentiment import (
    LexiconScorer,
    TransformerScorer,
    assign_bar_dates,
    build_sentiment_features,
    make_synthetic_news,
)


@pytest.fixture(scope="module")
def prices():
    return make_synthetic_prices(n_assets=6, n_days=700, seed=9)


def _bars():
    return pd.bdate_range("2024-01-01", periods=30)  # Mon 1 Jan 2024 ...


def test_lexicon_scores_direction_negation_and_neutral():
    sc = LexiconScorer()
    assert sc.score_one("ACME beats estimates and raises guidance") == pytest.approx(1.0)
    assert sc.score_one("ACME shares plunge amid investigation and lawsuit") < -0.9
    assert sc.score_one("ACME is not strong") < 0  # negation flips the sign
    assert sc.score_one("ACME schedules annual meeting") == 0.0
    assert sc.score_one("ACME sharply cuts outlook") == pytest.approx(-1.0)
    mixed = sc.score_one("ACME beats estimates but faces lawsuit and recall")
    assert -1 < mixed < 1
    assert LexiconScorer(positive=["moon"], negative=["rug"]).score_one("to the moon") == 1.0


def test_transformer_scorer_with_a_stub_model():
    def stub(batch):
        return [
            [
                {"label": "positive", "score": 0.7},
                {"label": "negative", "score": 0.1},
                {"label": "neutral", "score": 0.2},
            ]
            for _ in batch
        ]

    out = TransformerScorer(pipeline_fn=stub, batch_size=2).score(["a", "b", "c"])
    assert out.tolist() == pytest.approx([0.6, 0.6, 0.6])


def test_headlines_roll_to_the_next_bar_after_the_close():
    bars = _bars()
    ts = pd.Series(
        pd.to_datetime(
            [
                "2024-01-02 15:59",  # Tue, before 16:00 close -> Tue
                "2024-01-02 16:00",  # exactly at close        -> Wed
                "2024-01-05 20:00",  # Fri evening             -> Mon
                "2024-01-06 10:00",  # Saturday                -> Mon
                "2024-01-03 09:00",  # Wed morning             -> Wed
            ]
        )
    )
    got = assign_bar_dates(ts, bars, "16:00")
    assert list(got) == list(
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-08", "2024-01-08", "2024-01-03"])
    )


def test_headlines_after_the_last_bar_are_dropped_and_tz_is_required():
    bars = _bars()
    late = pd.Series(pd.to_datetime(["2030-01-01 10:00", "2024-01-03 10:00"]))
    assert len(assign_bar_dates(late, bars)) == 1
    aware = pd.Series(pd.to_datetime(["2024-01-03 15:00"]).tz_localize("UTC"))
    with pytest.raises(ValueError, match="tz"):
        assign_bar_dates(aware, bars)
    # 15:00 UTC is 20:30 in Kolkata: after the 15:30 close, so it rolls to the next bar
    got = assign_bar_dates(aware, bars, "15:30", tz="Asia/Kolkata")
    assert got.iloc[0] == pd.Timestamp("2024-01-04")


def test_market_close_times_drive_alignment():
    ts = pd.Series(pd.to_datetime(["2024-01-03 15:45", "2024-01-03 23:59"]))
    bars = _bars()
    us = assign_bar_dates(ts, bars, get_market("us_equity").close_time)  # 16:00 close
    india = assign_bar_dates(ts, bars, get_market("india_equity").close_time)  # 15:30 close
    crypto = assign_bar_dates(ts, pd.date_range("2024-01-01", periods=10), "24:00")
    assert list(us) == list(pd.to_datetime(["2024-01-03", "2024-01-04"]))
    assert list(india) == list(pd.to_datetime(["2024-01-04", "2024-01-04"]))
    assert list(crypto) == list(pd.to_datetime(["2024-01-03", "2024-01-03"]))  # same-day bar


def test_after_close_news_is_invisible_until_the_next_bar(prices):
    day = prices.index[100]
    news = pd.DataFrame(
        {
            "timestamp": [day + pd.Timedelta(hours=18)],  # 18:00, after the 16:00 close
            "ticker": [prices.columns[0]],
            "headline": ["good news: record profit and strong growth"],
        }
    )
    feats = build_sentiment_features(news, prices, close_time="16:00")
    a = prices.columns[0]
    assert feats.loc[(day, a), "news_count"] == 0.0
    assert feats.loc[(day, a), "news_sent_ewm"] == 0.0
    nxt = prices.index[101]
    assert feats.loc[(nxt, a), "news_count"] > 0
    assert feats.loc[(nxt, a), "news_sent_1d"] > 0.9
    assert feats.loc[(prices.index[103], a), "news_sent_ewm"] > 0  # decays but persists


def test_features_do_not_depend_on_later_news(prices):
    news = make_synthetic_news(prices, seed=2)
    cutoff = prices.index[400]
    full = build_sentiment_features(news, prices)
    early = build_sentiment_features(news[news["timestamp"] < cutoff], prices)
    before = full.index.get_level_values("date") < cutoff
    pd.testing.assert_frame_equal(full[before], early[before])


def test_inputs_precomputed_sentiment_unknown_tickers_and_errors(prices):
    day = prices.index[50]
    news = pd.DataFrame(
        {
            "timestamp": [day + pd.Timedelta(hours=9)] * 2,
            "ticker": [prices.columns[1], "NOT_IN_UNIVERSE"],
            "sentiment": [0.8, -0.9],
        }
    )
    f = build_sentiment_features(news, prices)
    assert f.loc[(day, prices.columns[1]), "news_sent_1d"] == pytest.approx(0.8)
    assert set(f.index.get_level_values("ticker")) == set(prices.columns)
    with pytest.raises(ValueError):
        build_sentiment_features(pd.DataFrame({"foo": [1]}), prices)
    with pytest.raises(ValueError):
        build_sentiment_features(
            pd.DataFrame({"timestamp": [day], "ticker": [prices.columns[0]]}), prices
        )


def test_synthetic_news_is_reproducible_and_directionally_informative(prices):
    a = make_synthetic_news(prices, seed=4)
    b = make_synthetic_news(prices, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert (a["timestamp"].dt.hour >= 16).any()  # some land after the close
    feats = build_sentiment_features(a, prices)
    ic = information_coefficient(feats["news_sent_ewm"], forward_returns(prices, 5))
    assert ic.mean() > 0.02  # planted tone-vs-future-return link survives the pipeline


def test_sentiment_features_flow_through_the_pipeline(prices):
    feats = build_sentiment_features(make_synthetic_news(prices, seed=2), prices)
    cfg = PipelineConfig(n_splits=3, min_train_days=300, model="logit")
    res = run_pipeline(prices, cfg, extra_features=feats)
    assert not res.scores.empty
    assert "news_sent_ewm" in set(res.importance["feature"])
    plain = run_pipeline(prices, cfg)
    assert "news_sent_ewm" not in set(plain.importance["feature"])
