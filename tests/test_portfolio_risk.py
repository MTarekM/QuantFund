import numpy as np
import pandas as pd
import pytest

from quantfund.portfolio_risk import analyze_portfolio_risk


def make_frame(count=120, drift=0.001, volatility=0.01, offset=0):
    index = pd.date_range("2025-01-01", periods=count, freq="D", tz="UTC")
    steps = np.array([drift + volatility * np.sin(i * 1.7) for i in range(count)])
    close = 100 * np.cumprod(1 + steps) + offset
    close = pd.Series(close, index=index)
    return pd.DataFrame({
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": 10000.0,
    }, index=index)


def test_portfolio_risk_reports_long_only_metrics_and_correlations():
    result = analyze_portfolio_risk({
        "AAA": make_frame(drift=0.001, volatility=0.01),
        "BBB": make_frame(drift=0.0005, volatility=0.015, offset=20),
    }, weights={"AAA": 0.6, "BBB": 0.3}, initial_equity=50_000)
    assert result["mode"] == "historical_portfolio_risk_only"
    assert result["weights"] == {"AAA": 0.6, "BBB": 0.3}
    assert result["cash_weight_pct"] == 10.0
    assert result["gross_exposure_pct"] == 90.0
    assert result["observations"] == 119
    assert result["final_equity"] > 0
    assert result["historical_var_95_pct"] is not None
    assert result["historical_cvar_99_pct"] is not None
    assert result["correlation_matrix"]["AAA"]["BBB"] is not None
    assert result["stress_scenarios"]["parallel_down_10_pct"]["portfolio_return_pct"] == -9.0
    assert result["stress_scenarios"]["parallel_down_10_pct"]["pnl"] == -4500.0
    assert result["execution_authority"] == "none"
    assert result["costs_included"] is False


def test_portfolio_risk_defaults_to_equal_weights():
    result = analyze_portfolio_risk({
        "AAA": make_frame(),
        "BBB": make_frame(offset=10),
    })
    assert result["weights"] == {"AAA": 0.5, "BBB": 0.5}


@pytest.mark.parametrize("weights", [
    {"AAA": 0.8, "BBB": 0.4},
    {"AAA": -0.2, "BBB": 0.8},
    {"AAA": 0.5},
    {"AAA": 0, "BBB": 0},
])
def test_portfolio_risk_rejects_invalid_weights(weights):
    with pytest.raises(ValueError):
        analyze_portfolio_risk({"AAA": make_frame(), "BBB": make_frame(offset=10)}, weights=weights)


def test_portfolio_risk_rejects_naive_timestamps():
    frame = make_frame()
    frame.index = frame.index.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        analyze_portfolio_risk({"AAA": frame})


def test_portfolio_risk_requires_synchronized_history():
    with pytest.raises(ValueError, match="31 synchronized"):
        analyze_portfolio_risk({
            "AAA": make_frame(120),
            "BBB": make_frame(120).iloc[-20:],
        })


def test_portfolio_risk_reports_null_correlation_for_constant_returns():
    frame = make_frame(drift=0, volatility=0)
    result = analyze_portfolio_risk({"AAA": frame})
    assert result["correlation_matrix"]["AAA"]["AAA"] is None
    assert result["sharpe_ratio_zero_risk_free"] is None


def test_portfolio_risk_rejects_boolean_equity():
    with pytest.raises(ValueError, match="numeric"):
        analyze_portfolio_risk({"AAA": make_frame()}, initial_equity=True)


def rows_for_api(frame):
    return [{
        "timestamp": timestamp.isoformat(),
        "Open": float(row.Open),
        "High": float(row.High),
        "Low": float(row.Low),
        "Close": float(row.Close),
        "Volume": float(row.Volume),
    } for timestamp, row in frame.iterrows()]


def test_portfolio_risk_api_persists_and_retrieves_analysis(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    datasets = []
    for symbol, frame in [
        ("AAA", make_frame(drift=0.001)),
        ("BBB", make_frame(drift=0.0005, offset=15)),
    ]:
        response = client.post("/api/datasets", json={
            "market": "US", "symbol": symbol, "timeframe": "1d",
            "bars": rows_for_api(frame),
        })
        assert response.status_code == 200, response.text
        datasets.append(response.json())

    response = client.post("/api/portfolio/risk", json={
        "dataset_ids": [item["id"] for item in datasets],
        "weights": {"AAA": 0.6, "BBB": 0.4},
        "initial_equity": 25_000,
    })
    assert response.status_code == 200, response.text
    analysis = response.json()
    assert analysis["provenance_status"] == "unverified_user_supplied"
    assert analysis["result"]["gross_exposure_pct"] == 100.0
    assert analysis["execution_authority"] == "none"
    retrieved = client.get(f"/api/portfolio/analyses/{analysis['id']}")
    assert retrieved.status_code == 200
    assert retrieved.json()["dataset_ids"] == analysis["dataset_ids"]
    assert client.get("/api/portfolio/analyses").json()[0]["id"] == analysis["id"]


def test_portfolio_risk_api_requires_daily_datasets(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    dataset = client.post("/api/datasets", json={
        "market": "US", "symbol": "AAA", "timeframe": "4h",
        "bars": rows_for_api(make_frame()),
    }).json()
    response = client.post("/api/portfolio/risk", json={"dataset_ids": [dataset["id"]]})
    assert response.status_code == 422
    assert "daily" in response.text


def test_portfolio_risk_api_rejects_duplicate_symbols(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    ids = []
    for _ in range(2):
        dataset = client.post("/api/datasets", json={
            "market": "US", "symbol": "AAA", "timeframe": "1d",
            "bars": rows_for_api(make_frame()),
        }).json()
        ids.append(dataset["id"])
    response = client.post("/api/portfolio/risk", json={"dataset_ids": ids})
    assert response.status_code == 422
    assert "one dataset per symbol" in response.text


def test_portfolio_risk_api_rejects_cross_market_without_fx(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    ids = []
    for market, symbol in [("EGX", "AAA"), ("US", "BBB")]:
        dataset = client.post("/api/datasets", json={
            "market": market, "symbol": symbol, "timeframe": "1d",
            "bars": rows_for_api(make_frame()),
        }).json()
        ids.append(dataset["id"])
    response = client.post("/api/portfolio/risk", json={"dataset_ids": ids})
    assert response.status_code == 422
    assert "FX conversion" in response.text


def test_portfolio_drawdown_includes_initial_capital_peak():
    index = pd.date_range("2025-01-01", periods=40, freq="D", tz="UTC")
    close = pd.Series([100.0, 90.0] + [90.0 + i for i in range(1, 39)], index=index)
    frame = pd.DataFrame({
        "Open": close,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": 1000.0,
    }, index=index)
    result = analyze_portfolio_risk({"AAA": frame})
    assert result["maximum_drawdown_pct"] <= -10.0
