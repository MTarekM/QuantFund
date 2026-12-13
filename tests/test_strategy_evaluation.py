import pandas as pd
import pytest

from quantfund.strategy_evaluation import evaluate_registered_strategy
from quantfund.strategy_registry import StrategyRegistry


def sample_bars(count=240):
    index = pd.date_range("2024-01-01", periods=count, freq="D", tz="UTC")
    close = pd.Series([100 + i * 0.4 for i in range(count)], index=index, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.1,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 1000.0,
    }, index=index)


def test_evaluation_compares_strategy_to_buy_and_hold_and_flat():
    result = evaluate_registered_strategy(
        sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
        strategy_parameters={}, train_size=120, test_size=40, step_size=40,
        backtest_parameters={"fee_bps": 0, "slippage_bps": 0},
    )
    assert result["fold_count"] == 3
    assert result["comparison"]["benchmark"] == "long_only_buy_and_hold_per_test_fold"
    assert len(result["comparison"]["fold_benchmark_returns_pct"]) == 3
    assert result["comparison"]["flat_mean_fold_return_pct"] == 0
    assert result["strategy"]["version"] == "1.0.0"
    assert result["validation_status"] == "research_only_unverified_data"


def test_evaluation_rejects_insufficient_training_history():
    with pytest.raises(ValueError, match="at least 100"):
        evaluate_registered_strategy(
            sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
            strategy_parameters={}, train_size=80, test_size=40,
        )


def test_evaluation_rejects_unknown_backtest_parameter():
    with pytest.raises(ValueError, match="Unknown backtest parameters"):
        evaluate_registered_strategy(
            sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
            strategy_parameters={}, train_size=120, test_size=40,
            backtest_parameters={"signal_column": "injected"},
        )


def test_evaluation_rejects_unknown_strategy():
    with pytest.raises(KeyError):
        evaluate_registered_strategy(
            sample_bars(), registry=StrategyRegistry(), strategy_id="not_registered",
            strategy_parameters={}, train_size=120, test_size=40,
        )


def test_strategy_evaluation_api_persists_experiment(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    bars_payload = []
    frame = sample_bars(200)
    for timestamp, row in frame.iterrows():
        bars_payload.append({
            "timestamp": timestamp.isoformat(),
            "Open": float(row.Open),
            "High": float(row.High),
            "Low": float(row.Low),
            "Close": float(row.Close),
            "Volume": float(row.Volume),
        })
    client = TestClient(main.app)
    response = client.post("/api/strategy-evaluations", json={
        "market": "US",
        "symbol": "TEST",
        "timeframe": "1d",
        "strategy_id": "ema_momentum",
        "strategy_parameters": {},
        "train_size": 120,
        "test_size": 40,
        "step_size": 40,
        "backtest_parameters": {"fee_bps": 0, "slippage_bps": 0},
        "bars": bars_payload,
    })
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["evaluation_mode"] == "walk_forward"
    assert record["strategy"] == "ema_momentum"
    assert record["strategy_version"] == "1.0.0"
    assert record["provenance_status"] == "unverified_user_supplied"
    assert record["execution_authority"] == "none"
    listed = client.get("/api/experiments")
    assert listed.status_code == 200
    assert listed.json()[0]["id"] == record["id"]


def test_strategy_catalog_api_lists_registered_strategies():
    from fastapi.testclient import TestClient
    from quantfund.api.main import app

    response = TestClient(app).get("/api/strategies")
    assert response.status_code == 200
    assert {item["strategy_id"] for item in response.json()} == {
        "ema_momentum", "trend_pullback", "volatility_breakout"
    }
    status = TestClient(app).get("/api/status").json()
    assert status["strategy_count"] == 3


def test_untouched_holdout_is_separate_from_development_folds():
    from quantfund.strategy_evaluation import evaluate_with_untouched_holdout

    frame = sample_bars(240)
    result = evaluate_with_untouched_holdout(
        frame,
        registry=StrategyRegistry(),
        strategy_id="ema_momentum",
        strategy_parameters={},
        development_train_size=100,
        development_test_size=40,
        development_step_size=40,
        holdout_size=40,
        backtest_parameters={"fee_bps": 0, "slippage_bps": 0},
    )
    assert result["mode"] == "walk_forward_plus_untouched_holdout"
    assert result["development"]["fold_count"] == 3
    assert result["holdout"]["fold_count"] == 1
    assert result["holdout"]["folds"][0]["test_start"] == frame.index[-40].isoformat()
    assert result["holdout"]["folds"][0]["test_end"] == frame.index[-1].isoformat()
    assert result["validation_status"] == "untouched_holdout_unverified_data"
    assert "Do not tune" in result["holdout_policy"]


def test_untouched_holdout_rejects_invalid_or_overlapping_split():
    from quantfund.strategy_evaluation import evaluate_with_untouched_holdout

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_with_untouched_holdout(
            sample_bars(), registry=StrategyRegistry(), strategy_id="ema_momentum",
            strategy_parameters={}, development_train_size=100,
            development_test_size=20, holdout_size=0,
        )
    with pytest.raises(ValueError, match="leave at least one development"):
        evaluate_with_untouched_holdout(
            sample_bars(120), registry=StrategyRegistry(), strategy_id="ema_momentum",
            strategy_parameters={}, development_train_size=100,
            development_test_size=20, holdout_size=20,
        )


def test_strategy_evaluation_api_records_untouched_holdout(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    frame = sample_bars(240)
    bars_payload = [{
        "timestamp": timestamp.isoformat(),
        "Open": float(row.Open),
        "High": float(row.High),
        "Low": float(row.Low),
        "Close": float(row.Close),
        "Volume": float(row.Volume),
    } for timestamp, row in frame.iterrows()]
    response = TestClient(main.app).post("/api/strategy-evaluations", json={
        "market": "EGX",
        "symbol": "COMI",
        "timeframe": "1d",
        "strategy_id": "ema_momentum",
        "train_size": 100,
        "test_size": 40,
        "step_size": 40,
        "holdout_size": 40,
        "bars": bars_payload,
    })
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["evaluation_mode"] == "walk_forward_plus_untouched_holdout"
    assert record["parameters"]["holdout_size"] == 40
    assert record["result"]["holdout"]["fold_count"] == 1
    assert record["result"]["development"]["fold_count"] == 3
    assert record["execution_authority"] == "none"


def test_strategy_sweep_runs_all_registered_strategies_and_persists_batch(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    frame = sample_bars(240)
    bars_payload = [{
        "timestamp": timestamp.isoformat(),
        "Open": float(row.Open),
        "High": float(row.High),
        "Low": float(row.Low),
        "Close": float(row.Close),
        "Volume": float(row.Volume),
    } for timestamp, row in frame.iterrows()]
    client = TestClient(main.app)
    response = client.post("/api/strategy-sweep", json={
        "market": "US",
        "symbol": "TEST",
        "timeframe": "1d",
        "train_size": 100,
        "test_size": 40,
        "step_size": 40,
        "holdout_size": 40,
        "bars": bars_payload,
    })
    assert response.status_code == 200, response.text
    batch = response.json()
    assert len(batch["evaluations"]) == 3
    assert batch["execution_authority"] == "none"
    assert "No automatic winner" in batch["selection_policy"]
    records = client.get("/api/experiments").json()
    assert len(records) == 3
    assert {record["research_batch_id"] for record in records} == {batch["research_batch_id"]}
    assert {record["evaluation_mode"] for record in records} == {
        "walk_forward_plus_untouched_holdout"
    }
    retrieved = client.get(f"/api/strategy-sweeps/{batch['research_batch_id']}")
    assert retrieved.status_code == 200
    assert retrieved.json()["experiment_count"] == 3


def test_strategy_sweep_rejects_unknown_strategy_parameter_group(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    frame = sample_bars(200)
    bars_payload = [{
        "timestamp": timestamp.isoformat(),
        "Open": float(row.Open),
        "High": float(row.High),
        "Low": float(row.Low),
        "Close": float(row.Close),
        "Volume": float(row.Volume),
    } for timestamp, row in frame.iterrows()]
    response = TestClient(main.app).post("/api/strategy-sweep", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d",
        "train_size": 100, "test_size": 40,
        "strategy_parameters": {"unregistered_strategy": {}},
        "bars": bars_payload,
    })
    assert response.status_code == 422


def test_failed_strategy_sweep_does_not_persist_partial_batch(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    frame = sample_bars(200)
    bars_payload = [{
        "timestamp": timestamp.isoformat(),
        "Open": float(row.Open),
        "High": float(row.High),
        "Low": float(row.Low),
        "Close": float(row.Close),
        "Volume": float(row.Volume),
    } for timestamp, row in frame.iterrows()]
    client = TestClient(main.app)
    response = client.post("/api/strategy-sweep", json={
        "market": "US",
        "symbol": "TEST",
        "timeframe": "1d",
        "train_size": 100,
        "test_size": 40,
        "backtest_parameters": {"risk_fraction": 2},
        "bars": bars_payload,
    })
    assert response.status_code == 422
    assert client.get("/api/experiments").json() == []
