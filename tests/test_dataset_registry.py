import pandas as pd
import pytest

from quantfund.dataset_registry import build_dataset_record
from quantfund.market_data import SuppliedBarsAdapter, assess_market_data
from quantfund.models import Market, Timeframe


def sample_bars(count=240):
    index = pd.date_range("2024-01-01", periods=count, freq="D", tz="UTC")
    close = pd.Series([100 + i * 0.3 for i in range(count)], index=index, dtype=float)
    return pd.DataFrame({
        "Open": close - 0.1,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 1000.0,
    }, index=index)


def rows_from_frame(frame):
    return [{
        "timestamp": timestamp.isoformat(),
        "Open": float(row.Open),
        "High": float(row.High),
        "Low": float(row.Low),
        "Close": float(row.Close),
        "Volume": float(row.Volume),
    } for timestamp, row in frame.iterrows()]


def test_dataset_record_preserves_fingerprint_and_unverified_manifest():
    frame = sample_bars()
    adapter = SuppliedBarsAdapter()
    loaded, manifest = adapter.load(rows_from_frame(frame), Market.US, "TEST", Timeframe.D1)
    quality = assess_market_data(loaded, manifest)
    record = build_dataset_record(loaded, manifest)
    assert quality["structure_status"] == "valid"
    assert record["row_count"] == 240
    assert record["symbol"] == "TEST"
    assert record["market"] == "US"
    assert record["timeframe"] == "1d"
    assert record["provenance_status"] == "unverified_user_supplied"
    assert record["execution_authority"] == "none"
    assert len(record["dataset_sha256"]) == 64
    assert record["bars"][0]["timestamp"] == frame.index[0].isoformat()


def test_dataset_api_persists_and_reuses_dataset_for_sweep(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    saved = client.post("/api/datasets", json={
        "market": "US",
        "symbol": "TEST",
        "timeframe": "1d",
        "bars": rows_from_frame(sample_bars()),
    })
    assert saved.status_code == 200, saved.text
    dataset = saved.json()
    assert dataset["row_count"] == 240
    assert dataset["provenance_status"] == "unverified_user_supplied"
    assert dataset["manifest"]["source_timezone_name"] == "explicit_offsets"
    assert "bars" not in dataset
    assert len(client.get(f"/api/datasets/{dataset['id']}/bars").json()["bars"]) == 240
    sweep = client.post("/api/strategy-sweep", json={
        "dataset_id": dataset["id"],
        "train_size": 100,
        "test_size": 40,
        "step_size": 40,
        "holdout_size": 40,
    })
    assert sweep.status_code == 200, sweep.text
    records = client.get("/api/experiments").json()
    assert len(records) == 3
    assert {record["dataset_id"] for record in records} == {dataset["id"]}


def test_dataset_api_rejects_metadata_mismatch_on_reuse(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    saved = client.post("/api/datasets", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d",
        "bars": rows_from_frame(sample_bars()),
    }).json()
    response = client.post("/api/strategy-sweep", json={
        "dataset_id": saved["id"], "market": "EGX",
        "train_size": 100, "test_size": 40,
    })
    assert response.status_code == 422


def test_dataset_api_rejects_naive_timestamps(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    bars = rows_from_frame(sample_bars())
    bars[0]["timestamp"] = "2024-01-01T00:00:00"
    response = TestClient(main.app).post("/api/datasets", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d", "bars": bars,
    })
    assert response.status_code == 422
    assert "explicit timezone offset" in response.text


def test_strategy_sweep_rejects_naive_inline_timestamps(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    bars = rows_from_frame(sample_bars(160))
    bars[0]["timestamp"] = "2024-01-01T00:00:00"
    response = TestClient(main.app).post("/api/strategy-sweep", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d",
        "train_size": 100, "test_size": 40, "bars": bars,
    })
    assert response.status_code == 422
    assert "explicit timezone offset" in response.text


def csv_text(count=120, aware=False):
    lines = ["timestamp,open,high,low,close,volume"]
    start = pd.Timestamp("2025-01-01T10:00:00+02:00" if aware else "2025-01-01T10:00:00")
    for i in range(count):
        stamp = (start + pd.Timedelta(minutes=15 * i)).isoformat()
        close = 100 + i * 0.1
        lines.append(f"{stamp},{close - 0.1},{close + 1},{close - 1},{close},1000")
    return "\n".join(lines)


def test_csv_dataset_import_requires_timezone_for_naive_timestamps(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    response = client.post(
        "/api/datasets/csv?market=EGX&symbol=COMI&timeframe=15m",
        content=csv_text().encode(),
        headers={"Content-Type": "text/csv"},
    )
    assert response.status_code == 422
    assert "timezone_name" in response.text


def test_csv_dataset_import_localizes_explicit_timezone_and_normalizes_utc(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    response = client.post(
        "/api/datasets/csv?market=EGX&symbol=COMI&timeframe=15m&timezone_name=Africa%2FCairo",
        content=csv_text().encode(),
        headers={"Content-Type": "text/csv"},
    )
    assert response.status_code == 200, response.text
    dataset = response.json()
    assert dataset["manifest"]["source_timezone_name"] == "Africa/Cairo"
    bars = client.get(f"/api/datasets/{dataset['id']}/bars").json()["bars"]
    assert bars[0]["timestamp"] == "2025-01-01T08:00:00+00:00"


def test_csv_dataset_import_converts_explicit_offsets_without_timezone_guess(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    response = client.post(
        "/api/datasets/csv?market=EGX&symbol=COMI&timeframe=15m",
        content=csv_text(aware=True).encode(),
        headers={"Content-Type": "text/csv"},
    )
    assert response.status_code == 200, response.text
    dataset = response.json()
    bars = client.get(f"/api/datasets/{dataset['id']}/bars").json()["bars"]
    assert bars[0]["timestamp"] == "2025-01-01T08:00:00+00:00"


def test_single_strategy_evaluation_can_reuse_persisted_dataset(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    dataset = client.post("/api/datasets", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d",
        "bars": rows_from_frame(sample_bars()),
    }).json()
    response = client.post("/api/strategy-evaluations", json={
        "dataset_id": dataset["id"],
        "strategy_id": "ema_momentum",
        "train_size": 100,
        "test_size": 40,
        "holdout_size": 40,
    })
    assert response.status_code == 200, response.text
    assert response.json()["dataset_id"] == dataset["id"]


def test_registered_strategy_experiment_replays_against_exact_dataset(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    client = TestClient(main.app)
    dataset = client.post("/api/datasets", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d",
        "bars": rows_from_frame(sample_bars()),
    }).json()
    created = client.post("/api/strategy-evaluations", json={
        "dataset_id": dataset["id"],
        "strategy_id": "ema_momentum",
        "train_size": 100,
        "test_size": 40,
        "holdout_size": 40,
    })
    assert created.status_code == 200, created.text
    original = created.json()
    replayed = client.post(f"/api/experiments/{original['id']}/replay")
    assert replayed.status_code == 200, replayed.text
    record = replayed.json()
    assert record["id"] != original["id"]
    assert record["parent_experiment_id"] == original["id"]
    assert record["dataset_sha256"] == original["dataset_sha256"]
    assert record["dataset_id"] == dataset["id"]
    assert record["strategy_version"] == original["strategy_version"]
    assert record["code_version_verified"] is False
    assert record["execution_authority"] == "none"


def test_experiment_replay_rejects_known_code_version_mismatch(monkeypatch):
    from fastapi.testclient import TestClient
    from quantfund import storage
    from quantfund.api import main

    monkeypatch.setattr(main, "store", storage.SQLiteStore("sqlite:///:memory:"))
    monkeypatch.setattr(main.settings, "code_version", "commit-a")
    client = TestClient(main.app)
    dataset = client.post("/api/datasets", json={
        "market": "US", "symbol": "TEST", "timeframe": "1d",
        "bars": rows_from_frame(sample_bars()),
    }).json()
    original = client.post("/api/strategy-evaluations", json={
        "dataset_id": dataset["id"], "strategy_id": "ema_momentum",
        "train_size": 100, "test_size": 40,
    }).json()
    monkeypatch.setattr(main.settings, "code_version", "commit-b")
    replay = client.post(f"/api/experiments/{original['id']}/replay")
    assert replay.status_code == 409
    assert "Code version differs" in replay.text
