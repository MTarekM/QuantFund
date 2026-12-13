from quantfund.models import AgentTask, Market, PaperOrder, TaskStatus, Timeframe
from quantfund.storage import SQLiteStore
from quantfund.workflow import ResearchOrchestrator


def make_task():
    return AgentTask(
        title="Test research",
        objective="Persist this task",
        assigned_agent="data_engineer",
        market=Market.US,
        symbols=["AAPL"],
        timeframe=Timeframe.H4,
    )


def make_order():
    return PaperOrder(
        proposal_id="proposal-1",
        symbol="AAPL",
        side="long",
        quantity=2,
        reference_price=100,
        simulated_fill_price=100.05,
    )


def test_task_survives_store_recreation(tmp_path):
    url = f"sqlite:///{tmp_path / 'quantfund.db'}"
    first = SQLiteStore(url)
    task = make_task()
    task.status = TaskStatus.REVIEW
    task.audit.append({"event": "test"})
    first.save_task(task)

    second = SQLiteStore(url)
    restored = second.get_task(task.id)
    assert restored is not None
    assert restored.status == TaskStatus.REVIEW
    assert restored.audit[-1]["event"] == "test"
    assert second.list_tasks()[0].id == task.id


def test_paper_order_survives_store_recreation(tmp_path):
    url = f"sqlite:///{tmp_path / 'quantfund.db'}"
    first = SQLiteStore(url)
    order = make_order()
    first.save_order(order)

    second = SQLiteStore(url)
    restored = second.list_orders()
    assert len(restored) == 1
    assert restored[0].id == order.id
    assert restored[0].paper_only is True


def test_in_memory_store_supports_round_trip():
    store = SQLiteStore("sqlite:///:memory:")
    task = make_task()
    store.save_task(task)
    assert store.get_task(task.id).title == task.title


def test_non_sqlite_database_url_is_rejected():
    try:
        SQLiteStore("postgresql://localhost/quantfund")
    except ValueError as exc:
        assert "SQLite" in str(exc)
    else:
        raise AssertionError("Unsupported database URL must be rejected")

def test_orchestrator_restores_tasks_after_restart(tmp_path):
    url = f"sqlite:///{tmp_path / 'workflow.db'}"
    first = SQLiteStore(url)
    flow = ResearchOrchestrator(store=first)
    task = flow.create_task(make_task())
    completed = flow.run_task(task.id)
    assert completed.status == TaskStatus.REVIEW

    second = SQLiteStore(url)
    restored_flow = ResearchOrchestrator(store=second)
    restored = restored_flow.tasks[task.id]
    assert restored.status == TaskStatus.REVIEW
    assert restored.result["execution_authority"] == "none"
    assert [event["event"] for event in restored.audit] == [
        "task_created", "task_started", "agent_completed"
    ]


def make_experiment(experiment_id):
    return {
        "id": experiment_id,
        "created_at": "2026-12-13T00:00:00+00:00",
        "market": "US",
        "symbol": "AAPL",
        "strategy": "ema_momentum",
        "dataset_sha256": "a" * 64,
        "metrics": {},
    }


def test_experiment_batch_persists_all_records():
    store = SQLiteStore("sqlite:///:memory:")
    records = [make_experiment("exp-1"), make_experiment("exp-2")]
    saved = store.save_experiments(records)
    assert saved == records
    assert {item["id"] for item in store.list_experiments()} == {"exp-1", "exp-2"}


def test_experiment_batch_validates_all_records_before_writing():
    store = SQLiteStore("sqlite:///:memory:")
    valid = make_experiment("exp-valid")
    invalid = make_experiment("exp-invalid")
    invalid["metrics"] = {"not_json_safe": float("nan")}
    try:
        store.save_experiments([valid, invalid])
    except ValueError:
        pass
    else:
        raise AssertionError("Non-finite experiment metrics must be rejected")
    assert store.list_experiments() == []


def test_research_batch_lookup_and_legacy_schema_migration(tmp_path):
    import sqlite3

    path = tmp_path / "legacy.db"
    connection = sqlite3.connect(path)
    connection.execute("""
        CREATE TABLE experiment_runs (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            market TEXT NOT NULL,
            symbol TEXT NOT NULL,
            strategy TEXT NOT NULL,
            dataset_sha256 TEXT NOT NULL,
            payload TEXT NOT NULL
        )
    """)
    connection.commit()
    connection.close()

    store = SQLiteStore(f"sqlite:///{path}")
    records = [
        {**make_experiment("batch-exp-1"), "research_batch_id": "batch-1"},
        {**make_experiment("batch-exp-2"), "research_batch_id": "batch-1"},
    ]
    store.save_experiments(records)
    restored = store.list_experiments_by_batch("batch-1")
    assert [item["id"] for item in restored] == ["batch-exp-1", "batch-exp-2"]
    assert store.list_experiments_by_batch("missing") == []


def test_agent_run_survives_store_recreation_and_is_listable(tmp_path):
    url = f"sqlite:///{tmp_path / 'agent-runs.db'}"
    first = SQLiteStore(url)
    record = {
        "id": "run-1",
        "agent_id": "cro",
        "created_at": "2026-12-13T00:00:00+00:00",
        "status": "completed",
        "analysis_mode": "llm",
        "request_sha256": "a" * 64,
        "response_sha256": "b" * 64,
        "result": {"execution_authority": "none"},
    }
    first.save_agent_run(record)
    second = SQLiteStore(url)
    assert second.get_agent_run("run-1") == record
    assert second.list_agent_runs() == [record]


def test_agent_run_schema_migrates_to_panel_id(tmp_path):
    import sqlite3

    path = tmp_path / "legacy-agent-runs.db"
    connection = sqlite3.connect(path)
    connection.execute("""
        CREATE TABLE agent_runs (
            id TEXT PRIMARY KEY,
            agent_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            request_sha256 TEXT,
            response_sha256 TEXT,
            payload TEXT NOT NULL
        )
    """)
    connection.commit()
    connection.close()

    store = SQLiteStore(f"sqlite:///{path}")
    record = {
        "id": "panel-run-1",
        "agent_id": "cro",
        "created_at": "2026-12-13T00:00:00+00:00",
        "status": "completed",
        "analysis_mode": "llm",
        "panel_id": "panel-1",
        "result": {"execution_authority": "none"},
    }
    store.save_agent_run(record)
    assert store.list_agent_runs_by_panel("panel-1") == [record]


def test_dataset_persists_across_store_recreation(tmp_path):
    url = f"sqlite:///{tmp_path / 'datasets.db'}"
    first = SQLiteStore(url)
    dataset = {
        "id": "dataset-1",
        "created_at": "2026-12-13T00:00:00+00:00",
        "market": "EGX",
        "symbol": "COMI",
        "timeframe": "1d",
        "dataset_sha256": "c" * 64,
        "bars": [{"timestamp": "2026-01-01T00:00:00+00:00"}],
    }
    first.save_dataset(dataset)
    second = SQLiteStore(url)
    assert second.get_dataset("dataset-1") == dataset
    assert second.list_datasets()[0]["id"] == "dataset-1"


def test_portfolio_analysis_persists_across_store_recreation(tmp_path):
    url = f"sqlite:///{tmp_path / 'portfolio.db'}"
    first = SQLiteStore(url)
    analysis = {
        "id": "portfolio-1",
        "created_at": "2026-12-13T00:00:00+00:00",
        "dataset_ids": ["dataset-a", "dataset-b"],
        "result": {"maximum_drawdown_pct": -8.5},
    }
    first.save_portfolio_analysis(analysis)
    second = SQLiteStore(url)
    assert second.get_portfolio_analysis("portfolio-1") == analysis
    assert second.list_portfolio_analyses()[0] == analysis
