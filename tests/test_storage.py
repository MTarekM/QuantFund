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
