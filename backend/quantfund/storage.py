"""SQLite persistence for research tasks and simulated paper orders."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .models import AgentTask, PaperOrder


def sqlite_path(database_url: str) -> str:
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        raise ValueError("This release supports SQLite database URLs only")
    raw = database_url[len(prefix):]
    if raw in {":memory:", "/:memory:"}:
        return ":memory:"
    path = Path(raw)
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


class SQLiteStore:
    """Small synchronous store; safe for the current single-process API deployment."""

    def __init__(self, database_url: str):
        self.path = sqlite_path(database_url)
        self._memory_connection = (
            sqlite3.connect(":memory:", check_same_thread=False)
            if self.path == ":memory:" else None
        )
        if self._memory_connection is not None:
            self._memory_connection.row_factory = sqlite3.Row
        self._initialize()

    def _connect(self):
        if self._memory_connection is not None:
            return self._memory_connection
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self):
        connection = self._connect()
        try:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS research_tasks (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_research_tasks_created
                ON research_tasks(created_at DESC)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS paper_orders (
                    id TEXT PRIMARY KEY,
                    proposal_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_sha256 TEXT,
                    response_sha256 TEXT,
                    panel_id TEXT,
                    payload TEXT NOT NULL
                )
            """)
            agent_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(agent_runs)")
            }
            if "panel_id" not in agent_columns:
                connection.execute("ALTER TABLE agent_runs ADD COLUMN panel_id TEXT")
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_agent_runs_created
                ON agent_runs(created_at DESC)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_agent_runs_panel_created
                ON agent_runs(panel_id, created_at ASC)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_analyses (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_portfolio_analyses_created
                ON portfolio_analyses(created_at DESC)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS market_datasets (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    market TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_market_datasets_created
                ON market_datasets(created_at DESC)
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    market TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    research_batch_id TEXT,
                    payload TEXT NOT NULL
                )
            """)
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(experiment_runs)")
            }
            if "research_batch_id" not in columns:
                connection.execute(
                    "ALTER TABLE experiment_runs ADD COLUMN research_batch_id TEXT"
                )
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_experiment_runs_created
                ON experiment_runs(created_at DESC)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_experiment_runs_batch_created
                ON experiment_runs(research_batch_id, created_at DESC)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_paper_orders_created
                ON paper_orders(created_at DESC)
            """)
            connection.commit()
        finally:
            if self._memory_connection is None:
                connection.close()

    def health_check(self) -> bool:
        """Verify all required persistence tables are queryable without scanning records."""
        tables = (
            "research_tasks", "paper_orders", "agent_runs",
            "experiment_runs", "market_datasets", "portfolio_analyses",
        )
        connection = self._connect()
        try:
            for table in tables:
                connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
            return True
        finally:
            if self._memory_connection is None:
                connection.close()

    def save_task(self, task: AgentTask) -> AgentTask:
        payload = task.model_dump_json()
        connection = self._connect()
        try:
            connection.execute(
                """INSERT INTO research_tasks(id, status, created_at, payload)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                     status=excluded.status, payload=excluded.payload,
                     updated_at=CURRENT_TIMESTAMP""",
                (task.id, task.status.value, task.created_at.isoformat(), payload),
            )
            connection.commit()
        finally:
            if self._memory_connection is None:
                connection.close()
        return task

    def get_task(self, task_id: str) -> AgentTask | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT payload FROM research_tasks WHERE id=?", (task_id,)
            ).fetchone()
            return AgentTask.model_validate_json(row["payload"]) if row else None
        finally:
            if self._memory_connection is None:
                connection.close()

    def list_tasks(self) -> list[AgentTask]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM research_tasks ORDER BY created_at DESC, id"
            ).fetchall()
            return [AgentTask.model_validate_json(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def save_order(self, order: PaperOrder) -> PaperOrder:
        connection = self._connect()
        try:
            connection.execute(
                """INSERT INTO paper_orders(id, proposal_id, created_at, payload)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET payload=excluded.payload""",
                (order.id, order.proposal_id, order.created_at.isoformat(),
                 order.model_dump_json()),
            )
            connection.commit()
        finally:
            if self._memory_connection is None:
                connection.close()
        return order

    def list_orders(self) -> list[PaperOrder]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM paper_orders ORDER BY created_at DESC, id"
            ).fetchall()
            return [PaperOrder.model_validate_json(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def save_portfolio_analysis(self, analysis: dict) -> dict:
        """Persist one multi-asset historical risk analysis."""
        import json

        required = {"id", "created_at", "dataset_ids", "result"}
        if not isinstance(analysis, dict) or not required.issubset(analysis):
            raise ValueError("Portfolio analysis is missing required audit fields")
        payload = json.dumps(analysis, sort_keys=True, separators=(",", ":"), allow_nan=False)
        connection = self._connect()
        try:
            connection.execute(
                "INSERT INTO portfolio_analyses(id, created_at, payload) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO NOTHING",
                (analysis["id"], analysis["created_at"], payload),
            )
            connection.commit()
        finally:
            if self._memory_connection is None:
                connection.close()
        return analysis

    def get_portfolio_analysis(self, analysis_id: str) -> dict | None:
        import json

        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT payload FROM portfolio_analyses WHERE id=?", (analysis_id,)
            ).fetchone()
            return json.loads(row["payload"]) if row else None
        finally:
            if self._memory_connection is None:
                connection.close()

    def list_portfolio_analyses(self, limit: int = 100) -> list[dict]:
        import json

        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM portfolio_analyses ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def save_dataset(self, dataset: dict) -> dict:
        """Persist one immutable OHLCV dataset and its provenance manifest."""
        import json

        required = {"id", "created_at", "market", "symbol", "timeframe", "dataset_sha256", "bars"}
        if not isinstance(dataset, dict) or not required.issubset(dataset):
            raise ValueError("Dataset record is missing required identity or OHLCV fields")
        payload = json.dumps(dataset, sort_keys=True, separators=(",", ":"), allow_nan=False)
        connection = self._connect()
        try:
            connection.execute(
                """INSERT INTO market_datasets(id, created_at, market, symbol,
                   timeframe, dataset_sha256, payload) VALUES (?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO NOTHING""",
                (dataset["id"], dataset["created_at"], dataset["market"], dataset["symbol"],
                 dataset["timeframe"], dataset["dataset_sha256"], payload),
            )
            connection.commit()
        finally:
            if self._memory_connection is None:
                connection.close()
        return dataset

    def get_dataset(self, dataset_id: str) -> dict | None:
        import json

        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT payload FROM market_datasets WHERE id=?", (dataset_id,)
            ).fetchone()
            return json.loads(row["payload"]) if row else None
        finally:
            if self._memory_connection is None:
                connection.close()

    def list_datasets(self, limit: int = 100) -> list[dict]:
        import json

        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM market_datasets ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def save_agent_run(self, run: dict) -> dict:
        """Persist one specialist analysis result or provider failure."""
        return self.save_agent_runs([run])[0]

    def save_agent_runs(self, runs: list[dict]) -> list[dict]:
        """Persist a complete panel audit batch in one transaction."""
        import json

        if not isinstance(runs, list) or not runs:
            raise ValueError("runs must be a non-empty list")
        required = {"id", "agent_id", "created_at", "status", "analysis_mode"}
        rows = []
        for run in runs:
            if not isinstance(run, dict) or not required.issubset(run):
                raise ValueError("Agent run is missing required audit fields")
            payload = json.dumps(run, sort_keys=True, separators=(",", ":"), allow_nan=False)
            rows.append((
                run["id"], run["agent_id"], run["created_at"], run["status"],
                run.get("request_sha256"), run.get("response_sha256"),
                run.get("panel_id"), payload,
            ))
        connection = self._connect()
        try:
            connection.executemany(
                """INSERT INTO agent_runs(id, agent_id, created_at, status,
                   request_sha256, response_sha256, panel_id, payload)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO NOTHING""",
                rows,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            if self._memory_connection is None:
                connection.close()
        return runs

    def list_agent_runs_by_panel(self, panel_id: str) -> list[dict]:
        """Retrieve all specialist records from one agent panel."""
        import json

        if not isinstance(panel_id, str) or not panel_id.strip():
            raise ValueError("panel_id is required")
        connection = self._connect()
        try:
            rows = connection.execute(
                """SELECT payload FROM agent_runs WHERE panel_id=?
                   ORDER BY created_at ASC, id ASC""",
                (panel_id,),
            ).fetchall()
            return [json.loads(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def get_agent_run(self, run_id: str) -> dict | None:
        import json

        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT payload FROM agent_runs WHERE id=?", (run_id,)
            ).fetchone()
            return json.loads(row["payload"]) if row else None
        finally:
            if self._memory_connection is None:
                connection.close()

    def list_agent_runs(self, limit: int = 100) -> list[dict]:
        import json

        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM agent_runs ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def save_experiment(self, experiment: dict) -> dict:
        """Persist one completed research experiment."""
        return self.save_experiments([experiment])[0]

    def save_experiments(self, experiments: list[dict]) -> list[dict]:
        """Persist a batch atomically; reject malformed records before opening a transaction."""
        import json

        if not isinstance(experiments, list) or not experiments:
            raise ValueError("experiments must be a non-empty list")
        rows = []
        required = {"id", "created_at", "market", "symbol", "strategy", "dataset_sha256"}
        for experiment in experiments:
            if not isinstance(experiment, dict) or not required.issubset(experiment):
                raise ValueError("Each experiment must include its complete registry identity")
            payload = json.dumps(
                experiment, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            rows.append((
                experiment["id"], experiment["created_at"], experiment["market"],
                experiment["symbol"], experiment["strategy"],
                experiment["dataset_sha256"], experiment.get("research_batch_id"), payload,
            ))

        connection = self._connect()
        try:
            connection.executemany(
                """INSERT INTO experiment_runs(id, created_at, market, symbol,
                   strategy, dataset_sha256, research_batch_id, payload)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO NOTHING""",
                rows,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            if self._memory_connection is None:
                connection.close()
        return experiments

    def get_experiment(self, experiment_id: str) -> dict | None:
        import json

        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT payload FROM experiment_runs WHERE id=?", (experiment_id,)
            ).fetchone()
            return json.loads(row["payload"]) if row else None
        finally:
            if self._memory_connection is None:
                connection.close()

    def list_experiments_by_batch(self, research_batch_id: str) -> list[dict]:
        """Retrieve every experiment committed under one atomic research batch."""
        import json

        if not isinstance(research_batch_id, str) or not research_batch_id.strip():
            raise ValueError("research_batch_id is required")
        connection = self._connect()
        try:
            rows = connection.execute(
                """SELECT payload FROM experiment_runs
                   WHERE research_batch_id=?
                   ORDER BY created_at ASC, id ASC""",
                (research_batch_id,),
            ).fetchall()
            return [json.loads(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()

    def list_experiments(self, limit: int = 100) -> list[dict]:
        import json

        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT payload FROM experiment_runs ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [json.loads(row["payload"]) for row in rows]
        finally:
            if self._memory_connection is None:
                connection.close()
