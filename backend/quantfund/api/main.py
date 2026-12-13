import hashlib
import hmac
import secrets
import time
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..agents import AgentRegistry
from ..models import AgentTask, Market, PaperOrder, ResearchProposal, TaskStatus, Timeframe
from ..paper_broker import PaperBroker
from ..risk import RiskManager
from ..workflow import ResearchOrchestrator
from ..config import settings
from ..storage import SQLiteStore
from ..experiment_registry import build_experiment_record
from ..dataset_registry import build_dataset_record
from ..portfolio_risk import analyze_portfolio_risk
from ..market_data import parse_timestamps_utc
from ..strategy_registry import StrategyRegistry
from ..strategy_evaluation import evaluate_registered_strategy, evaluate_with_untouched_holdout
from ..agent_runtime import AgentPanelError, LLMProviderError, build_agent_runtime

app = FastAPI(title="QuantFund", version="0.1.0",
              description="Governed multi-agent quantitative research and paper trading. No live execution.")
registry = AgentRegistry()
store = SQLiteStore(settings.database_url)
orchestrator = ResearchOrchestrator(store=store)
risk_manager = RiskManager()
paper_broker = PaperBroker()
strategy_registry = StrategyRegistry()
agent_runtime = build_agent_runtime(registry, settings)
TRUSTED_MARKET_DATA_PROVIDER_CONFIGURED = False




def _dataset_summary(dataset: dict) -> dict:
    return {key: value for key, value in dataset.items() if key != "bars"}


SESSION_COOKIE = "quantfund_session"
SESSION_TTL_SECONDS = 8 * 60 * 60


def _session_signature(timestamp: int) -> str:
    secret = (settings.api_key or "").encode("utf-8")
    message = f"quantfund-session:{timestamp}".encode("utf-8")
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def _request_is_authenticated(request: Request) -> bool:
    secret = settings.api_key
    if not secret:
        return True
    header_key = request.headers.get("X-API-Key", "")
    if header_key and len(header_key) <= 512 and secrets.compare_digest(header_key, secret):
        return True
    token = request.cookies.get(SESSION_COOKIE, "")
    if len(token) > 256:
        return False
    try:
        raw_timestamp, signature = token.split(".", 1)
        timestamp = int(raw_timestamp)
    except (ValueError, TypeError):
        return False
    now = int(time.time())
    if timestamp > now + 60 or now - timestamp > SESSION_TTL_SECONDS:
        return False
    return secrets.compare_digest(signature, _session_signature(timestamp))


@app.middleware("http")
async def api_auth_middleware(request: Request, call_next):
    if (
        settings.api_key
        and request.url.path.startswith("/api/")
        and request.url.path not in {"/api/auth/status", "/api/auth/login"}
        and not _request_is_authenticated(request)
    ):
        return JSONResponse(status_code=401, content={"detail": "Authentication required"})
    return await call_next(request)


app.mount("/static", StaticFiles(directory="web"), name="static")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse("web/index.html")


@app.get("/ready")
def readiness():
    """Readiness probe verifies that all persistent research stores are queryable."""
    try:
        store.health_check()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Persistence subsystem is unavailable") from exc
    return {"status": "ready", "persistence": "sqlite", "live_execution": False}


@app.get("/api/auth/status")
def auth_status(request: Request):
    required = bool(settings.api_key)
    return {
        "auth_required": required,
        "authenticated": _request_is_authenticated(request),
        "session_ttl_seconds": SESSION_TTL_SECONDS if required else None,
    }


@app.post("/api/auth/login")
def auth_login(payload: dict, request: Request, response: Response):
    secret = settings.api_key
    if not secret:
        return {"auth_required": False, "authenticated": True}
    supplied = payload.get("api_key")
    if not isinstance(supplied, str) or len(supplied) > 512 or not secrets.compare_digest(supplied, secret):
        raise HTTPException(status_code=401, detail="Invalid API key")
    timestamp = int(time.time())
    token = f"{timestamp}.{_session_signature(timestamp)}"
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=(request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower() == "https"),
        samesite="lax",
        path="/",
    )
    return {"auth_required": True, "authenticated": True, "expires_in_seconds": SESSION_TTL_SECONDS}


@app.post("/api/auth/logout")
def auth_logout(response: Response):
    response.delete_cookie(key=SESSION_COOKIE, path="/")
    return {"authenticated": False}


@app.get("/health")
def health():
    return {"status": "ok", "mode": "paper_only", "live_execution": False}


@app.get("/api/agents")
def agents():
    return registry.list()


@app.get("/api/ai/status")
def ai_status():
    provider = agent_runtime.provider
    return {
        "configured": agent_runtime.configured,
        "provider": provider.provider_name if provider else None,
        "model": provider.model_name if provider else None,
        "mode": "llm" if provider else "deterministic_fallback",
        "execution_authority": "none",
    }


@app.post("/api/agents/{agent_id}/analyze")
def analyze_with_specialist(agent_id: str, payload: dict):
    """Run a specialist through the optional LLM runtime; persist its audit record."""
    context = payload.get("context", {})
    try:
        result = agent_runtime.run(agent_id, context)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {agent_id}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMProviderError as exc:
        failed = {
            "id": str(uuid4()),
            "agent_id": agent_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed",
            "analysis_mode": "llm",
            "error": str(exc),
            "execution_authority": "none",
        }
        store.save_agent_run(failed)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    run_record = {
        "id": str(uuid4()),
        "agent_id": agent_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "analysis_mode": result["analysis_mode"],
        "request_sha256": result.get("request_sha256") or result.get("runtime", {}).get("request_sha256"),
        "response_sha256": result.get("response_sha256") or result.get("runtime", {}).get("response_sha256"),
        "result": result,
        "execution_authority": "none",
    }
    store.save_agent_run(run_record)
    result["run_id"] = run_record["id"]
    result["created_at"] = run_record["created_at"]
    return result


@app.get("/api/agent-runs")
def list_agent_runs(limit: int = 100):
    try:
        return store.list_agent_runs(limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/agent-runs/{run_id}")
def get_agent_run(run_id: str):
    run = store.get_agent_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Agent run not found")
    return run


@app.post("/api/agent-panels")
def run_agent_panel(payload: dict):
    """Run sequential specialist critique; CRO must review and CIO synthesizes last."""
    question = payload.get("question")
    context = payload.get("context", {})
    participants = payload.get("participants")
    panel_id = str(uuid4())
    try:
        panel = agent_runtime.run_panel(
            question, context, participants=participants, panel_id=panel_id
        )
    except AgentPanelError as exc:
        records = []
        for item in exc.partial_results:
            result = item["result"]
            runtime = result.get("runtime", {})
            records.append({
                "id": str(uuid4()),
                "agent_id": item["agent_id"],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "status": "completed",
                "analysis_mode": result["analysis_mode"],
                "request_sha256": result.get("request_sha256") or runtime.get("request_sha256"),
                "response_sha256": result.get("response_sha256") or runtime.get("response_sha256"),
                "panel_id": exc.panel_id,
                "result": result,
                "execution_authority": "none",
            })
        records.append({
            "id": str(uuid4()),
            "agent_id": exc.failed_agent_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed",
            "analysis_mode": "llm",
            "panel_id": exc.panel_id,
            "error": str(exc),
            "execution_authority": "none",
        })
        store.save_agent_runs(records)
        raise HTTPException(
            status_code=503,
            detail={
                "message": str(exc),
                "panel_id": exc.panel_id,
                "completed_reviews": len(exc.partial_results),
                "failed_agent_id": exc.failed_agent_id,
            },
        ) from exc
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=f"Unknown panel participant: {exc.args[0]}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    records = []
    for item in panel["reviews"]:
        result = item["result"]
        runtime = result.get("runtime", {})
        records.append({
            "id": str(uuid4()),
            "agent_id": item["agent_id"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "completed",
            "analysis_mode": result["analysis_mode"],
            "request_sha256": result.get("request_sha256") or runtime.get("request_sha256"),
            "response_sha256": result.get("response_sha256") or runtime.get("response_sha256"),
            "panel_id": panel_id,
            "result": result,
            "execution_authority": "none",
        })
    store.save_agent_runs(records)
    panel["audit_run_ids"] = [record["id"] for record in records]
    return panel


@app.get("/api/agent-panels/{panel_id}")
def get_agent_panel(panel_id: str):
    try:
        runs = store.list_agent_runs_by_panel(panel_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not runs:
        raise HTTPException(status_code=404, detail="Agent panel not found")
    return {"panel_id": panel_id, "run_count": len(runs), "runs": runs}


@app.get("/api/tasks")
def tasks():
    return store.list_tasks()


@app.post("/api/tasks", response_model=AgentTask)
def create_task(task: AgentTask):
    try:
        return orchestrator.create_task(task)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown agent: {exc.args[0]}") from exc


@app.post("/api/tasks/{task_id}/run", response_model=AgentTask)
def run_task(task_id: str):
    if task_id not in orchestrator.tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    try:
        return orchestrator.run_task(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/tasks/{task_id}/review")
def review_task(task_id: str, decision: str):
    if task_id not in orchestrator.tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    if decision not in {"approve", "reject"}:
        raise HTTPException(status_code=400, detail="Decision must be approve or reject")
    task = orchestrator.tasks[task_id]
    if task.status != TaskStatus.REVIEW:
        raise HTTPException(status_code=409, detail="Task is not awaiting review")
    task.status = TaskStatus.APPROVED if decision == "approve" else TaskStatus.REJECTED
    task.audit.append({"event": f"human_{decision}"})
    store.save_task(task)
    return task


@app.post("/api/risk/review")
def review_risk(proposal: ResearchProposal, equity: float = 100_000, gross_exposure: float = 0):
    decision = risk_manager.review(proposal, equity, gross_exposure)
    reasons = list(decision.reasons)
    if not TRUSTED_MARKET_DATA_PROVIDER_CONFIGURED:
        reasons.append("No trusted market-data provider is configured; provenance cannot be verified.")
    return {"approved": decision.approved and TRUSTED_MARKET_DATA_PROVIDER_CONFIGURED,
            "reasons": reasons,
            "max_notional": round(decision.max_notional, 2), "paper_only": True}


@app.post("/api/paper/orders", response_model=PaperOrder)
def create_paper_order(proposal: ResearchProposal, equity: float = 100_000,
                       gross_exposure: float = 0):
    if not TRUSTED_MARKET_DATA_PROVIDER_CONFIGURED:
        raise HTTPException(status_code=503,
                            detail="Paper order submission is disabled until a trusted market-data provider is configured.")
    decision = risk_manager.review(proposal, equity, gross_exposure)
    if not decision.approved:
        raise HTTPException(status_code=422, detail={"risk_rejected": decision.reasons})
    quantity = decision.max_notional / proposal.entry
    try:
        order = paper_broker.submit(proposal, quantity)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    store.save_order(order)
    return order


@app.get("/api/paper/orders")
def list_paper_orders():
    return store.list_orders()


@app.post("/api/research/swing")
def research_swing(frames: dict[str, list[dict]]):
    """Evaluate a transparent 15m/4h/1d research hypothesis; never submits orders."""
    import pandas as pd
    from ..strategies import analyze_swing_setup

    prepared = {}
    try:
        for timeframe, rows in frames.items():
            if timeframe not in {"15m", "4h", "1d"}:
                raise ValueError(f"Unsupported timeframe: {timeframe}")
            if not rows:
                raise ValueError(f"No bars supplied for {timeframe}")
            frame = pd.DataFrame(rows)
            if "timestamp" not in frame:
                raise ValueError(f"{timeframe} bars require timestamp fields")
            frame.index = parse_timestamps_utc(frame.pop("timestamp"))
            prepared[timeframe] = frame
        return analyze_swing_setup(prepared)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/datasets")
def create_dataset(payload: dict):
    """Validate and persist caller-supplied OHLCV bars with explicitly unverified provenance."""
    import pandas as pd
    from ..market_data import SuppliedBarsAdapter, assess_market_data

    try:
        market = Market(payload.get("market"))
        timeframe = Timeframe(payload.get("timeframe"))
        symbol = str(payload.get("symbol", "")).strip()
        rows = payload.get("bars")
        if not symbol:
            raise ValueError("symbol is required")
        if not isinstance(rows, list) or not rows:
            raise ValueError("bars must be a non-empty list")
        if len(rows) > 100_000:
            raise ValueError("A maximum of 100000 bars is accepted per dataset")
        frame, manifest = SuppliedBarsAdapter().load(
            rows, market, symbol, timeframe,
            source_timezone_name=str(payload.get("source_timezone_name", "explicit_offsets")),
        )
        quality = assess_market_data(frame, manifest)
        if quality["structure_status"] != "valid":
            raise ValueError({"data_issues": quality["issues"]})
        dataset = build_dataset_record(frame, manifest)
        dataset["quality_assessment"] = quality
        return _dataset_summary(store.save_dataset(dataset))
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/datasets/csv")
async def create_dataset_from_csv(
    request: Request,
    market: str,
    symbol: str,
    timeframe: str,
    timezone_name: str | None = None,
):
    """Import a CSV export; naive timestamps require an explicit IANA timezone."""
    import io
    import pandas as pd
    from ..market_data import SuppliedBarsAdapter, assess_market_data

    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=422, detail="CSV body is empty")
    if len(raw) > 25_000_000:
        raise HTTPException(status_code=413, detail="CSV upload exceeds 25 MB")
    try:
        csv_frame = pd.read_csv(io.BytesIO(raw))
        columns = {str(column).strip().lower(): column for column in csv_frame.columns}
        aliases = {
            "timestamp": ("timestamp", "datetime", "date", "time"),
            "Open": ("open",),
            "High": ("high",),
            "Low": ("low",),
            "Close": ("close",),
            "Volume": ("volume",),
        }
        selected = {}
        for target, names in aliases.items():
            match = next((columns[name] for name in names if name in columns), None)
            if match is None:
                raise ValueError(f"CSV is missing required column: {target}")
            selected[target] = match
        if len(csv_frame) > 100_000:
            raise ValueError("A maximum of 100000 bars is accepted per dataset")
        parsed = [pd.Timestamp(value) for value in csv_frame[selected["timestamp"]]]
        naive = [stamp.tzinfo is None for stamp in parsed]
        if any(naive) and not all(naive):
            raise ValueError("CSV cannot mix timezone-aware and naive timestamps")
        if all(naive):
            if not timezone_name:
                raise ValueError("CSV timestamps are naive; provide timezone_name such as Africa/Cairo or America/New_York")
            index = pd.DatetimeIndex(parsed).tz_localize(
                timezone_name, ambiguous="raise", nonexistent="raise"
            ).tz_convert("UTC")
        else:
            index = pd.DatetimeIndex([stamp.tz_convert("UTC") for stamp in parsed])
        frame = pd.DataFrame({
            column: pd.to_numeric(csv_frame[source], errors="raise").to_numpy()
            for column, source in selected.items() if column != "timestamp"
        }, index=index)
        frame.index.name = "timestamp"
        rows = frame.reset_index().to_dict("records")
        parsed_market = Market(market)
        parsed_timeframe = Timeframe(timeframe)
        loaded, manifest = SuppliedBarsAdapter().load(
            rows, parsed_market, symbol, parsed_timeframe,
            source_timezone_name=timezone_name or "explicit_offsets",
        )
        quality = assess_market_data(loaded, manifest)
        if quality["structure_status"] != "valid":
            raise ValueError({"data_issues": quality["issues"]})
        dataset = build_dataset_record(loaded, manifest)
        dataset["quality_assessment"] = quality
        return _dataset_summary(store.save_dataset(dataset))
    except (ValueError, TypeError, KeyError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/datasets")
def list_datasets(limit: int = 100):
    try:
        return [_dataset_summary(item) for item in store.list_datasets(limit=limit)]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return _dataset_summary(dataset)


@app.get("/api/datasets/{dataset_id}/bars")
def get_dataset_bars(dataset_id: str):
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"dataset_id": dataset_id, "bars": dataset["bars"]}


@app.post("/api/data/validate")
def validate_market_data(payload: dict):
    """Assess caller-supplied bars; structural validity never asserts provider provenance."""
    import pandas as pd
    from ..market_data import SuppliedBarsAdapter, assess_market_data
    from ..models import Market, Timeframe

    try:
        market = Market(payload.get("market"))
        timeframe = Timeframe(payload.get("timeframe"))
        symbol = str(payload.get("symbol", "")).strip()
        if not symbol:
            raise ValueError("symbol is required")
        rows = payload.get("bars")
        if not isinstance(rows, list) or not rows:
            raise ValueError("bars must be a non-empty list")
        frame, manifest = SuppliedBarsAdapter().load(
            rows, market, symbol, timeframe,
            source_timezone_name=str(payload.get("source_timezone_name", "explicit_offsets")),
        )
        return assess_market_data(frame, manifest)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc



@app.post("/api/backtest")
def backtest(payload: dict):
    """Run a historical simulation on caller-supplied OHLCV bars; never places orders."""
    import pandas as pd
    from ..backtesting import run_backtest

    rows = payload.get("bars")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=422, detail="bars must be a non-empty list")
    try:
        frame = pd.DataFrame(rows)
        if "timestamp" not in frame:
            raise ValueError("Each bar requires a timestamp")
        frame.index = parse_timestamps_utc(frame.pop("timestamp"))
        parameters = payload.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        allowed = {"signal_column", "initial_equity", "risk_fraction",
                   "max_notional_fraction", "stop_pct", "target_pct",
                   "fee_bps", "slippage_bps"}
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError(f"Unknown backtest parameters: {sorted(unknown)}")
        return run_backtest(frame, **parameters)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/strategies")
def list_strategies():
    """List reviewed, versioned strategies; no client-supplied code is accepted."""
    return strategy_registry.list()


@app.post("/api/strategy-evaluations")
def create_strategy_evaluation(payload: dict):
    """Run and persist a causal walk-forward evaluation of a registered strategy."""
    import pandas as pd

    dataset_id = payload.get("dataset_id")
    dataset = None
    if dataset_id is not None:
        if "bars" in payload:
            raise HTTPException(status_code=422, detail="Provide dataset_id or bars, not both")
        dataset = store.get_dataset(str(dataset_id))
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        rows = dataset["bars"]
    else:
        rows = payload.get("bars")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=422, detail="bars must be a non-empty list")
    if len(rows) > 100_000:
        raise HTTPException(status_code=413, detail="A maximum of 100000 bars is accepted per evaluation")
    try:
        market = str(payload.get("market", dataset["market"] if dataset else "")).upper()
        timeframe = str(payload.get("timeframe", dataset["timeframe"] if dataset else ""))
        symbol = str(payload.get("symbol", dataset["symbol"] if dataset else "")).strip()
        if dataset and (
            market != dataset["market"] or timeframe != dataset["timeframe"]
            or symbol.upper() != dataset["symbol"]
        ):
            raise ValueError("Market, symbol and timeframe must match the selected dataset")
        strategy_id = str(payload.get("strategy_id", "")).strip()
        if market not in {"EGX", "US"}:
            raise ValueError("market must be EGX or US")
        if timeframe not in {"15m", "4h", "1d"}:
            raise ValueError("timeframe must be 15m, 4h or 1d")
        if not symbol or not strategy_id:
            raise ValueError("symbol and strategy_id are required")
        frame = pd.DataFrame(rows)
        if "timestamp" not in frame:
            raise ValueError("Each bar requires a timestamp")
        frame.index = parse_timestamps_utc(frame.pop("timestamp"))
        train_size = payload.get("train_size")
        test_size = payload.get("test_size")
        step_size = payload.get("step_size")
        for name, value in (("train_size", train_size), ("test_size", test_size)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if step_size is not None and (isinstance(step_size, bool) or not isinstance(step_size, int)):
            raise ValueError("step_size must be an integer")
        strategy_parameters = payload.get("strategy_parameters", {})
        backtest_parameters = payload.get("backtest_parameters", {})
        if not isinstance(strategy_parameters, dict) or not isinstance(backtest_parameters, dict):
            raise ValueError("strategy_parameters and backtest_parameters must be objects")
        holdout_size = payload.get("holdout_size")
        if holdout_size is not None:
            if isinstance(holdout_size, bool) or not isinstance(holdout_size, int):
                raise ValueError("holdout_size must be a positive integer")
            result = evaluate_with_untouched_holdout(
                frame,
                registry=strategy_registry,
                strategy_id=strategy_id,
                strategy_parameters=strategy_parameters,
                development_train_size=train_size,
                development_test_size=test_size,
                development_step_size=step_size,
                holdout_size=holdout_size,
                backtest_parameters=backtest_parameters,
            )
        else:
            result = evaluate_registered_strategy(
                frame,
                registry=strategy_registry,
                strategy_id=strategy_id,
                strategy_parameters=strategy_parameters,
                train_size=train_size,
                test_size=test_size,
                step_size=step_size,
                backtest_parameters=backtest_parameters,
            )
        definition = strategy_registry.get(strategy_id)
        experiment = build_experiment_record(
            frame=frame,
            result=result,
            market=market,
            symbol=symbol,
            timeframe=timeframe,
            strategy=strategy_id,
            strategy_version=definition.version,
            parameters={
                "strategy_parameters": result["strategy"]["resolved_parameters"],
                "train_size": train_size,
                "test_size": test_size,
                "step_size": step_size if step_size is not None else test_size,
                "holdout_size": holdout_size,
                "backtest_parameters": backtest_parameters,
            },
            dataset_id=dataset_id or payload.get("dataset_id"),
            provider=payload.get("provider"),
        )
        experiment["evaluation_mode"] = (
            "walk_forward_plus_untouched_holdout" if holdout_size is not None else "walk_forward"
        )
        experiment["provenance_status"] = "unverified_user_supplied"
        return store.save_experiment(experiment)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc




@app.post("/api/portfolio/risk")
def create_portfolio_risk_analysis(payload: dict):
    """Analyze synchronized daily risk across persisted long-only symbol datasets."""
    import pandas as pd

    dataset_ids = payload.get("dataset_ids")
    if not isinstance(dataset_ids, list) or not 1 <= len(dataset_ids) <= 25:
        raise HTTPException(status_code=422, detail="dataset_ids must contain between 1 and 25 IDs")
    if any(not isinstance(dataset_id, str) or not dataset_id.strip() for dataset_id in dataset_ids):
        raise HTTPException(status_code=422, detail="Every dataset ID must be a non-empty string")
    if len(set(dataset_ids)) != len(dataset_ids):
        raise HTTPException(status_code=422, detail="dataset_ids must be unique")

    frames = {}
    datasets = {}
    try:
        for dataset_id in dataset_ids:
            dataset = store.get_dataset(str(dataset_id))
            if dataset is None:
                raise HTTPException(status_code=404, detail=f"Dataset not found: {dataset_id}")
            if dataset["timeframe"] != "1d":
                raise ValueError("Portfolio risk currently requires daily (1d) datasets")
            symbol = dataset["symbol"]
            if symbol in frames:
                raise ValueError(f"Only one dataset per symbol is allowed: {symbol}")
            frame = pd.DataFrame(dataset["bars"])
            frame.index = parse_timestamps_utc(frame.pop("timestamp"))
            frames[symbol] = frame
            datasets[symbol] = dataset

        markets = {dataset["market"] for dataset in datasets.values()}
        if len(markets) != 1:
            raise ValueError("Cross-market portfolios require explicit FX conversion; analyze one market at a time")
        weights = payload.get("weights")
        initial_equity = payload.get("initial_equity", 100_000.0)
        result = analyze_portfolio_risk(
            frames, weights=weights, initial_equity=initial_equity
        )
        record = {
            "id": str(uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_ids": list(dataset_ids),
            "dataset_sha256": {
                symbol: dataset["dataset_sha256"] for symbol, dataset in datasets.items()
            },
            "market": sorted({dataset["market"] for dataset in datasets.values()}),
            "symbols": list(frames),
            "weights": result["weights"],
            "provenance_status": "unverified_user_supplied",
            "result": result,
            "execution_authority": "none",
        }
        return store.save_portfolio_analysis(record)
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/portfolio/analyses")
def list_portfolio_risk_analyses(limit: int = 100):
    try:
        return store.list_portfolio_analyses(limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/portfolio/analyses/{analysis_id}")
def get_portfolio_risk_analysis(analysis_id: str):
    analysis = store.get_portfolio_analysis(analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Portfolio analysis not found")
    return analysis


@app.post("/api/strategy-sweep")
def run_strategy_sweep(payload: dict):
    """Evaluate every registered strategy on identical chronological splits."""
    import pandas as pd

    dataset_id = payload.get("dataset_id")
    dataset = None
    if dataset_id is not None:
        if "bars" in payload:
            raise HTTPException(status_code=422, detail="Provide dataset_id or bars, not both")
        dataset = store.get_dataset(str(dataset_id))
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        rows = dataset["bars"]
    else:
        rows = payload.get("bars")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=422, detail="bars must be a non-empty list")
    if len(rows) > 100_000:
        raise HTTPException(status_code=413, detail="A maximum of 100000 bars is accepted per evaluation")
    try:
        market = str(payload.get("market", dataset["market"] if dataset else "")).upper()
        timeframe = str(payload.get("timeframe", dataset["timeframe"] if dataset else ""))
        symbol = str(payload.get("symbol", dataset["symbol"] if dataset else "")).strip()
        if dataset and (
            market != dataset["market"] or timeframe != dataset["timeframe"]
            or symbol.upper() != dataset["symbol"]
        ):
            raise ValueError("Market, symbol and timeframe must match the selected dataset")
        if market not in {"EGX", "US"}:
            raise ValueError("market must be EGX or US")
        if timeframe not in {"15m", "4h", "1d"}:
            raise ValueError("timeframe must be 15m, 4h or 1d")
        if not symbol:
            raise ValueError("symbol is required")
        frame = pd.DataFrame(rows)
        if "timestamp" not in frame:
            raise ValueError("Each bar requires a timestamp")
        frame.index = parse_timestamps_utc(frame.pop("timestamp"))
        train_size = payload.get("train_size")
        test_size = payload.get("test_size")
        step_size = payload.get("step_size")
        for name, value in (("train_size", train_size), ("test_size", test_size)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if step_size is not None and (isinstance(step_size, bool) or not isinstance(step_size, int)):
            raise ValueError("step_size must be an integer")
        holdout_size = payload.get("holdout_size")
        if holdout_size is not None and (
            isinstance(holdout_size, bool) or not isinstance(holdout_size, int)
        ):
            raise ValueError("holdout_size must be a positive integer")
        parameters_by_strategy = payload.get("strategy_parameters", {})
        backtest_parameters = payload.get("backtest_parameters", {})
        if not isinstance(parameters_by_strategy, dict) or not isinstance(backtest_parameters, dict):
            raise ValueError("strategy_parameters and backtest_parameters must be objects")

        definitions = strategy_registry.list()
        registered_ids = {definition["strategy_id"] for definition in definitions}
        unknown_ids = set(parameters_by_strategy) - registered_ids
        if unknown_ids:
            raise ValueError(f"Unknown strategy parameter groups: {sorted(unknown_ids)}")
        resolved_by_strategy = {}
        for definition in definitions:
            strategy_id = definition["strategy_id"]
            supplied = parameters_by_strategy.get(strategy_id, {})
            resolved_by_strategy[strategy_id] = strategy_registry.resolve_parameters(
                strategy_id, supplied
            )

        batch_id = str(uuid4())
        prepared = []
        for definition in definitions:
            strategy_id = definition["strategy_id"]
            resolved = resolved_by_strategy[strategy_id]
            if holdout_size is not None:
                result = evaluate_with_untouched_holdout(
                    frame,
                    registry=strategy_registry,
                    strategy_id=strategy_id,
                    strategy_parameters=resolved,
                    development_train_size=train_size,
                    development_test_size=test_size,
                    development_step_size=step_size,
                    holdout_size=holdout_size,
                    backtest_parameters=backtest_parameters,
                )
                evaluation_mode = "walk_forward_plus_untouched_holdout"
                strategy_result = result["holdout"]
            else:
                result = evaluate_registered_strategy(
                    frame,
                    registry=strategy_registry,
                    strategy_id=strategy_id,
                    strategy_parameters=resolved,
                    train_size=train_size,
                    test_size=test_size,
                    step_size=step_size,
                    backtest_parameters=backtest_parameters,
                )
                evaluation_mode = "walk_forward"
                strategy_result = result

            experiment = build_experiment_record(
                frame=frame,
                result=result,
                market=market,
                symbol=symbol,
                timeframe=timeframe,
                strategy=strategy_id,
                strategy_version=definition["version"],
                parameters={
                    "strategy_parameters": resolved,
                    "train_size": train_size,
                    "test_size": test_size,
                    "step_size": step_size if step_size is not None else test_size,
                    "holdout_size": holdout_size,
                    "backtest_parameters": backtest_parameters,
                },
                dataset_id=dataset_id or payload.get("dataset_id"),
                provider=payload.get("provider"),
            )
            experiment["evaluation_mode"] = evaluation_mode
            experiment["research_batch_id"] = batch_id
            experiment["provenance_status"] = "unverified_user_supplied"
            prepared.append({
                "definition": definition,
                "experiment": experiment,
                "strategy_result": strategy_result,
            })

        # Persist the entire sweep in one SQLite transaction; never leave a partial batch.
        saved_records = store.save_experiments([item["experiment"] for item in prepared])
        evaluations = []
        for item, saved in zip(prepared, saved_records):
            strategy_result = item["strategy_result"]
            evaluations.append({
                "strategy_id": item["definition"]["strategy_id"],
                "version": item["definition"]["version"],
                "experiment_id": saved["id"],
                "trade_count": strategy_result["trade_count"],
                "mean_fold_return_pct": strategy_result.get("mean_fold_return_pct"),
                "median_fold_return_pct": strategy_result.get("median_fold_return_pct"),
                "benchmark_mean_fold_return_pct": strategy_result["comparison"]["benchmark_mean_fold_return_pct"],
                "strategy_minus_benchmark_pct_points": strategy_result["comparison"]["strategy_minus_benchmark_pct_points"],
                "holdout_size": holdout_size,
            })
        return {
            "research_batch_id": batch_id,
            "market": market,
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "evaluation_mode": "walk_forward_plus_untouched_holdout" if holdout_size is not None else "walk_forward",
            "evaluations": evaluations,
            "selection_policy": (
                "No automatic winner is selected. Comparing multiple strategies creates "
                "selection and multiple-testing risk; use development results for research "
                "and preserve the final holdout for one pre-registered confirmation."
            ),
            "provenance_status": "unverified_user_supplied",
            "execution_authority": "none",
        }
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/status")
def status():
    return {
        "product": "QuantFund",
        "code_version": settings.code_version or "unknown",
        "markets": ["EGX", "US"],
        "timeframes": ["15m", "4h", "1d"],
        "mode": "paper_only",
        "live_execution": False,
        "agent_count": len(registry.list()),
        "strategy_count": len(strategy_registry.list()),
        "llm_configured": agent_runtime.configured,
        "task_count": len(store.list_tasks()),
        "paper_order_count": len(store.list_orders()),
        "persistence": "sqlite",
        "trusted_market_data_provider_configured": TRUSTED_MARKET_DATA_PROVIDER_CONFIGURED,
    }



@app.post("/api/experiments")
def create_experiment(payload: dict):
    """Run and persist a reproducible backtest; caller-supplied data stays unverified."""
    import pandas as pd
    from ..backtesting import run_backtest

    rows = payload.get("bars")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(status_code=422, detail="bars must be a non-empty list")
    try:
        market = str(payload.get("market", "")).upper()
        timeframe = str(payload.get("timeframe", ""))
        symbol = str(payload.get("symbol", "")).strip()
        strategy = str(payload.get("strategy", "")).strip()
        strategy_version = str(payload.get("strategy_version", "")).strip()
        if market not in {"EGX", "US"}:
            raise ValueError("market must be EGX or US")
        if timeframe not in {"15m", "4h", "1d"}:
            raise ValueError("timeframe must be 15m, 4h or 1d")
        if not symbol or not strategy or not strategy_version:
            raise ValueError("symbol, strategy and strategy_version are required")
        frame = pd.DataFrame(rows)
        if "timestamp" not in frame:
            raise ValueError("Each bar requires a timestamp")
        frame.index = parse_timestamps_utc(frame.pop("timestamp"))
        parameters = payload.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        allowed = {"signal_column", "initial_equity", "risk_fraction",
                   "max_notional_fraction", "stop_pct", "target_pct",
                   "fee_bps", "slippage_bps"}
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError(f"Unknown backtest parameters: {sorted(unknown)}")
        result = run_backtest(frame, **parameters)
        experiment = build_experiment_record(
            frame=frame,
            result=result,
            market=market,
            symbol=symbol,
            timeframe=timeframe,
            strategy=strategy,
            strategy_version=strategy_version,
            parameters=parameters,
            dataset_id=payload.get("dataset_id"),
            provider=payload.get("provider"),
        )
        return store.save_experiment(experiment)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/experiments")
def list_experiments(limit: int = 100):
    try:
        return store.list_experiments(limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/strategy-sweeps/{research_batch_id}")
def get_strategy_sweep(research_batch_id: str):
    """Retrieve all experiment records from one completed strategy sweep."""
    try:
        experiments = store.list_experiments_by_batch(research_batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not experiments:
        raise HTTPException(status_code=404, detail="Strategy sweep not found")
    return {
        "research_batch_id": research_batch_id,
        "experiment_count": len(experiments),
        "experiments": experiments,
    }


@app.post("/api/experiments/{experiment_id}/replay")
def replay_experiment(experiment_id: str):
    """Re-run a registered-strategy experiment against its exact persisted dataset."""
    import pandas as pd

    original = store.get_experiment(experiment_id)
    if original is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    dataset_id = original.get("dataset_id")
    if not dataset_id:
        raise HTTPException(status_code=409, detail="Experiment has no persisted dataset reference")
    dataset = store.get_dataset(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=409, detail="Referenced dataset is unavailable")
    try:
        frame = pd.DataFrame(dataset["bars"])
        frame.index = parse_timestamps_utc(frame.pop("timestamp"))
        if dataset.get("dataset_sha256") != original.get("dataset_sha256"):
            raise HTTPException(status_code=409, detail="Dataset fingerprint no longer matches the original experiment")
        if any(dataset.get(key) != original.get(key) for key in ("market", "symbol", "timeframe")):
            raise HTTPException(status_code=409, detail="Dataset market metadata differs from the original experiment")
        strategy_id = original["strategy"]
        definition = strategy_registry.get(strategy_id)
        if definition.version != original.get("strategy_version"):
            raise HTTPException(status_code=409, detail="Registered strategy version differs from the original experiment")
        current_code_version = settings.code_version or "unknown"
        original_code_version = original.get("code_version", "unknown")
        if original_code_version not in {"unknown", current_code_version}:
            raise HTTPException(status_code=409, detail="Code version differs from the original experiment")
        parameters = original.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("Original experiment parameters are invalid")
        strategy_parameters = parameters.get("strategy_parameters", {})
        backtest_parameters = parameters.get("backtest_parameters", {})
        train_size = parameters["train_size"]
        test_size = parameters["test_size"]
        step_size = parameters.get("step_size")
        holdout_size = parameters.get("holdout_size")
        if holdout_size is not None:
            result = evaluate_with_untouched_holdout(
                frame,
                registry=strategy_registry,
                strategy_id=strategy_id,
                strategy_parameters=strategy_parameters,
                development_train_size=train_size,
                development_test_size=test_size,
                development_step_size=step_size,
                holdout_size=holdout_size,
                backtest_parameters=backtest_parameters,
            )
            evaluation_mode = "walk_forward_plus_untouched_holdout"
        else:
            result = evaluate_registered_strategy(
                frame,
                registry=strategy_registry,
                strategy_id=strategy_id,
                strategy_parameters=strategy_parameters,
                train_size=train_size,
                test_size=test_size,
                step_size=step_size,
                backtest_parameters=backtest_parameters,
            )
            evaluation_mode = "walk_forward"
        replay = build_experiment_record(
            frame=frame,
            result=result,
            market=original["market"],
            symbol=original["symbol"],
            timeframe=original["timeframe"],
            strategy=strategy_id,
            strategy_version=definition.version,
            parameters=parameters,
            dataset_id=dataset_id,
            provider=original.get("provider_label"),
        )
        replay["evaluation_mode"] = evaluation_mode
        replay["parent_experiment_id"] = experiment_id
        replay["code_version_match"] = original_code_version == current_code_version
        replay["code_version_verified"] = current_code_version != "unknown"
        replay["provenance_status"] = original.get("provenance_status", "unverified_user_supplied")
        return store.save_experiment(replay)
    except HTTPException:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=409, detail=f"Experiment replay failed: {exc}") from exc


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    experiment = store.get_experiment(experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return experiment
