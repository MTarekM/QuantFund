# Local container deployment

This Compose setup runs one QuantFund API process with a persistent SQLite volume. It binds to localhost only; put a TLS reverse proxy and network access controls in front of it before remote use.

## Start

1. Copy `.env.example` to `.env`.
2. Set a long random `QUANTFUND_API_KEY` in `.env` or the host environment (Compose requires it).
3. Set `QUANTFUND_CODE_VERSION` to `git rev-parse HEAD` for exact code-version recording; if omitted, the deployment records `unknown`.
4. Optionally configure `QUANTFUND_LLM_API_KEY` and `QUANTFUND_LLM_MODEL` in `.env`. Without both, the LLM runtime remains in deterministic fallback mode.
5. Build and start:
```bash
docker compose up --build -d
```

Open `http://127.0.0.1:8000`. The dashboard prompts for the API key and exchanges it for an eight-hour HTTP-only session. API clients may instead send `X-API-Key`.

## Operations

- Liveness: `GET /health` (public, no sensitive configuration).
- Readiness: `GET /ready` checks that all SQLite research stores are queryable; Compose uses this for container health.
- API docs: `http://127.0.0.1:8000/docs`.
- Persistent SQLite data: named volume `quantfund-data`, mounted at `/data`.
- Logs: `docker compose logs -f quantfund`.
- Stop: `docker compose down`. The named volume is retained; do not use `-v` unless you intend to delete stored research data.

## SQLite backup

Create an online, transactionally consistent SQLite snapshot from inside the container:

```bash
docker compose exec quantfund python -m quantfund.backup --destination /data/backups/quantfund-$(date +%F-%H%M%S).db
```

The utility uses SQLite's backup API, runs `PRAGMA integrity_check`, and prints the backup size and SHA-256 checksum. Copy verified backups off the host and test restoration regularly. Stop the service before replacing the active database during a restore.

## Deployment limits

This is a single-process starter deployment, not a production hedge-fund stack. SQLite concurrency, backups, restore drills, monitoring, TLS, rate limiting, full IAM, provider licensing, exchange calendars and trusted market-data ingestion remain unresolved. Paper-order submission stays disabled until trusted market-data provenance is implemented. There is no live broker integration.
