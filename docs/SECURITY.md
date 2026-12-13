# QuantFund security baseline

## API authentication

For local development, leaving `QUANTFUND_API_KEY` empty keeps the API accessible on localhost. For any shared or remotely reachable deployment, configure a strong random secret in the server environment:

```env
QUANTFUND_API_KEY=replace-with-a-long-random-secret
```

When configured:
- API requests require `X-API-Key` or a valid browser session.
- The dashboard signs in through `POST /api/auth/login`; the key is exchanged for an HTTP-only, SameSite=Lax cookie signed with HMAC.
- Browser sessions expire after eight hours. `POST /api/auth/logout` clears the cookie.
- The key is not returned by status endpoints and the dashboard does not store it in local storage.
- `GET /api/auth/status` reports whether authentication is required and whether the current request is authenticated.

Use HTTPS in deployment so the browser session cookie is marked Secure. Store both API and LLM keys in deployment secrets, not in Git, browser code, datasets or logs.

## Important limitations

This is a shared API-key gate, not a complete identity and access-management system. It does not provide individual user accounts, granular roles, rate limiting, brute-force protection, CSRF tokens for arbitrary cross-origin deployments, secret rotation workflows or a production security review. Put the service behind a properly configured TLS reverse proxy, restrict network access and add rate limits before exposing it beyond a trusted environment.

The LLM provider key is used only by the server-side runtime. Models receive no tools, shell, broker credentials or order-execution capability. Paper-order submission remains blocked until trusted market-data provenance is implemented. Live trading is absent.
