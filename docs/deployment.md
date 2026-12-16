# Deployment notes

The Flask app is prepared for deployment, but no public instance is currently hosted. A hosted link must be created and tested before adding it to the Kaggle Writeup.

## Docker

Build from the project root:

```bash
docker build -t matchmoment .
```

Run with a persistent data volume and explicit secrets:

```bash
docker run --rm -p 5000:5000 \
  -v matchmoment-data:/data \
  -e MATCHMOMENT_SECRET_KEY='REPLACE_WITH_A_LONG_RANDOM_SECRET' \
  -e MATCHMOMENT_COOKIE_SECURE=1 \
  matchmoment
```

Open `http://localhost:5000`. In production, terminate HTTPS at a trusted proxy and use the platform's persistent disk/volume for `/data`. Keep one Gunicorn worker while SQLite is used. The deployment image uses the bundled `Dockerfile` and `requirements-deploy.txt`.

## Managed platform / Procfile

The `Procfile` runs one Gunicorn worker with four threads. Set these environment variables in the host dashboard:

- `MATCHMOMENT_SECRET_KEY`: stable, high-entropy secret; do not use the example value.
- `MATCHMOMENT_COOKIE_SECURE=1`: enable secure cookies behind HTTPS.
- `MATCHMOMENT_DB`: path on a persistent mounted disk, such as `/data/matchmoment.db`.
- `MATCHMOMENT_NETWORK_DAILY_LIMIT=120`: adjust carefully after observing demo traffic.
- `MATCHMOMENT_TRUST_PROXY=1`: only if the platform has exactly one trusted reverse proxy that overwrites `X-Forwarded-For`.
- `MATCHMOMENT_ADMIN_TOKEN`: optional. Leave unset to keep management changes disabled. If enabled, protect the token and use it only for admin API requests.

If the database path is not persistent, the demo's engagement events and model-scored rows may disappear after a restart. If multiple visitors share a single proxy IP and proxy handling is not configured, the network rate limit may group them together. Do not turn on proxy trust unless the host's proxy behaviour is known.

## Before making the demo public

1. Confirm the host supports Python 3.13 and the pinned scikit-learn version.
2. Set the persistent database path and long-lived secret.
3. Set secure cookies under HTTPS.
4. Verify the proxy configuration; do not trust arbitrary forwarded headers.
5. Test a new session, fresh CSV inference, rate limits, and the demo reset/admin endpoints.
6. Check the live service's CPU, memory, request, and storage usage. The cost calculator is not a substitute for metered bills.
7. Keep the `SIMULATION · NO PAYMENTS` labels visible. Do not connect a real payment account without recipient vetting, sponsor consent, receipts, and payout reconciliation.
