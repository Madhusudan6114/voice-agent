# Scaling to 1,000+ Tenants & Concurrent Users

## 1. Stateless Worker Topology
- **Stateless Web/Voice Workers**: Each FastAPI + `VoiceSession` instance holds only active WebSocket state in memory for the duration of a single call (~1–3 minutes). Any worker can handle any tenant because tenant metadata (`config/tenants/<tenant_id>.json`), menus (`data/*.json`), and prompts are loaded dynamically per call.
- **Horizontal Scaling**: Run multiple Uvicorn/Gunicorn workers behind a sticky-session WebSocket load balancer (ALB / Envoy / Fly.io) using `MAX_CONCURRENT_CALLS` per worker as a backpressure guard.

## 2. Shared State for Multi-Worker Production
| Component | Dev (Single Node) | Production (1,000+ Shops) |
| :--- | :--- | :--- |
| Order & Call Store | SQLite (`WAL` mode) | Managed PostgreSQL (`DATABASE_URL`) with connection pooling (`pgbouncer`) |
| Rate Limiter & Concurrency Gate | In-memory `SlidingWindowRateLimiter` / `ConcurrencyGate` | Redis (`INCR`/`EXPIRE` sliding window + distributed tenant semaphores) |
| Tenant & Menu Config | Local JSON files (`config/tenants/*.json`) | Postgres `tenants` + `menu_items` tables cached in Redis (60 s TTL) |
| Sheet & Notification Queues | Synchronous with 3x exponential backoff | Async worker queue (Celery/RQ/Temporal) for non-blocking post-call syncs |

## 3. Per-Call Cost Tracking & Budget Guardrails
- `estimate_call_cost_usd()` logs estimated cost per call (`calls.jsonl` + `call_logs.estimated_cost_usd`):
  - **Claude LLM**: ~$3 / 1M input tokens + ~$15 / 1M output tokens (~$0.008–$0.015 per 6-turn call).
  - **Sarvam STT + TTS**: ~$0.004 per turn (~$0.024 per 6-turn call).
  - **Twilio Telephony**: ~$0.013/min inbound voice (~$0.026 per 2-min call).
  - **Total per 2-minute order call**: **~$0.06 – $0.07** (~INR 5–6).
- **Guardrails**: `max_tokens=350`, max 8 tool iterations per turn, `RATE_LIMIT_MAX_CALLS_PER_MINUTE=10` per caller, and per-tenant `max_concurrent_calls=20`.

## 4. Concurrency Limits, Queueing & Human Fallback
- Each tenant config defines `max_concurrent_calls` and the server enforces `MAX_CONCURRENT_CALLS` globally via `ConcurrencyGate`.
- When a tenant or worker hits capacity, `/twilio/voice` or `/ws/voice` rejects gracefully with HTTP `429` / WS `1013` and plays a polite Hinglish message promising an immediate callback from the owner (or routes via Twilio `<Dial>` / voicemail fallback).

## 5. Known Limits of Current Implementation
1. **In-memory rate limiting & concurrency**: Works for a single-process deployment; multi-worker deployment requires swapping `agent/security.py` to Redis-backed counters.
2. **REST STT/TTS turn chunking**: Current `SarvamSTT`/`SarvamTTS` adapters buffer per-utterance WAV over HTTP rather than full-duplex streaming WebSockets, adding ~150–250 ms latency compared to native streaming STT/TTS sockets.
3. **Google Sheets API quota**: Google Sheets enforces ~60 write requests/min per project; above ~50 concurrent orders/min across 1,000 shops, batch appends or per-shop spreadsheets + Postgres primary storage are required.
4. **SQLite write contention**: Fine for single-shop/dev traffic; must switch `DATABASE_URL` to PostgreSQL before running multiple workers.
