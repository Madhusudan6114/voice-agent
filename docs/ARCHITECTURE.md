# Architecture

## System Overview

```mermaid
flowchart LR
    Caller["Caller (Twilio Phone / Browser WebSocket)"] -->|"Audio Stream + Barge-in"| Server["FastAPI Server (agent/server.py)"]
    Server -->|"Signature Check + Rate Limit + Concurrency Gate"| Session["VoiceSession (agent/voice_pipeline.py)"]
    Session -->|"1. Transcribe"| STT["ResilientSTT: Sarvam -> Deepgram"]
    STT -->|"Text (<caller_speech>)"| Agent["VoiceOrderAgent: Claude + Tools"]
    Agent -->|"2. Validated Tool Calls"| Tools["OrderToolbox (agent/tools.py)"]
    Tools -->|"Idempotent Orders & Logs"| DB["SQLite / Postgres (agent/store.py)"]
    Tools -->|"Sanitized Row"| Sheets["Google Sheets API / CSV Sink"]
    Tools -->|"Order Summary"| Notifier["WhatsApp / Twilio SMS"]
    Agent -->|"3. Short Hinglish Reply"| TTS["ResilientTTS: Sarvam -> ElevenLabs"]
    TTS -->|"Audio Chunks"| Caller
    Session -->|"Per-call JSONL + Cost + Latency"| Obs["CallObservability (agent/observability.py)"]
```

## Core Design Principles

1. **Interruptible Real-Time Loop (`VoiceSession`)**:
   - Incoming 8 kHz u-law (Twilio) or 16 kHz PCM16 (Browser) audio is checked against RMS energy (`pcm16_rms`) for barge-in while TTS is streaming.
   - Barge-in immediately cancels the active `_output_task`, sends `clear` (Twilio) or `clear_audio` (browser), and processes the caller's interruption.
   - Target turn latency budget: STT (~250–350 ms) + Claude tool/text (~450–600 ms) + TTS first chunk (~250 ms) < **1.2 s**.

2. **Server-Side Authoritative Tools (`OrderToolbox`)**:
   - The LLM never computes totals or sets prices; `add_or_update_item`, `compute_total`, and `submit_order` always re-read `data/menu.json` and normalize Hinglish quantities (`dedh`, `aadha`, `sava`, `paav`, `paune`, `sade`) via `agent/unit_normalizer.py`.
   - `submit_order` enforces idempotency (`UNIQUE(idempotency_key)` = `<tenant_id>:<order_draft_id>`) and writes to Google Sheets **before** confirming `status: "success"`.
   - On `submit_order` / `notify_owner` failure, `VoiceOrderAgent` retries once automatically, then escalates honestly to `escalate_to_human`.

3. **Security & Privacy Controls**:
   - Caller speech is wrapped in `<caller_speech>...</caller_speech>` tags as untrusted input; tool schemas reject unknown properties (`additionalProperties: false`).
   - All cells written to Google Sheets / CSV pass through `sanitize_sheet_cell()` to neutralize leading `=`, `+`, `-`, `@`, `\t`, `\r` (formula injection).
   - Twilio webhook requests validate `X-Twilio-Signature` (`RequestValidator`), and per-caller/IP sliding-window rate limiting blocks abuse.
   - Recording/consent disclosure plays at call start; phone numbers are masked in call logs; transcripts can be deleted via `DELETE /calls/{call_id}/transcript` or purged via `DATA_RETENTION_DAYS`.
