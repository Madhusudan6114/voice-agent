# Gupta Mishthan Bhandar — Hinglish Voice Order Agent

A production-grade, interruptible Hinglish voice ordering agent for **Gupta Mishthan Bhandar** (run by Uncle Ramesh Gupta). Callers speak natural Hindi + English (Hinglish) over a phone call (Twilio Media Streams) or browser link (`/`), place pickup or delivery orders, hear a complete read-back confirmation, and trigger real backend actions: an idempotent row in **Google Sheets** (with local CSV sink in dev) and a **WhatsApp/SMS summary** to the shop owner.

---

## Setup in Under 10 Minutes

### 1. Prerequisites
- Python 3.11+ (tested on Python 3.12)
- Optional for live voice/integrations: Anthropic API key (Claude), Sarvam AI key (Hinglish STT/TTS), Deepgram/ElevenLabs fallback keys, Twilio account + phone number, Google Service Account JSON.

### 2. Install & Configure
```bash
git clone <your-repo-url>
cd "voice agent"
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp config/.env.example .env
```

For quick local trying without paid API keys, set in `.env`:
```env
VOICE_PIPELINE_MODE=mock
VERIFY_TWILIO_SIGNATURE=false
```
For full production or free-tier LLM mode, set `VOICE_PIPELINE_MODE=live` and configure one LLM key (`GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/), `GROQ_API_KEY` from [Groq Console](https://console.groq.com/), `LLM_PROVIDER=ollama` for local offline Ollama, or `ANTHROPIC_API_KEY` for Claude), plus `SARVAM_API_KEY` / Google Sheets / Twilio credentials in `.env`. (`LLM_PROVIDER=auto` automatically selects whichever real key is configured.)

### 3. Run the Server
```bash
uvicorn agent.server:app --host 0.0.0.0 --port 8000
```
- **Browser Voice Link**: Open `http://localhost:8000/` -> click **Start Call** -> speak or type Hinglish -> click **Interrupt (Barge-In)** anytime.
- **Public Shareable Link**: Run `ngrok http 8000` (or deploy to Fly.io / Render), set `PUBLIC_BASE_URL=https://<your-domain>` in `.env`, and share `https://<your-domain>/`.
- **Phone Number (Twilio)**: Point your Twilio Voice webhook (`A CALL COMES IN`, `HTTP POST`) to `https://<your-domain>/twilio/voice`.
- **Owner Daily Summary Dashboard**: Open `http://localhost:8000/dashboard` or query `GET /metrics/daily`.

### 4. Run Tests, Simulation & Audio Evaluation
```bash
# Full pytest suite (unit, tools, security, voice pipeline, observability, 32 scenarios, 12 audio utterances)
pytest -v

# Standalone 32-scenario simulation report (add --live for live Claude API)
python -m tests.simulate

# Standalone 12-utterance audio evaluation report (add --live-stt --live-llm for live APIs)
python -m tests.audio_eval

# Operations CLI
python cli.py list-tenants
python cli.py report
python cli.py delete-transcript <call_id>
python cli.py purge --days 30
```

---

## Key Files
- [prompts/system_prompt.md](prompts/system_prompt.md) & [prompts/few_shot_examples.md](prompts/few_shot_examples.md) — Hinglish persona, short-turn voice style, and strict tool rules
- [data/menu.json](data/menu.json) — Authoritative mithai/snacks catalog, units, prices, and availability
- [agent/tools.py](agent/tools.py) & [agent/unit_normalizer.py](agent/unit_normalizer.py) — Strict JSON schemas, Hinglish fraction/unit parsing (`dedh`, `aadha`, `sava`, `paav`, `paune`), and server-side validation
- [agent/voice_pipeline.py](agent/voice_pipeline.py) & [agent/stt_tts.py](agent/stt_tts.py) — Interruptible STT -> Claude -> TTS loop with barge-in and Sarvam/Deepgram/ElevenLabs fallback
- [agent/server.py](agent/server.py) — FastAPI webhooks, WebSockets, signature checks, rate limiting, and owner dashboard
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/SCALING.md](docs/SCALING.md), [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md), [docs/NOTE.md](docs/NOTE.md), [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)

---

## Deliberately Not Built
To keep the system simple, reliable, and focused on accurate voice ordering:
- **Online payments / UPI links**: Orders are cash-on-pickup or pay-on-delivery.
- **Languages beyond Hindi + English (Hinglish)**: Regional languages (Kannada, Tamil, Marathi) are out of scope for v1.
- **Delivery routing / driver dispatch**: The agent records the delivery address and time; Uncle Ramesh assigns his own runner.
- **Dynamic promotions / custom discounts**: All prices come strictly from `data/menu.json`.
