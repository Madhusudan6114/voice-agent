# Build Note

**Who it's for and why**
This agent is built for **Gupta Mishthan Bhandar**, a neighborhood Indian sweet and snacks shop run by Uncle **Ramesh Gupta**. During evening rush hours and festivals, phone orders interrupt counter billing and handwritten slips get quantities wrong (`dedh kilo`, `aadha`, `paanch sau gram`). The agent answers calls in natural Hinglish, reads back the full order and rupee total, saves a clean row to Google Sheets, and sends Uncle Ramesh a structured WhatsApp/SMS summary.

**What broke and what I did**
During simulation and Windows testing, three real issues surfaced: (1) SQLite connections stayed open after `with conn:` blocks on Windows, locking temp test databases until I added an explicit `conn.close()` context manager; (2) `VoiceSession` direct escalations on silence or STT/LLM outages logged to SQLite without setting `agent.escalated = True`, misreporting call outcomes; and (3) common spoken spellings like `"rasmalai"` and `"namak para"` were missing from `data/menu.json` aliases. Each failure is recorded in `docs/FAILURE_LOG.md`.

**What the other person said or did**
In simulated Hinglish caller trials, callers frequently switched quantities mid-sentence (`"2 kilo nahi, 1 kilo kar do"`), mixed English and Hindi units (`"paanch sau gram"` + `"6 pieces"`), and asked for out-of-stock winter items (`"gajar ka halwa"`). Strict server-side unit normalization plus returning same-category alternatives from `lookup_menu` kept orders clean without hallucinated prices.

**What I'd build next with one more week**
I would replace HTTP turn-based STT/TTS calls with full-duplex streaming WebSockets (Sarvam streaming ASR + streaming TTS chunks) to shave ~250 ms off p95 latency, add an automated nightly Google Sheet reconciliation check, and run live noisy-shop-floor phone tests over Twilio PSTN.

**Tools and AI systems used**
FastAPI, Python 3.12, Anthropic Claude (tool use), Sarvam AI (Hinglish STT/TTS) with Deepgram/ElevenLabs fallbacks, Twilio Media Streams, Google Sheets API, SQLite, and pytest.

**What I chose not to build and why**
I deliberately skipped online UPI/card payments, languages beyond Hindi+English, and delivery driver routing. Adding payment links mid-call increases drop-off and compliance scope, whereas cash-on-pickup/delivery matches how neighborhood mithai shops already operate.
