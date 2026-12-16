# Video Demo Script (< 5 Minutes)

**Goal**: Show a real Hinglish voice call end-to-end, resulting in a confirmed Sheet/CSV row and an owner WhatsApp/SMS summary.

## 0:00 – 0:45 | Problem & Setup
- Show **Gupta Mishthan Bhandar** menu (`data/menu.json`) and system prompt (`prompts/system_prompt.md`).
- Start the server: `uvicorn agent.server:app --host 0.0.0.0 --port 8000`.
- Open `http://localhost:8000/` (browser link) and `http://localhost:8000/dashboard` side by side with `runtime_data/orders_sheet.csv` (or Google Sheet) and `runtime_data/owner_notifications.jsonl` (or owner phone WhatsApp).

## 0:45 – 2:30 | Live Hinglish Call (Happy Path + Mid-Call Change + Barge-In)
1. Click **Start Call** (or dial the Twilio number). Hear the recording consent disclosure.
2. Speak: *"Bhaiya dedh kilo kaju katli aur chaar piece samosa dena."*
   - Point out `lookup_menu`, `add_or_update_item` converting `dedh` -> `1.5 kg`, and short 1–2 sentence Hinglish reply.
3. Click **Interrupt (Barge-In)** mid-reply and say: *"Arey nahi, samosa hata do, aur pickup shaam 6 baje, naam Priya, phone 9876543210."*
   - Show audio playback cancelling immediately and `samosa` removed (`quantity=0`).
4. Listen to full read-back (`1.5 kg Kaju Katli, Rs 1,440, pickup shaam 6 baje, Priya`) and say: *"Haan confirm kar do."*
5. Agent confirms `ORD-1001` **only after** `submit_order` succeeds.

## 2:30 – 3:30 | Action Verification (Sheet Row + Owner Message)
- Refresh the **Google Sheet** / `runtime_data/orders_sheet.csv`: show the new sanitized `ORD-1001` row matching the exact spoken order.
- Show the **WhatsApp/SMS message** (`runtime_data/owner_notifications.jsonl` or phone screen) received by Uncle Ramesh with itemized breakdown and Rs 1,440 total.

## 3:30 – 4:30 | Observability, Tests & Evaluation
- Refresh `/dashboard` to show call count, completion rate, avg/p95 latency, and estimated call cost.
- Run `pytest -v` in terminal showing all unit, security, pipeline, 32 simulation scenarios, and 12 audio utterance checks passing.
