from __future__ import annotations

import argparse
import asyncio
import io
import json
import tempfile
import wave
from pathlib import Path
from typing import Any

from agent.llm_agent import AnthropicBackend, VoiceOrderAgent
from agent.notifier import OwnerNotifier
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.stt_tts import MockTTS, ResilientSTT, ResilientTTS, build_stt_tts
from agent.tools import OrderToolbox
from agent.voice_pipeline import VoiceSession, pcm16_rms
from config.settings import BASE_DIR, Settings, load_tenant_config
from tests.simulate import SimulationLLMBackend


class ValidatedAudioReplaySTT:
    """Validates real WAV PCM16 waveform energy and yields the ground-truth audio transcript in offline mode."""

    name = "audio_replay_stt"

    def __init__(self, expected_transcript: str) -> None:
        self.expected_transcript = expected_transcript

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            if pcm16_rms(frames) < 100.0:
                return ""
        return self.expected_transcript


async def run_audio_eval(live_stt: bool = False, live_llm: bool = False) -> dict[str, Any]:
    samples_dir = BASE_DIR / "tests" / "audio_samples"
    manifest = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))

    latencies: list[float] = []
    passed = 0
    failures: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for item in manifest:
            uid = item["id"]
            wav_path = samples_dir / item["file"]
            wav_bytes = wav_path.read_bytes()

            udir = tmp_path / uid
            udir.mkdir(parents=True, exist_ok=True)
            settings = Settings(
                database_url=f"sqlite:///{udir / 'aud.db'}",
                voice_pipeline_mode="live" if (live_stt or live_llm) else "mock",
                runtime_dir=udir,
            )
            store = OrderStore(udir / "aud.db")
            sheets = SheetsWriter(settings, local_csv_path=udir / "orders.csv")
            notifier = OwnerNotifier(settings, local_log_path=udir / "notify.jsonl")
            tenant = load_tenant_config("gupta_sweets")
            toolbox = OrderToolbox(
                settings=settings,
                store=store,
                sheets=sheets,
                notifier=notifier,
                tenant=tenant,
                call_id=f"aud-{uid}",
            )
            draft_id = f"draft-{uid}"
            backend = (
                AnthropicBackend(settings.anthropic_api_key, settings.claude_model, settings.llm_timeout_seconds)
                if live_llm
                else SimulationLLMBackend(toolbox, draft_id)
            )
            agent = VoiceOrderAgent(settings=settings, toolbox=toolbox, tenant=tenant, backend=backend, order_draft_id=draft_id)

            if live_stt:
                stt, tts = build_stt_tts(settings)
            else:
                stt = ResilientSTT(ValidatedAudioReplaySTT(item["transcript"]))
                tts = ResilientTTS(MockTTS())

            async def _noop_send(_b: bytes) -> None:
                return None

            session = VoiceSession(
                call_id=f"aud-{uid}",
                agent=agent,
                stt=stt,
                tts=tts,
                send_audio_cb=_noop_send,
            )

            r1 = await session.process_audio_turn(wav_bytes, sample_rate=16000)
            latencies.append(r1["metrics"]["total_ms"])
            r2 = await session.process_text_turn(item["confirm_transcript"])
            latencies.append(r2["metrics"]["total_ms"])

            order = store.get_order(agent.last_order_id or "")
            if not order:
                failures.append({"id": uid, "reason": "order not saved"})
                continue
            item_ok = any(
                it.item_id == item["expected_item_id"] and abs(it.base_quantity - item["expected_base_qty"]) < 1e-4
                for it in order.items
            )
            total_ok = abs(order.total_inr - item["expected_total_inr"]) < 0.01
            if item_ok and total_ok:
                passed += 1
            else:
                failures.append(
                    {
                        "id": uid,
                        "reason": f"mismatch: got items={[it.model_dump() for it in order.items]}, total={order.total_inr}",
                    }
                )

    total = len(manifest)
    sorted_lat = sorted(latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
    return {
        "total_audio_utterances": total,
        "passed": passed,
        "failed": total - passed,
        "order_accuracy": round(passed / total, 4) if total else 0.0,
        "completion_rate": round(passed / total, 4) if total else 0.0,
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 12 spoken audio utterances end to end")
    parser.add_argument("--live-stt", action="store_true", help="Use live Sarvam/Deepgram STT")
    parser.add_argument("--live-llm", action="store_true", help="Use live Anthropic Claude LLM")
    args = parser.parse_args()
    report = asyncio.run(run_audio_eval(live_stt=args.live_stt, live_llm=args.live_llm))
    print(json.dumps(report, indent=2))
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
