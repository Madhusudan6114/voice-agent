from __future__ import annotations

import asyncio
import logging
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from agent.llm_agent import VoiceOrderAgent
from agent.stt_tts import ResilientSTT, ResilientTTS

logger = logging.getLogger(__name__)


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute RMS energy of 16-bit signed little-endian PCM audio."""
    count = len(pcm_bytes) // 2
    if count == 0:
        return 0.0
    samples = struct.unpack(f"<{count}h", pcm_bytes[: count * 2])
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / count)


def ulaw_to_pcm16(ulaw_bytes: bytes) -> bytes:
    """Convert ITU G.711 u-law 8kHz bytes to signed 16-bit PCM without audioop dependency."""
    out = bytearray(len(ulaw_bytes) * 2)
    for idx, b in enumerate(ulaw_bytes):
        u = (~b) & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        val = -sample if sign else sample
        struct.pack_into("<h", out, idx * 2, max(-32768, min(32767, val)))
    return bytes(out)


def pcm16_to_ulaw(pcm_bytes: bytes) -> bytes:
    """Convert signed 16-bit PCM to ITU G.711 u-law 8kHz bytes."""
    count = len(pcm_bytes) // 2
    out = bytearray(count)
    bias = 0x84
    clip = 32635
    for i in range(count):
        sample = struct.unpack_from("<h", pcm_bytes, i * 2)[0]
        sign = 0x80 if sample < 0 else 0x00
        if sample < 0:
            sample = -sample
        if sample > clip:
            sample = clip
        sample += bias
        exponent = 7
        mask = 0x4000
        while exponent > 0 and (sample & mask) == 0:
            exponent -= 1
            mask >>= 1
        mantissa = (sample >> (exponent + 3)) & 0x0F
        out[i] = (~(sign | (exponent << 4) | mantissa)) & 0xFF
    return bytes(out)


@dataclass
class TurnMetrics:
    turn_index: int
    stt_ms: float
    llm_ms: float
    tts_ms: float
    total_ms: float
    stt_provider: str
    tts_provider: str
    interrupted: bool = False


@dataclass
class VoiceSession:
    """Real-time interruptible STT -> LLM -> TTS conversation loop for a single call."""

    call_id: str
    agent: VoiceOrderAgent
    stt: ResilientSTT
    tts: ResilientTTS
    send_audio_cb: Callable[[bytes], Awaitable[None]]
    clear_audio_cb: Callable[[], Awaitable[None]] | None = None
    barge_in_rms_threshold: float = 900.0
    max_unclear_turns: int = 2

    is_speaking: bool = False
    unclear_streak: int = 0
    turn_metrics: list[TurnMetrics] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    _output_task: asyncio.Task | None = None
    _interrupted: bool = False

    async def handle_barge_in(self) -> bool:
        """Cancel active TTS playback immediately when caller starts speaking."""
        if not self.is_speaking:
            return False
        self._interrupted = True
        if self._output_task and not self._output_task.done():
            self._output_task.cancel()
            try:
                await self._output_task
            except asyncio.CancelledError:
                pass
        self.is_speaking = False
        if self.clear_audio_cb:
            await self.clear_audio_cb()
        logger.info("Call %s: barge-in interrupted active TTS", self.call_id)
        return True

    def should_barge_in(self, pcm16_chunk: bytes) -> bool:
        return self.is_speaking and pcm16_rms(pcm16_chunk) >= self.barge_in_rms_threshold

    async def process_audio_turn(self, audio_bytes: bytes, sample_rate: int = 16000) -> dict:
        t0 = time.perf_counter()
        if self.is_speaking:
            await self.handle_barge_in()

        t_stt0 = time.perf_counter()
        try:
            caller_text, stt_prov = await self.stt.transcribe(audio_bytes, sample_rate=sample_rate)
        except Exception as exc:
            logger.exception("Call %s STT total failure (%s): %s", self.call_id, type(exc).__name__, exc)
            self.agent.toolbox.escalate_to_human("stt_provider_outage")
            self.agent.escalated = True
            fallback_msg = "Maaf kijiye, abhi voice system mein dikkat aa rahi hai. Ramesh ji aapko turant call back karenge."
            return await self._emit_reply(fallback_msg, stt_ms=0.0, llm_ms=0.0, stt_prov="failed", t0=t0)
        stt_ms = (time.perf_counter() - t_stt0) * 1000.0

        return await self._run_llm_and_tts(caller_text, stt_ms=stt_ms, stt_prov=stt_prov, t0=t0)

    async def process_text_turn(self, caller_text: str) -> dict:
        t0 = time.perf_counter()
        if self.is_speaking:
            await self.handle_barge_in()
        return await self._run_llm_and_tts(caller_text, stt_ms=0.0, stt_prov="text_input", t0=t0)

    async def _run_llm_and_tts(self, caller_text: str, *, stt_ms: float, stt_prov: str, t0: float) -> dict:
        cleaned = (caller_text or "").strip()
        if not cleaned:
            self.unclear_streak += 1
            if self.unclear_streak >= self.max_unclear_turns:
                self.agent.toolbox.escalate_to_human("repeated_silence_or_noise")
                self.agent.escalated = True
                reply = "Aapki awaaz abhi bhi nahi aa rahi, main Ramesh ji ko bol deta hoon woh aapko call back karenge."
            else:
                reply = "Aapki awaaz clear nahi aa rahi, kya aap thoda zor se bol sakte hain?"
            return await self._emit_reply(reply, stt_ms=stt_ms, llm_ms=0.0, stt_prov=stt_prov, t0=t0)

        self.unclear_streak = 0
        self.transcript.append({"role": "caller", "text": cleaned})

        t_llm0 = time.perf_counter()
        try:
            turn_res = await asyncio.to_thread(self.agent.handle_caller_text, cleaned)
            reply_text = turn_res.reply_text
            self.tool_calls.extend(turn_res.tool_calls)
        except Exception as exc:
            model_name = getattr(getattr(self.agent, "backend", None), "model", "unknown")
            logger.exception(
                "Call %s LLM failure (model=%s, type=%s): %s",
                self.call_id,
                model_name,
                type(exc).__name__,
                exc,
            )
            try:
                self.agent.toolbox.escalate_to_human("llm_provider_outage")
            except Exception as esc_exc:
                logger.warning("Call %s failed to log escalation: %s", self.call_id, esc_exc)
            self.agent.escalated = True
            reply_text = "Maaf kijiye, thoda system issue aa raha hai. Ramesh ji aapko jaldi call back karenge."
        llm_ms = (time.perf_counter() - t_llm0) * 1000.0

        self.transcript.append({"role": "assistant", "text": reply_text})
        return await self._emit_reply(reply_text, stt_ms=stt_ms, llm_ms=llm_ms, stt_prov=stt_prov, t0=t0)

    async def _emit_reply(
        self,
        reply_text: str,
        *,
        stt_ms: float,
        llm_ms: float,
        stt_prov: str,
        t0: float,
    ) -> dict:
        t_tts0 = time.perf_counter()
        tts_prov = "none"
        audio_bytes = b""
        try:
            audio_bytes, tts_prov = await self.tts.synthesize(reply_text)
        except Exception as exc:
            logger.exception("Call %s TTS total failure (%s): %s", self.call_id, type(exc).__name__, exc)
            tts_prov = "failed"
        tts_ms = (time.perf_counter() - t_tts0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        self._interrupted = False
        if audio_bytes:
            self._output_task = asyncio.create_task(self._stream_audio(audio_bytes))
            try:
                await self._output_task
            except asyncio.CancelledError:
                pass

        metrics = TurnMetrics(
            turn_index=len(self.turn_metrics) + 1,
            stt_ms=round(stt_ms, 1),
            llm_ms=round(llm_ms, 1),
            tts_ms=round(tts_ms, 1),
            total_ms=round(total_ms, 1),
            stt_provider=stt_prov,
            tts_provider=tts_prov,
            interrupted=self._interrupted,
        )
        self.turn_metrics.append(metrics)

        return {
            "reply_text": reply_text,
            "audio_bytes": audio_bytes,
            "order_id": self.agent.last_order_id,
            "escalated": self.agent.escalated,
            "metrics": metrics.__dict__,
        }

    async def _stream_audio(self, audio_bytes: bytes, chunk_size: int = 3200) -> None:
        self.is_speaking = True
        try:
            for i in range(0, len(audio_bytes), chunk_size):
                await self.send_audio_cb(audio_bytes[i : i + chunk_size])
                await asyncio.sleep(0)
        finally:
            self.is_speaking = False
