from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import struct
import wave
from typing import Protocol

import httpx

from config.settings import Settings

logger = logging.getLogger(__name__)


def build_wav_bytes(pcm16: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16)
    return buf.getvalue()


def synthesize_tone_wav(duration_sec: float = 0.25, sample_rate: int = 16000, freq: float = 440.0) -> bytes:
    n_samples = int(sample_rate * duration_sec)
    frames = bytearray()
    for i in range(n_samples):
        val = int(4000 * math.sin(2.0 * math.pi * freq * i / sample_rate))
        frames.extend(struct.pack("<h", val))
    return build_wav_bytes(bytes(frames), sample_rate=sample_rate)


class STTProvider(Protocol):
    name: str

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str: ...


class TTSProvider(Protocol):
    name: str

    async def synthesize(self, text: str) -> bytes: ...


class SarvamSTT:
    """Sarvam AI STT tuned for Hindi / English (Hinglish) Indian code-mixed speech."""

    name = "sarvam_stt"

    def __init__(self, api_key: str, timeout: float = 5.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        wav_bytes = audio_bytes if audio_bytes[:4] == b"RIFF" else build_wav_bytes(audio_bytes, sample_rate)
        headers = {"api-subscription-key": self.api_key}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        data = {"model": "saarika:v2", "language_code": "unknown"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post("https://api.sarvam.ai/speech-to-text", headers=headers, files=files, data=data)
            resp.raise_for_status()
            payload = resp.json()
            return (payload.get("transcript") or "").strip()


class DeepgramSTT:
    """Deepgram Nova-2 fallback STT with multilingual code-mixed support."""

    name = "deepgram_stt"

    def __init__(self, api_key: str, timeout: float = 5.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        wav_bytes = audio_bytes if audio_bytes[:4] == b"RIFF" else build_wav_bytes(audio_bytes, sample_rate)
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "audio/wav",
        }
        params = {"model": "nova-2", "smart_format": "true", "detect_language": "true"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post("https://api.deepgram.com/v1/listen", headers=headers, params=params, content=wav_bytes)
            resp.raise_for_status()
            payload = resp.json()
            alt = payload["results"]["channels"][0]["alternatives"][0]
            return (alt.get("transcript") or "").strip()


class MockSTT:
    name = "mock_stt"

    def __init__(self, fixed_transcript: str = "ek kilo kaju katli") -> None:
        self.fixed_transcript = fixed_transcript

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        if not audio_bytes:
            return ""
        return self.fixed_transcript


class SarvamTTS:
    """Sarvam AI Bulbul v2 natural Hinglish TTS."""

    name = "sarvam_tts"

    def __init__(self, api_key: str, speaker: str = "meera", timeout: float = 6.0) -> None:
        self.api_key = api_key
        self.speaker = speaker
        self.timeout = timeout

    async def synthesize(self, text: str) -> bytes:
        headers = {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "inputs": [text],
            "target_language_code": "hi-IN",
            "speaker": self.speaker,
            "model": "bulbul:v2",
            "enable_preprocessing": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post("https://api.sarvam.ai/text-to-speech", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            b64_audio = data["audios"][0]
            return base64.b64decode(b64_audio)


class ElevenLabsTTS:
    """ElevenLabs multilingual v2 fallback TTS."""

    name = "elevenlabs_tts"

    def __init__(self, api_key: str, voice_id: str, timeout: float = 6.0) -> None:
        self.api_key = api_key
        self.voice_id = voice_id
        self.timeout = timeout

    async def synthesize(self, text: str) -> bytes:
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.45, "similarity_boost": 0.75},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.content


class MockTTS:
    name = "mock_tts"

    async def synthesize(self, text: str) -> bytes:
        return synthesize_tone_wav(duration_sec=0.15)


class ResilientSTT:
    """Primary -> fallback STT with timeout and single retry."""

    def __init__(self, primary: STTProvider, fallback: STTProvider | None = None, timeout: float = 5.0) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout = timeout

    async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> tuple[str, str]:
        providers = [self.primary] + ([self.fallback] if self.fallback else [])
        last_err: Exception | None = None
        for prov in providers:
            for attempt in range(2):
                try:
                    text = await asyncio.wait_for(
                        prov.transcribe(audio_bytes, sample_rate=sample_rate),
                        timeout=self.timeout,
                    )
                    return text, prov.name
                except Exception as exc:
                    last_err = exc
                    logger.warning("STT %s attempt %d failed: %s", prov.name, attempt + 1, exc)
                    await asyncio.sleep(0.05)
        raise RuntimeError(f"All STT providers failed: {last_err}")


class ResilientTTS:
    """Primary -> fallback TTS with timeout and single retry."""

    def __init__(self, primary: TTSProvider, fallback: TTSProvider | None = None, timeout: float = 6.0) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout = timeout

    async def synthesize(self, text: str) -> tuple[bytes, str]:
        providers = [self.primary] + ([self.fallback] if self.fallback else [])
        last_err: Exception | None = None
        for prov in providers:
            for attempt in range(2):
                try:
                    audio = await asyncio.wait_for(prov.synthesize(text), timeout=self.timeout)
                    return audio, prov.name
                except Exception as exc:
                    last_err = exc
                    logger.warning("TTS %s attempt %d failed: %s", prov.name, attempt + 1, exc)
                    await asyncio.sleep(0.05)
        raise RuntimeError(f"All TTS providers failed: {last_err}")


def build_stt_tts(settings: Settings) -> tuple[ResilientSTT, ResilientTTS]:
    if settings.voice_pipeline_mode == "mock":
        return (
            ResilientSTT(MockSTT(), timeout=settings.stt_timeout_seconds),
            ResilientTTS(MockTTS(), timeout=settings.tts_timeout_seconds),
        )

    stt_providers: list[STTProvider] = []
    if settings.sarvam_api_key:
        stt_providers.append(SarvamSTT(settings.sarvam_api_key, timeout=settings.stt_timeout_seconds))
    if settings.deepgram_api_key:
        stt_providers.append(DeepgramSTT(settings.deepgram_api_key, timeout=settings.stt_timeout_seconds))
    if not stt_providers:
        stt_providers.append(MockSTT())

    tts_providers: list[TTSProvider] = []
    if settings.sarvam_api_key:
        tts_providers.append(
            SarvamTTS(settings.sarvam_api_key, speaker=settings.sarvam_tts_speaker, timeout=settings.tts_timeout_seconds)
        )
    if settings.elevenlabs_api_key:
        tts_providers.append(
            ElevenLabsTTS(settings.elevenlabs_api_key, voice_id=settings.elevenlabs_voice_id, timeout=settings.tts_timeout_seconds)
        )
    if not tts_providers:
        tts_providers.append(MockTTS())

    return (
        ResilientSTT(stt_providers[0], stt_providers[1] if len(stt_providers) > 1 else None, timeout=settings.stt_timeout_seconds),
        ResilientTTS(tts_providers[0], tts_providers[1] if len(tts_providers) > 1 else None, timeout=settings.tts_timeout_seconds),
    )
