from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass
class TenantConfig:
    tenant_id: str
    shop_name: str
    owner_name: str
    owner_phone: str
    city: str
    shop_address: str
    hours: str
    delivery_radius_km: float
    delivery_min_order_inr: float
    delivery_fee_inr: float
    languages: list[str]
    default_language: str
    greeting_disclosure: str
    menu_path: str
    sheet_id_env: str = "GOOGLE_SHEETS_SPREADSHEET_ID"
    max_concurrent_calls: int = 20


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").lower())
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    claude_model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514"))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    gemini_fallback_models: list[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in os.getenv(
                "GEMINI_FALLBACK_MODELS",
                "gemini-3.1-flash-lite-preview,gemini-flash-lite-latest",
            ).split(",")
            if m.strip()
        ]
    )
    gemini_max_retries_per_model: int = field(
        default_factory=lambda: max(1, int(os.getenv("GEMINI_MAX_RETRIES_PER_MODEL", "2")))
    )
    gemini_retry_base_seconds: float = field(
        default_factory=lambda: float(os.getenv("GEMINI_RETRY_BASE_SECONDS", "0.2"))
    )
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2")))
    llm_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "8.0")))

    sarvam_api_key: str = field(default_factory=lambda: os.getenv("SARVAM_API_KEY", ""))
    deepgram_api_key: str = field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", ""))
    stt_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("STT_TIMEOUT_SECONDS", "5.0")))

    elevenlabs_api_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""))
    elevenlabs_voice_id: str = field(default_factory=lambda: os.getenv("ELEVENLABS_VOICE_ID", "pNInz6obpgDQGcFmaJgB"))
    sarvam_tts_speaker: str = field(default_factory=lambda: os.getenv("SARVAM_TTS_SPEAKER", "meera"))
    tts_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("TTS_TIMEOUT_SECONDS", "6.0")))

    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./runtime_data/orders.db"))
    data_retention_days: int = field(default_factory=lambda: int(os.getenv("DATA_RETENTION_DAYS", "30")))

    google_sheets_spreadsheet_id: str = field(default_factory=lambda: os.getenv("GOOGLE_SHEETS_SPREADSHEET_ID", ""))
    google_sheets_worksheet_name: str = field(default_factory=lambda: os.getenv("GOOGLE_SHEETS_WORKSHEET_NAME", "Orders"))
    google_service_account_json: str = field(default_factory=lambda: os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", ""))

    notify_provider: str = field(default_factory=lambda: os.getenv("NOTIFY_PROVIDER", "log"))
    twilio_account_sid: str = field(default_factory=lambda: os.getenv("TWILIO_ACCOUNT_SID", ""))
    twilio_auth_token: str = field(default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    twilio_from_number: str = field(default_factory=lambda: os.getenv("TWILIO_FROM_NUMBER", ""))
    twilio_whatsapp_from: str = field(default_factory=lambda: os.getenv("TWILIO_WHATSAPP_FROM", ""))
    whatsapp_cloud_token: str = field(default_factory=lambda: os.getenv("WHATSAPP_CLOUD_TOKEN", ""))
    whatsapp_phone_number_id: str = field(default_factory=lambda: os.getenv("WHATSAPP_PHONE_NUMBER_ID", ""))
    owner_phone: str = field(default_factory=lambda: os.getenv("OWNER_PHONE", "+919800000000"))

    public_base_url: str = field(default_factory=lambda: os.getenv("PUBLIC_BASE_URL", "http://localhost:8000"))
    verify_twilio_signature: bool = field(default_factory=lambda: os.getenv("VERIFY_TWILIO_SIGNATURE", "true").lower() == "true")
    rate_limit_max_calls_per_minute: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_MAX_CALLS_PER_MINUTE", "10")))
    max_concurrent_calls: int = field(default_factory=lambda: int(os.getenv("MAX_CONCURRENT_CALLS", "50")))
    default_tenant_id: str = field(default_factory=lambda: os.getenv("DEFAULT_TENANT_ID", "gupta_sweets"))
    voice_pipeline_mode: str = field(default_factory=lambda: os.getenv("VOICE_PIPELINE_MODE", "live"))

    runtime_dir: Path = field(default_factory=lambda: BASE_DIR / "runtime_data")

    def ensure_runtime_dir(self) -> Path:
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        return self.runtime_dir

    def sqlite_path(self) -> Path:
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix):
            raw = self.database_url[len(prefix):]
            p = Path(raw)
            if not p.is_absolute():
                p = BASE_DIR / p
            p.parent.mkdir(parents=True, exist_ok=True)
            return p
        self.ensure_runtime_dir()
        return self.runtime_dir / "orders.db"


def load_tenant_config(tenant_id: str | None = None) -> TenantConfig:
    tid = tenant_id or os.getenv("DEFAULT_TENANT_ID", "gupta_sweets")
    path = BASE_DIR / "config" / "tenants" / f"{tid}.json"
    if not path.exists():
        raise FileNotFoundError(f"Tenant config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return TenantConfig(**data)


def list_tenants() -> list[str]:
    tenants_dir = BASE_DIR / "config" / "tenants"
    if not tenants_dir.exists():
        return []
    return sorted(p.stem for p in tenants_dir.glob("*.json"))


def load_menu(menu_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(menu_path) if menu_path else BASE_DIR / "data" / "menu.json"
    if not path.is_absolute():
        path = BASE_DIR / path
    return json.loads(path.read_text(encoding="utf-8"))


def load_system_prompt(tenant: TenantConfig | None = None) -> str:
    sys_prompt = (BASE_DIR / "prompts" / "system_prompt.md").read_text(encoding="utf-8")
    few_shot = (BASE_DIR / "prompts" / "few_shot_examples.md").read_text(encoding="utf-8")
    if tenant is not None:
        tenant_ctx = (
            f"\n\n# Active Tenant Metadata\n"
            f"- Shop: {tenant.shop_name}\n"
            f"- Owner: {tenant.owner_name}\n"
            f"- Address: {tenant.shop_address}\n"
            f"- Hours: {tenant.hours}\n"
            f"- Delivery fee: Rs {tenant.delivery_fee_inr} (min order Rs {tenant.delivery_min_order_inr}, within {tenant.delivery_radius_km} km)\n"
        )
    else:
        tenant_ctx = ""
    return f"{sys_prompt}{tenant_ctx}\n\n{few_shot}"
