from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class Settings:
    model_id: str
    hf_home: Path
    layer_shards_dir: Path
    max_new_tokens: int
    temperature: float
    system_prompt: str
    device: str


def load_settings() -> Settings:
    load_dotenv(ROOT_DIR / ".env")

    hf_home = Path(os.getenv("HF_HOME", ROOT_DIR / ".cache" / "huggingface")).expanduser()
    layer_shards_dir = Path(
        os.getenv("AIRLLM_LAYER_SHARDS_DIR", ROOT_DIR / ".cache" / "airllm" / "layer_shards")
    ).expanduser()

    hf_home.mkdir(parents=True, exist_ok=True)
    layer_shards_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        model_id=os.getenv("MODEL_ID", "nvidia/Llama-3.1-Nemotron-Nano-8B-v1"),
        hf_home=hf_home,
        layer_shards_dir=layer_shards_dir,
        max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "256")),
        temperature=float(os.getenv("TEMPERATURE", "0.2")),
        system_prompt=os.getenv("SYSTEM_PROMPT", "You are a concise assistant."),
        device=os.getenv("DEVICE", "auto"),
    )
