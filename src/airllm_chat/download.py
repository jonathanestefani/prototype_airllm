from __future__ import annotations

import argparse
import os

from huggingface_hub import snapshot_download

from .config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Baixa um modelo Hugging Face para uso com AirLLM.")
    parser.add_argument("--model-id", default=None, help="Repo id do modelo no Hugging Face.")
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Baixa apenas config, tokenizer e arquivos leves para validar acesso.",
    )
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Diretório local opcional para espelhar o snapshot.",
    )
    return parser


def main() -> None:
    settings = load_settings()
    args = build_parser().parse_args()
    model_id = args.model_id or settings.model_id

    os.environ.setdefault("HF_HOME", str(settings.hf_home))

    allow_patterns = None
    if args.metadata_only:
        allow_patterns = [
            "*.json",
            "*.model",
            "*.py",
            "*.txt",
            "*.md",
            "tokenizer.*",
            "special_tokens_map.json",
            "generation_config.json",
        ]

    local_path = snapshot_download(
        repo_id=model_id,
        allow_patterns=allow_patterns,
        local_dir=args.local_dir,
    )
    print(local_path)


if __name__ == "__main__":
    main()
