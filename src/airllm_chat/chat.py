from __future__ import annotations

import argparse
import os
import platform
import re
from typing import Any

from airllm import AutoModel
from packaging.version import parse as parse_version
import torch
from transformers import __version__ as transformers_version

from .config import load_settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat CLI com AirLLM.")
    parser.add_argument("--model-id", default=None, help="Repo id ou path local do modelo.")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="auto, cpu ou cuda[:index]. No macOS Apple Silicon, AirLLM usa MLX.",
    )
    return parser


def build_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    chunks: list[str] = []
    for message in messages:
        chunks.append(f"{message['role']}: {message['content']}")
    chunks.append("assistant:")
    return "\n".join(chunks)


def resolve_runtime_device(device_arg: str | None) -> str:
    requested = (device_arg or "auto").strip().lower()

    if platform.system() == "Darwin":
        return "mlx"

    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    if requested == "cpu":
        return "cpu"

    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA foi solicitado, mas o torch nao detectou GPU CUDA neste host.")
        return requested

    raise ValueError(f"Device invalido: {device_arg}")


def to_model_input(input_ids: Any, runtime_device: str) -> Any:
    if platform.system() == "Darwin":
        import mlx.core as mx

        return mx.array(input_ids)

    if runtime_device.startswith("cuda"):
        return input_ids.to(runtime_device)

    return input_ids


def run_generation(
    model: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    runtime_device: str,
) -> str:
    tokens = model.tokenizer(
        [prompt],
        return_tensors="pt",
        return_attention_mask=True,
        truncation=True,
        padding=False,
    )
    model_input = to_model_input(tokens["input_ids"], runtime_device)
    attention_mask = tokens.get("attention_mask")
    if attention_mask is not None:
        attention_mask = to_model_input(attention_mask, runtime_device)

    pad_token_id = model.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = model.tokenizer.eos_token_id

    output = model.generate(
        model_input,
        attention_mask=attention_mask,
        pad_token_id=pad_token_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        use_cache=True,
        return_dict_in_generate=True,
    )

    if isinstance(output, str):
        return output.strip()

    if hasattr(output, "sequences"):
        return model.tokenizer.decode(output.sequences[0], skip_special_tokens=True).strip()

    return str(output).strip()


def model_cache_subdir(model_id: str) -> str:
    # Keep shards isolated per model to avoid shape collisions across checkpoints.
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", model_id.strip())


def main() -> None:
    settings = load_settings()
    args = build_parser().parse_args()

    os.environ.setdefault("HF_HOME", str(settings.hf_home))

    model_id = args.model_id or settings.model_id
    max_new_tokens = args.max_new_tokens or settings.max_new_tokens
    temperature = args.temperature if args.temperature is not None else settings.temperature
    system_prompt = args.system_prompt or settings.system_prompt
    runtime_device = resolve_runtime_device(args.device or settings.device)

    print(f"Carregando modelo: {model_id}")
    print(f"Backend: {runtime_device}")
    if parse_version(transformers_version) >= parse_version("4.46"):
        raise RuntimeError(
            "transformers>=4.46 detectado e incompatível com AirLLM 2.11.0 neste projeto. "
            "Rode: python -m pip install --upgrade --force-reinstall \"transformers<4.46\" \"optimum<2\""
        )
    if "fp8" in model_id.lower():
        raise RuntimeError(
            "Modelo FP8 detectado. "
            "Nesta stack (AirLLM 2.11.0 + optimum<2 + transformers<4.46), "
            "use um modelo nao-FP8 (ex.: nvidia/Llama-3.1-Nemotron-Nano-8B-v1)."
        )

    layer_shards_path = settings.layer_shards_dir / model_cache_subdir(model_id)
    layer_shards_path.mkdir(parents=True, exist_ok=True)
    # AirLLM pode falhar ao remover shards originais no Windows durante o split.
    delete_original = platform.system() != "Windows"
    model_kwargs = {
        "profiling_mode": True,
        "layer_shards_saving_path": str(layer_shards_path),
        "delete_original": delete_original,
    }
    if runtime_device != "mlx":
        model_kwargs["device"] = runtime_device

    model = AutoModel.from_pretrained(model_id, **model_kwargs)

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    print("Chat iniciado. Use /exit para sair, /reset para limpar o contexto.")

    while True:
        try:
            user_text = input("\nvoce> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrado.")
            return

        if not user_text:
            continue
        if user_text == "/exit":
            print("Encerrado.")
            return
        if user_text == "/reset":
            messages = [{"role": "system", "content": system_prompt}]
            print("Contexto limpo.")
            continue

        messages.append({"role": "user", "content": user_text})
        prompt = build_prompt(model.tokenizer, messages)
        answer = run_generation(
            model,
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            runtime_device=runtime_device,
        )
        print(f"\nassistente> {answer}")
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
