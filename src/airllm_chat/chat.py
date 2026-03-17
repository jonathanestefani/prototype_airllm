from __future__ import annotations

import argparse
import os
import platform
from typing import Any

from airllm import AutoModel
import torch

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
        return_attention_mask=False,
        truncation=True,
        padding=False,
    )
    model_input = to_model_input(tokens["input_ids"], runtime_device)
    output = model.generate(
        model_input,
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

    model_kwargs = {
        "profiling_mode": True,
        "layer_shards_saving_path": str(settings.layer_shards_dir),
        "delete_original": True,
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
