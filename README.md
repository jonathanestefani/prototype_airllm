# AirLLM Chat

Projeto mínimo para testar `AirLLM` no macOS, Linux e Windows com um modelo 70B via CLI.

## Modelo escolhido

O padrão deste projeto é `nvidia/Llama-3.3-70B-Instruct-FP8`.

Motivos:

- é público no Hugging Face, sem gating manual;
- mantém arquitetura `LlamaForCausalLM`, que casa com os backends usados pelo `AirLLM`;
- ocupa menos espaço em disco do que uma variante BF16 completa.

## Requisitos

- Python 3.11 ou 3.12
- espaço livre significativo em disco
- macOS Apple Silicon para backend `MLX`
- Linux ou Windows para backend `CUDA` ou `CPU`

## Setup

### macOS

```bash
cp .env.example .env
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

### Linux

```bash
cp .env.example .env
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e .
```

### Windows PowerShell

```powershell
Copy-Item .env.example .env
uv venv --python 3.11
.venv\Scripts\Activate.ps1
uv pip install -e .
```

Se voce for usar GPU NVIDIA no Windows ou Linux, pode precisar instalar uma build de `torch` com CUDA adequada ao seu driver, seguindo a documentacao oficial do PyTorch.

## Download do modelo

Primeiro, valide acesso e tokenizer:

```bash
airllm-download --metadata-only
```

Depois, baixe o snapshot completo:

```bash
airllm-download
```

## Rodando o chat

```bash
airllm-chat
```

Tambem e possivel escolher o backend explicitamente:

```bash
airllm-chat --device auto
airllm-chat --device cpu
airllm-chat --device cuda:0
```

Comandos dentro do chat:

- `/reset` limpa o histórico
- `/exit` encerra

## Observações

- no macOS Apple Silicon, o `AirLLM` usa a implementacao `MLX`;
- no Linux e no Windows, este projeto escolhe `cuda:0` automaticamente quando houver CUDA e cai para `cpu` caso contrario;
- o primeiro carregamento pode demorar bastante porque o `AirLLM` reestrutura os pesos em shards por camada;
- checkpoints sharded tendem a funcionar melhor com o `AirLLM`;
- em `cpu`, um modelo 70B e funcional, mas pode ficar impraticavelmente lento;
- com modelos 70B, disco e tempo de download são o principal gargalo.
