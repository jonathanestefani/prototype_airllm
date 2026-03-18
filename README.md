# AirLLM Chat

Projeto minimo para testar `AirLLM` no macOS, Linux e Windows via CLI.

## Modelo padrao

O padrao deste projeto e `nvidia/Llama-3.1-Nemotron-Nano-8B-v1`.

Motivos:

- modelo publico no Hugging Face, sem gating manual;
- arquitetura compativel com o fluxo atual do AirLLM;
- mais pratico para GPU de 4 GB (GTX 1650 Ti) do que um 70B.

## Requisitos

- Python 3.11 ou 3.12
- `pip`
- espaco livre significativo em disco
- macOS Apple Silicon para backend `MLX`
- Linux ou Windows para backend `CUDA` ou `CPU`

`uv` e opcional. Se estiver instalado, pode ser usado para criar o ambiente e instalar dependencias.

No Windows, confirme que Python esta no PATH:

```powershell
python --version
```

Se aparecer mensagem da Microsoft Store, ainda nao ha instalacao valida no PATH.

Para usar GPU NVIDIA, o PyTorch precisa ser build CUDA (nao `+cpu`).

## Setup

### macOS

```bash
cp .env.example .env
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Linux

```bash
cp .env.example .env
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Windows PowerShell

```powershell
Copy-Item .env.example .env
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

Se voce alterou dependencias no `pyproject.toml`, rode novamente:

```powershell
python -m pip install -e .
```

## CUDA no Windows (GTX 1650 Ti)

Instale wheel CUDA do PyTorch pelo seletor oficial:

https://pytorch.org/get-started/locally/

Exemplo comum:

```powershell
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

Valide:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sem cuda')"
```

## Download do modelo

Depois da `venv` ativa e projeto instalado:

```powershell
python -m airllm_chat.download --metadata-only
python -m airllm_chat.download
```

## Rodando o chat

```powershell
python -m airllm_chat.chat
python -m airllm_chat.chat --device auto
python -m airllm_chat.chat --device cpu
python -m airllm_chat.chat --device cuda:0
```

Se `torch.cuda.is_available()` for `False`, `auto` cai para `cpu`.

Comandos no chat:

- `/reset` limpa historico
- `/exit` encerra

## Fluxo rapido no Windows

```powershell
Copy-Item .env.example .env
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m airllm_chat.download --metadata-only
python -m airllm_chat.download
python -m airllm_chat.chat --device cuda:0
```

## Notas tecnicas

- no Linux/Windows, o projeto usa `cuda:0` quando CUDA esta disponivel, senao `cpu`;
- com AirLLM `2.11.0`, use `optimum<2` e `transformers<4.46`;
- modelos FP8 como `nvidia/Llama-3.3-70B-Instruct-FP8` podem falhar nessa stack com erro de `input_scale`;
- no Windows, o projeto usa `delete_original=False` ao carregar modelo para evitar erro de remocao de shard;
- os shards agora sao separados por `model_id`; se voce usou modelos diferentes antes, limpe o cache legado em `.cache/airllm/layer_shards/splitted_model`;
- em GPU 4 GB, mantenha `MAX_NEW_TOKENS` baixo (`64` a `96`) para reduzir chance de OOM.

Se voce vir erro de `position_embeddings`/`NoneType` em `modeling_llama.py`, atualize a stack:

```powershell
python -m pip install --upgrade --force-reinstall "transformers<4.46" "optimum<2"
python -m pip install -e .
```
