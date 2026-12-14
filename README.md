# hf2ollama

![hf2ollama banner](hf2ollama.png)

Download GGUF models from Hugging Face, chat with them locally through
`llama-cpp-python`, and optionally create Ollama models without writing a
Modelfile manually.

## Features

- Browse and download GGUF files from Hugging Face
- Chat directly with downloaded models
- Configure model loading, CPU/GPU placement, context scaling, and sampling from the Chat tab
- Switch between local GGUF models
- Create Ollama models with custom instructions and temperature
- Keep inference local and private

## Requirements

- Python 3.9+
- Enough RAM or VRAM for your chosen model
- [Ollama](https://ollama.com/download) only for the Create Ollama Model tab

## Setup

Clone the project first:

[https://github.com/Ronald-PH/hf2ollama.git](https://github.com/Ronald-PH/hf2ollama.git)

```bash
git clone https://github.com/Ronald-PH/hf2ollama.git
cd hf2ollama
```

### Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If `llama-cpp-python` must compile locally, install the Visual Studio C++ Build
Tools. NVIDIA, Vulkan, and CPU-specific builds are available in its
[installation guide](https://github.com/abetlen/llama-cpp-python#installation).

### macOS

```bash
xcode-select --install
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Apple Silicon uses Metal acceleration when `llama-cpp-python` is installed
with Metal support.

### Linux (Debian/Ubuntu)

```bash
sudo apt update
sudo apt install -y python3 python3-venv build-essential cmake
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open <http://localhost:5050>.

## OpenAI-compatible API

Integrations can use hf2ollama as an OpenAI-compatible local endpoint:

- Base URL: `http://127.0.0.1:5050/v1`
- List models: `GET /v1/models`
- Chat: `POST /v1/chat/completions` (supports `stream: true`)
- The `model` value is the GGUF filename shown in the app, such as `model.gguf`.

Example with the OpenAI Python client:

```python
# Install the client separately with: pip install openai
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:5050/v1", api_key="local")
reply = client.chat.completions.create(
    model="model.gguf",
    messages=[{"role": "user", "content": "Hello!"}],
    temperature=0.7,
    max_tokens=512,
)
print(reply.choices[0].message.content)
```

The Chat tab exposes context and GPU layers, multi-GPU split, CPU threads,
batch sizes, memory mapping/locking, K/Q/V offload, flash attention, NUMA,
RoPE/YaRN scaling, temperature, output length, Top-K/Top-P/Min-P/Typical-P,
repeat/presence/frequency penalties, tail-free sampling, Mirostat, stop
sequences, JSON response format, token log probabilities, and logit bias.
Settings are saved in this browser. The API accepts matching model and sampling
fields; llama-cpp-python support can vary by installed version and backend.
Options that control loading take effect when the next chat request loads the
model.

The server accepts common sampling options including `temperature`,
`max_tokens`, `top_p`, `top_k`, `repeat_penalty`, `seed`, and `stop`.
Set `HF2OLLAMA_API_KEY` to require that bearer token for `/v1` requests.
By default, the server listens on `127.0.0.1`; configure `HF2OLLAMA_HOST`
and `HF2OLLAMA_PORT` to change the bind address and port.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `LLAMA_N_CTX` | `4096` | Model context window |
| `LLAMA_N_GPU_LAYERS` | `-1` | Layers offloaded to the GPU; use `0` for CPU |
| `LLAMA_N_THREADS` | automatic | CPU inference threads |
| `LLAMA_N_BATCH` | `512` | Prompt processing batch size |
| `LLAMA_FLASH_ATTN` | `0` | Enable flash attention with `1` |
| `HF_TOKEN` | unset | Access token for gated or private repositories |
| `HF2OLLAMA_API_KEY` | unset | Optional bearer token for `/v1` API routes |
| `HF2OLLAMA_HOST` | `127.0.0.1` | Server bind address |
| `HF2OLLAMA_PORT` | `5050` | Server port |

Set these variables before starting `python app.py`. For example, in
PowerShell use `$env:LLAMA_N_GPU_LAYERS="35"` and `$env:LLAMA_N_CTX="8192"`;
in macOS/Linux use `export LLAMA_N_GPU_LAYERS=35` and
`export LLAMA_N_CTX=8192`. Restart the app to apply changed loading settings.
Only one GGUF model is kept in memory at a time; selecting another unloads
the previous one.
