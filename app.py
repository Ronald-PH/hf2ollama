"""
hf2ollama - Download GGUF models from Hugging Face and run them locally.

Requires:
  - pip install -r requirements.txt

Run:
  python app.py
Then open http://localhost:5050
"""
import gc
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone

import requests
from flask import Flask, jsonify, render_template, request
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import HfHubHTTPError, build_hf_headers

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# In-memory job store: {job_id: {status, stage, progress, log: [...], error}}
JOBS = {}
JOBS_LOCK = threading.Lock()
DOWNLOAD_CANCELS = {}
DOWNLOAD_RESPONSES = {}

hf_api = HfApi()
MODEL_LOCK = threading.Lock()
LOADED_MODEL = None
LOADED_MODEL_PATH = None
LOADED_MODEL_CONFIG = None


def _parse_model_settings(data):
    """Validate llama.cpp model and context settings supplied by the client."""
    defaults = {
        "n_ctx": _env_int("LLAMA_N_CTX", 4096),
        "n_gpu_layers": _env_int("LLAMA_N_GPU_LAYERS", -1),
        "n_threads": _env_int("LLAMA_N_THREADS", 0),
        "n_threads_batch": _env_int("LLAMA_N_THREADS_BATCH", 0),
        "n_batch": _env_int("LLAMA_N_BATCH", 512),
        "n_ubatch": _env_int("LLAMA_N_UBATCH", 512),
        "main_gpu": _env_int("LLAMA_MAIN_GPU", 0),
        "split_mode": os.environ.get("LLAMA_SPLIT_MODE", "layer"),
        "seed": _env_int("LLAMA_SEED", 0),
        "use_mmap": True,
        "use_mlock": False,
        "offload_kqv": True,
        "flash_attn": os.environ.get("LLAMA_FLASH_ATTN", "0").lower() in {"1", "true", "yes", "on"},
        "numa": False,
        "rope_freq_base": 0.0,
        "rope_freq_scale": 0.0,
        "yarn_ext_factor": -1.0,
        "yarn_attn_factor": 1.0,
        "yarn_beta_fast": 32.0,
        "yarn_beta_slow": 1.0,
        "yarn_orig_ctx": 0,
    }
    settings = dict(defaults)
    for key in settings:
        if key in data and data[key] is not None:
            settings[key] = data[key]

    int_ranges = {
        "n_ctx": (512, 131072),
        "n_gpu_layers": (-1, 512),
        "n_threads": (0, 512),
        "n_threads_batch": (0, 512),
        "n_batch": (1, 8192),
        "n_ubatch": (1, 8192),
        "main_gpu": (0, 32),
        "seed": (-1, 2147483647),
        "yarn_orig_ctx": (0, 131072),
    }
    for key, (minimum, maximum) in int_ranges.items():
        try:
            settings[key] = int(settings[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer") from exc
        if not minimum <= settings[key] <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")

    if settings["n_ubatch"] > settings["n_batch"]:
        raise ValueError("Micro batch size cannot be larger than batch size")
    if settings["split_mode"] not in {"none", "layer", "row"}:
        raise ValueError("split_mode must be none, layer, or row")

    boolean_keys = ("use_mmap", "use_mlock", "offload_kqv", "flash_attn", "numa")
    for key in boolean_keys:
        if settings[key] is not None and not isinstance(settings[key], bool):
            raise ValueError(f"{key} must be a boolean")

    float_ranges = {
        "rope_freq_base": (0.0, 100000.0),
        "rope_freq_scale": (0.0, 100000.0),
        "yarn_ext_factor": (-1.0, 10.0),
        "yarn_attn_factor": (0.0, 100.0),
        "yarn_beta_fast": (0.0, 10000.0),
        "yarn_beta_slow": (0.0, 10000.0),
    }
    for key, (minimum, maximum) in float_ranges.items():
        try:
            settings[key] = float(settings[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be numeric") from exc
        if not minimum <= settings[key] <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
    return settings


def _parse_sampling_options(data):
    """Validate generation controls supported by llama-cpp-python chat."""
    numeric = {
        "temperature": (0.7, 0.0, 5.0),
        "top_p": (0.95, 0.0, 1.0),
        "min_p": (0.05, 0.0, 1.0),
        "typical_p": (1.0, 0.0, 1.0),
        "repeat_penalty": (1.0, 0.0, 2.0),
        "presence_penalty": (0.0, -2.0, 2.0),
        "frequency_penalty": (0.0, -2.0, 2.0),
        "tfs_z": (1.0, 0.0, 10.0),
        "mirostat_tau": (5.0, 0.0, 20.0),
        "mirostat_eta": (0.1, 0.0, 1.0),
    }
    options = {}
    for key, (default, minimum, maximum) in numeric.items():
        try:
            value = float(data.get(key, default))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be numeric") from exc
        if not minimum <= value <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
        options[key] = value

    if "max_tokens" not in data and "max_completion_tokens" in data:
        data = {**data, "max_tokens": data["max_completion_tokens"]}
    integer_ranges = {"max_tokens": (1024, 1, 131072), "top_k": (40, 0, 10000), "mirostat_mode": (0, 0, 2)}
    for key, (default, minimum, maximum) in integer_ranges.items():
        try:
            value = int(data.get(key, default))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer") from exc
        if not minimum <= value <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
        options[key] = value

    seed = data.get("sampling_seed", data.get("seed"))
    if seed not in (None, ""):
        try:
            options["seed"] = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("sampling_seed must be an integer") from exc
    stop = data.get("stop")
    if isinstance(stop, str):
        stop = [line.strip() for line in stop.splitlines() if line.strip()]
    if stop is not None:
        if not isinstance(stop, list) or any(not isinstance(item, str) for item in stop):
            raise ValueError("stop must be a string or list of strings")
        options["stop"] = stop
    if data.get("logprobs"):
        options["logprobs"] = True
        try:
            top_logprobs = int(data.get("top_logprobs", 5))
        except (TypeError, ValueError) as exc:
            raise ValueError("top_logprobs must be an integer") from exc
        if not 0 <= top_logprobs <= 20:
            raise ValueError("top_logprobs must be between 0 and 20")
        options["top_logprobs"] = top_logprobs
    if data.get("json_mode"):
        options["response_format"] = {"type": "json_object"}
    elif data.get("response_format") not in (None, ""):
        response_format = data["response_format"]
        if isinstance(response_format, str):
            try:
                response_format = json.loads(response_format)
            except json.JSONDecodeError as exc:
                raise ValueError("response_format must be valid JSON") from exc
        if not isinstance(response_format, dict):
            raise ValueError("response_format must be a JSON object")
        options["response_format"] = response_format
    logit_bias = data.get("logit_bias")
    if logit_bias not in (None, ""):
        if isinstance(logit_bias, str):
            try:
                logit_bias = json.loads(logit_bias)
            except json.JSONDecodeError as exc:
                raise ValueError("logit_bias must be valid JSON") from exc
        if not isinstance(logit_bias, dict):
            raise ValueError("logit_bias must be a JSON object")
        try:
            options["logit_bias"] = {int(token): float(bias) for token, bias in logit_bias.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("logit_bias must map token IDs to numeric biases") from exc
    return options


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return int(default)


def _api_error(message, status):
    return jsonify({"error": {"message": message, "type": "invalid_request_error", "code": status}}), status


@app.before_request
def _protect_openai_api():
    """Optionally require a bearer token for the OpenAI-compatible API."""
    api_key = os.environ.get("HF2OLLAMA_API_KEY")
    if api_key and request.path.startswith("/v1/"):
        supplied = request.headers.get("Authorization", "")
        if supplied != f"Bearer {api_key}":
            return _api_error("Invalid or missing API key.", 401)


def _log(job_id, message, stage=None, progress=None):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["log"].append(message)
        if stage:
            job["stage"] = stage
        if progress is not None:
            job["progress"] = progress


def _update_download_progress(job_id, downloaded, total, progress=None):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["bytes_downloaded"] = downloaded
        job["bytes_total"] = total
        job["download_pct"] = round((downloaded / total) * 100, 1) if total else None
        if progress is not None:
            job["progress"] = progress


def _fail(job_id, message):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["status"] = "error"
        job["error"] = message
        job["log"].append(f"ERROR: {message}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/models")
def models():
    """List complete GGUF files downloaded into the local models directory."""
    installed = []
    for root, _, filenames in os.walk(MODELS_DIR):
        for filename in filenames:
            if not filename.lower().endswith(".gguf"):
                continue
            full_path = os.path.join(root, filename)
            relative_path = os.path.relpath(full_path, MODELS_DIR).replace(os.sep, "/")
            stat = os.stat(full_path)
            installed.append({
                "name": relative_path,
                "size": stat.st_size,
                "modified_at": stat.st_mtime,
            })
    installed.sort(key=lambda item: item["name"].lower())
    return jsonify({"models": installed})


def _resolve_model_path(model_name):
    """Resolve a client model name while preventing paths outside MODELS_DIR."""
    candidate = os.path.realpath(os.path.join(MODELS_DIR, model_name.replace("/", os.sep)))
    models_root = os.path.realpath(MODELS_DIR)
    if os.path.commonpath([candidate, models_root]) != models_root:
        return None
    if not candidate.lower().endswith(".gguf") or not os.path.isfile(candidate):
        return None
    return candidate


def _sanitize_ollama_name(name):
    """Normalize a user-entered name to Ollama's supported name characters."""
    name = re.sub(r"[^a-zA-Z0-9._:-]+", "-", name.strip()).strip("-")
    return name.lower()


def _load_model(model_path, settings=None):
    """Load one GGUF at a time, releasing the previous model before switching."""
    global LOADED_MODEL, LOADED_MODEL_PATH, LOADED_MODEL_CONFIG
    settings = settings or _parse_model_settings({})
    config = tuple(sorted(settings.items()))
    if LOADED_MODEL is not None and LOADED_MODEL_PATH == model_path and LOADED_MODEL_CONFIG == config:
        return LOADED_MODEL

    try:
        import llama_cpp
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is not installed. Run: pip install -r requirements.txt"
        ) from exc

    LOADED_MODEL = None
    LOADED_MODEL_PATH = None
    LOADED_MODEL_CONFIG = None
    gc.collect()

    llama_settings = dict(settings)
    split_mode = llama_settings.pop("split_mode")
    llama_settings["split_mode"] = {
        "none": llama_cpp.LLAMA_SPLIT_MODE_NONE,
        "layer": llama_cpp.LLAMA_SPLIT_MODE_LAYER,
        "row": llama_cpp.LLAMA_SPLIT_MODE_ROW,
    }[split_mode]
    llama_settings["n_threads"] = llama_settings["n_threads"] or None
    llama_settings["n_threads_batch"] = llama_settings["n_threads_batch"] or None
    llama_settings["verbose"] = os.environ.get("LLAMA_VERBOSE", "0").lower() in {"1", "true", "yes", "on"}
    llama_settings = {key: value for key, value in llama_settings.items() if value is not None}
    LOADED_MODEL = llama_cpp.Llama(model_path=model_path, **llama_settings)
    LOADED_MODEL_PATH = model_path
    LOADED_MODEL_CONFIG = config
    return LOADED_MODEL


@app.route("/api/ollama/create", methods=["POST"])
def create_ollama_model():
    """Create an Ollama model from a downloaded GGUF in a background job."""
    data = request.get_json(silent=True) or {}
    gguf_name = str(data.get("gguf") or "").strip()
    model_name = _sanitize_ollama_name(str(data.get("model_name") or ""))
    system_prompt = str(data.get("system_prompt") or "").strip()

    model_path = _resolve_model_path(gguf_name)
    if model_path is None:
        return jsonify({"error": f"GGUF model '{gguf_name}' was not found."}), 404
    if not model_name:
        return jsonify({"error": "A valid Ollama model name is required."}), 400
    if len(system_prompt) > 50000:
        return jsonify({"error": "System instructions are too long."}), 400
    try:
        ollama_options = _parse_ollama_options(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    job_id = str(uuid.uuid4())
    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "running",
            "stage": "queued",
            "progress": 0,
            "log": [],
            "error": None,
            "model_name": model_name,
        }

    thread = threading.Thread(
        target=_run_ollama_create_job,
        args=(job_id, model_path, model_name, system_prompt, ollama_options),
        daemon=True,
    )
    thread.start()
    return jsonify({"job_id": job_id, "model_name": model_name})


def _parse_ollama_options(data):
    """Validate supported Ollama Modelfile template and PARAMETER options."""
    numeric = {
        "temperature": (0.7, 0.0, 2.0),
        "top_k": (40, 0, 10000),
        "top_p": (0.9, 0.0, 1.0),
        "min_p": (0.0, 0.0, 1.0),
        "repeat_penalty": (1.1, 0.0, 2.0),
        "repeat_last_n": (-1, -1, 131072),
        "num_ctx": (4096, 1, 131072),
        "num_predict": (-1, -2, 131072),
        "seed": (0, -1, 2147483647),
    }
    options = {}
    for key, (default, minimum, maximum) in numeric.items():
        raw = data.get(key)
        if raw in (None, ""):
            continue
        try:
            value = float(raw) if isinstance(default, float) else int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be numeric") from exc
        if not minimum <= value <= maximum:
            raise ValueError(f"{key} must be between {minimum} and {maximum}")
        options[key] = value

    stop = data.get("stop", "")
    if isinstance(stop, str):
        stop = [line.strip() for line in stop.splitlines() if line.strip()]
    if not isinstance(stop, list) or any(not isinstance(item, str) for item in stop):
        raise ValueError("stop must be text or a list of strings")
    if len(stop) > 20 or any(len(item) > 200 for item in stop):
        raise ValueError("Use at most 20 stop sequences, each up to 200 characters")
    options["stop"] = stop

    for key in ("template", "license", "message"):
        value = str(data.get(key) or "").strip()
        if len(value) > (50000 if key != "message" else 10000):
            raise ValueError(f"{key} content is too long")
        if value:
            if key == "message":
                for line in value.splitlines():
                    role, separator, _content = line.strip().partition(" ")
                    if not separator or role.lower() not in {"system", "user", "assistant"}:
                        raise ValueError("Example messages must use 'system', 'user', or 'assistant' followed by text, one per line")
            options[key] = value

    return options


def _run_ollama_create_job(job_id, model_path, model_name, system_prompt, options):
    modelfile_path = None
    try:
        _log(job_id, "Checking for the Ollama CLI...", stage="checking", progress=5)
        if shutil.which("ollama") is None:
            _fail(job_id, "The Ollama CLI was not found on PATH. Install Ollama and restart this app.")
            return

        lines = [f'FROM "{model_path}"']
        if system_prompt:
            escaped = system_prompt.replace('"""', '\\"\\"\\"')
            lines.append(f'SYSTEM """{escaped}"""')
        for key in ("template", "license"):
            if options.get(key):
                value = options[key].replace('"""', '\\"\\"\\"')
                lines.append(f'{key.upper()} """{value}"""')
        for value in options.get("message", "").splitlines():
            if value.strip():
                role, _, content = value.strip().partition(" ")
                lines.append(f"MESSAGE {role.lower()} {content}")
        for key, value in options.items():
            if key in {"template", "license", "message", "stop"}:
                continue
            lines.append(f"PARAMETER {key} {str(value).lower() if isinstance(value, bool) else value}")
        for value in options.get("stop", []):
            escaped = value.replace('"""', '\\"\\"\\"')
            lines.append(f'PARAMETER stop """{escaped}"""')

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".Modelfile", prefix="hf2ollama-",
            encoding="utf-8", delete=False,
        ) as modelfile:
            modelfile.write("\n".join(lines) + "\n")
            modelfile_path = modelfile.name

        _log(job_id, "Generated a temporary Modelfile.", stage="modelfile", progress=20)
        _log(job_id, f"Creating Ollama model '{model_name}'...", stage="creating", progress=35)
        process = subprocess.Popen(
            ["ollama", "create", model_name, "-f", modelfile_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if process.stdout:
            for line in process.stdout:
                _log(job_id, line.rstrip())
        return_code = process.wait()
        if return_code != 0:
            _fail(job_id, f"ollama create exited with code {return_code}.")
            return

        _log(job_id, f"Ollama model '{model_name}' is ready.", stage="done", progress=100)
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "success"
    except Exception as exc:
        _fail(job_id, str(exc))
    finally:
        if modelfile_path:
            try:
                os.unlink(modelfile_path)
            except OSError:
                pass


@app.route("/api/chat", methods=["POST"])
def chat():
    """Run a conversation directly against a downloaded GGUF model."""
    data = request.get_json(silent=True) or {}
    model = str(data.get("model") or "").strip()
    raw_messages = data.get("messages")

    if not model:
        return jsonify({"error": "model is required"}), 400
    if not isinstance(raw_messages, list) or not raw_messages:
        return jsonify({"error": "messages must be a non-empty list"}), 400
    if len(raw_messages) > 100:
        return jsonify({"error": "conversation is too long (maximum 100 messages)"}), 400

    messages = []
    for item in raw_messages:
        if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
            return jsonify({"error": "each message needs a valid role and content"}), 400
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            return jsonify({"error": "message content cannot be empty"}), 400
        messages.append({"role": item["role"], "content": content[:50000]})

    model_path = _resolve_model_path(model)
    if model_path is None:
        return jsonify({"error": f"GGUF model '{model}' was not found."}), 404

    try:
        model_settings = _parse_model_settings(data)
        sampling_options = _parse_sampling_options(data)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        with MODEL_LOCK:
            llm = _load_model(model_path, settings=model_settings)
            payload = llm.create_chat_completion(
                messages=messages,
                **sampling_options,
            )
        choices = payload.get("choices") or []
        reply = (choices[0].get("message") or {}).get("content") if choices else None
        if not reply:
            return jsonify({"error": "The model returned an empty response."}), 502
        return jsonify({
            "message": {"role": "assistant", "content": reply},
            "model": model,
            "done_reason": choices[0].get("finish_reason"),
            "usage": payload.get("usage"),
        })
    except (RuntimeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 500
    except Exception as exc:
        return jsonify({"error": f"Model inference failed: {exc}"}), 500


@app.route("/v1/models", methods=["GET"])
def openai_models():
    """OpenAI-compatible list of GGUF models available to this server."""
    data = []
    for item in models().json["models"]:
        data.append({
            "id": item["name"],
            "object": "model",
            "created": int(item["modified_at"]),
            "owned_by": "hf2ollama",
        })
    return jsonify({"object": "list", "data": data})


def _openai_chat_options(data):
    """Validate request fields and return model, prompt, and inference options."""
    model_name = str(data.get("model") or "").strip()
    if not model_name:
        raise ValueError("model is required")
    model_path = _resolve_model_path(model_name)
    if model_path is None:
        raise FileNotFoundError(f"GGUF model '{model_name}' was not found")

    raw_messages = data.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages or len(raw_messages) > 100:
        raise ValueError("messages must be a non-empty list of at most 100 messages")
    messages = []
    for item in raw_messages:
        if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
            raise ValueError("each message needs a valid role and content")
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content must be a non-empty string")
        messages.append({"role": item["role"], "content": content[:50000]})

    model_settings = _parse_model_settings(data)
    sampling_options = _parse_sampling_options(data)
    return model_name, model_path, messages, model_settings, sampling_options, bool(data.get("stream", False))


@app.route("/v1/chat/completions", methods=["POST"])
def openai_chat_completions():
    """OpenAI-compatible chat completions endpoint for local integrations."""
    data = request.get_json(silent=True) or {}
    try:
        model_name, model_path, messages, model_settings, options, stream = _openai_chat_options(data)
    except FileNotFoundError as exc:
        return _api_error(str(exc), 404)
    except ValueError as exc:
        return _api_error(str(exc), 400)

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(datetime.now(timezone.utc).timestamp())

    if stream:
        def generate():
            try:
                with MODEL_LOCK:
                    llm = _load_model(model_path, settings=model_settings)
                    for chunk in llm.create_chat_completion(messages=messages, stream=True, **options):
                        chunk["id"] = completion_id
                        chunk["created"] = created
                        chunk["model"] = model_name
                        yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                error = {"error": {"message": str(exc), "type": "server_error"}}
                yield f"data: {json.dumps(error)}\n\n"

        return app.response_class(generate(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    try:
        with MODEL_LOCK:
            llm = _load_model(model_path, settings=model_settings)
            completion = llm.create_chat_completion(messages=messages, **options)
        completion.update({"id": completion_id, "created": created, "model": model_name, "object": "chat.completion"})
        return jsonify(completion)
    except Exception as exc:
        return _api_error(f"Model inference failed: {exc}", 500)


@app.route("/api/list-files", methods=["POST"])
def list_files():
    """List candidate GGUF files in a Hugging Face repo."""
    data = request.get_json(force=True)
    repo_id = (data.get("repo_id") or "").strip()
    if not repo_id:
        return jsonify({"error": "repo_id is required"}), 400

    try:
        info = hf_api.model_info(repo_id, files_metadata=True)
    except HfHubHTTPError as e:
        return jsonify({"error": f"Could not find repo '{repo_id}': {e}"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    gguf_files = []
    for sibling in info.siblings:
        if sibling.rfilename.lower().endswith(".gguf"):
            size = getattr(sibling, "size", None)
            gguf_files.append({
                "filename": sibling.rfilename,
                "size_mb": round(size / (1024 * 1024), 1) if size else None,
            })

    gguf_files.sort(key=lambda f: f["filename"])

    return jsonify({
        "repo_id": repo_id,
        "gguf_files": gguf_files,
        "has_gguf": len(gguf_files) > 0,
    })


@app.route("/api/pull", methods=["POST"])
def pull():
    """Kick off a background job that downloads a GGUF from Hugging Face."""
    data = request.get_json(force=True)
    repo_id = (data.get("repo_id") or "").strip()
    filename = (data.get("filename") or "").strip()
    if not repo_id or not filename:
        return jsonify({"error": "repo_id and filename are required"}), 400

    job_id = str(uuid.uuid4())
    with JOBS_LOCK:
        DOWNLOAD_CANCELS[job_id] = threading.Event()
        JOBS[job_id] = {
            "status": "running",
            "stage": "queued",
            "progress": 0,
            "log": [],
            "error": None,
            "bytes_downloaded": 0,
            "bytes_total": None,
            "download_pct": None,
        }

    thread = threading.Thread(
        target=_run_pull_job,
        args=(job_id, repo_id, filename),
        daemon=True,
    )
    thread.start()

    return jsonify({"job_id": job_id})


@app.route("/api/pull/<job_id>/cancel", methods=["POST"])
def cancel_pull(job_id):
    """Request cancellation of an active GGUF download."""
    response = None
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "unknown job_id"}), 404
        if job["status"] != "running" or job.get("stage") not in {"queued", "downloading", "canceling"}:
            return jsonify({"error": "download is no longer active"}), 409

        cancel_event = DOWNLOAD_CANCELS.get(job_id)
        if cancel_event is None:
            return jsonify({"error": "download cannot be canceled"}), 409
        cancel_event.set()
        job["stage"] = "canceling"
        response = DOWNLOAD_RESPONSES.get(job_id)

    # Closing the active stream helps interrupt a read that's waiting for more data.
    if response is not None:
        response.close()
    return jsonify({"job_id": job_id, "status": "canceling"})


class DownloadCancelled(Exception):
    """Raised inside the worker after a download cancellation request."""


def _raise_if_download_cancelled(job_id):
    event = DOWNLOAD_CANCELS.get(job_id)
    if event is not None and event.is_set():
        raise DownloadCancelled()


def _download_with_progress(job_id, repo_id, filename):
    """Stream a file from the HF Hub to MODELS_DIR, updating job progress
    as bytes arrive. Returns the local file path."""
    url = hf_hub_url(repo_id=repo_id, filename=filename)
    token = os.environ.get("HF_TOKEN")
    headers = build_hf_headers(token=token)

    dest_path = os.path.join(MODELS_DIR, os.path.basename(filename))
    os.makedirs(os.path.dirname(dest_path) or MODELS_DIR, exist_ok=True)
    tmp_path = dest_path + ".part"

    try:
        _raise_if_download_cancelled(job_id)
        with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=(10, 30)) as resp:
            with JOBS_LOCK:
                DOWNLOAD_RESPONSES[job_id] = resp
            _raise_if_download_cancelled(job_id)
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length") or 0) or None
            downloaded = 0
            last_update = 0.0
            chunk_size = 1024 * 1024  # Check for cancellation at least every MB.

            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    _raise_if_download_cancelled(job_id)
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    if now - last_update > 0.3 or (total and downloaded >= total):
                        overall = 15 + (downloaded / total) * 45 if total else 15
                        _update_download_progress(job_id, downloaded, total, progress=round(overall, 1))
                        last_update = now

            _raise_if_download_cancelled(job_id)
        os.replace(tmp_path, dest_path)
        return dest_path
    except Exception:
        _raise_if_download_cancelled(job_id)
        raise
    finally:
        with JOBS_LOCK:
            DOWNLOAD_RESPONSES.pop(job_id, None)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _run_pull_job(job_id, repo_id, filename):
    try:
        # Download the GGUF file from Hugging Face, streaming so we can
        #    report real byte-level progress back to the UI.
        _log(job_id, f"Downloading {filename} from {repo_id}...", stage="downloading", progress=5)
        local_path = _download_with_progress(job_id, repo_id, filename)
        size_mb = os.path.getsize(local_path) / (1024 * 1024)
        _log(job_id, f"Downloaded {size_mb:.1f} MB to {local_path}", stage="done", progress=100)
        _log(job_id, "The GGUF model is ready in the Chat tab.")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "success"

    except DownloadCancelled:
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "canceled"
            job["stage"] = "canceled"
            job["error"] = None
            job["log"].append("Download canceled. Partial file removed.")
    except HfHubHTTPError as e:
        _fail(job_id, f"Hugging Face download failed: {e}")
    except Exception as e:
        try:
            _raise_if_download_cancelled(job_id)
        except DownloadCancelled:
            with JOBS_LOCK:
                job = JOBS[job_id]
                job["status"] = "canceled"
                job["stage"] = "canceled"
                job["error"] = None
                job["log"].append("Download canceled. Partial file removed.")
        else:
            _fail(job_id, str(e))
    finally:
        with JOBS_LOCK:
            DOWNLOAD_CANCELS.pop(job_id, None)


@app.route("/api/status/<job_id>")
def status(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return jsonify({"error": "unknown job_id"}), 404
        return jsonify(job)


if __name__ == "__main__":
    host = os.environ.get("HF2OLLAMA_HOST", "127.0.0.1")
    port = _env_int("HF2OLLAMA_PORT", 5050)
    debug = os.environ.get("HF2OLLAMA_DEBUG", "0").lower() in {"1", "true", "yes", "on"}
    app.run(host=host, port=port, debug=debug)
