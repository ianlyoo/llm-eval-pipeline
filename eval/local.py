"""Run a single, bounded llama.cpp server for one phase."""

import contextlib
import socket
import subprocess
import time

import httpx

from eval.dataset import acquire

MINILM = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
SMALL = "Qwen3.5-0.8B-Q4_K_M.gguf"
MEDIUM = "Qwen3.5-2B-Q4_K_M.gguf"
JUDGE = "gemma-3-4b-it-Q4_K_M.gguf"
LARGE = "Qwen3.5-4B-Q4_K_M.gguf"
CROSS = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a/"
MODELS = {
    "rerank.onnx": (
        CROSS + "onnx/model.onnx",
        "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
    ),
    "rerank.json": (
        CROSS + "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    LARGE: (
        "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/"
        + LARGE,
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    ),
    "model.onnx": (
        MINILM + "onnx/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
    "tokenizer.json": (
        MINILM + "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    SMALL: (
        "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/"
        + SMALL,
        "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
    ),
    MEDIUM: (
        "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/"
        + MEDIUM,
        "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    ),
    JUDGE: (
        "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/5a3566e716d80f709ed7b79817eaf7733d2a1fce/"
        + JUDGE,
        "04a43a22e8d2003deda5acc262f68ec1005fa76c735a9962a8c77042a74a7d19",
    ),
}


def weights(folder, name):
    folder.mkdir(exist_ok=True, parents=True)
    url, digest = MODELS[name]
    return acquire(folder, name, dict(url=url, sha256=digest))


@contextlib.contextmanager
def server(model, seed=42):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        "llama-server",
        "-m",
        str(model),
        "--port",
        str(port),
        "-c",
        "2048",
        "-np",
        "1",
        "--no-webui",
        "--cache-ram",
        "0",
        "--reasoning",
        "off",
        "--no-context-shift",
    ]
    with (
        subprocess.Popen(cmd) as proc,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120, trust_env=False) as client,
    ):
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                with contextlib.suppress(httpx.ConnectError):
                    if client.get("/health").status_code == 200:
                        break
                time.sleep(0.1)
            else:
                raise RuntimeError("llama-server did not start")

            def complete(prompt, *, binary):
                payload = dict(
                    messages=[dict(role="user", content=prompt)],
                    temperature=0,
                    seed=seed,
                    max_tokens=8 if binary else 48,
                    cache_prompt=False,
                )
                if binary:
                    payload["grammar"] = 'root ::= "YES" | "NO"'
                response = client.post("/v1/chat/completions", json=payload)
                if response.is_error:
                    raise ValueError(response.text)
                value = response.json()["choices"][0]["message"]["content"]
                if not value.strip():
                    raise ValueError("Model returned no text")
                return value

            yield complete
        finally:
            proc.terminate()
