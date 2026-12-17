"""
Shared external LLM server management utilities (`llama-server.exe` / Gemma-4-E4B-it).
Provides portable path defaults with environment variable overrides:
  - LLAMA_SERVER_BIN
  - LLAMA_MODEL_PATH
  - LLAMA_SERVER_PORT
  - VOXEL_BABY_OUT_DIR
"""
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request

_DEFAULT_RESULTS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
)

LLAMA_SERVER = os.environ.get("LLAMA_SERVER_BIN", r"D:\llama.cpp\llama-server.exe")
MODEL_PATH = os.environ.get(
    "LLAMA_MODEL_PATH",
    r"D:\models\gemma-4-e4b\gemma-4-E4B-it-Q4_K_M.gguf",
)
PORT = int(os.environ.get("LLAMA_SERVER_PORT", "18089"))
BASE_URL = f"http://127.0.0.1:{PORT}"
OUT_DIR = os.environ.get("VOXEL_BABY_OUT_DIR", _DEFAULT_RESULTS_DIR)


class LlamaServerManager:
    """Manages the local llama-server.exe subprocess for non-overlapping GPU phases."""

    def __init__(self, port=PORT):
        self.port = int(port)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def start(self, timeout=90):
        cmd = [
            LLAMA_SERVER,
            "-m",
            MODEL_PATH,
            "--port",
            str(self.port),
            "-ngl",
            "99",
            "-c",
            "2048",
            "--log-disable",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        data = json.loads(r.read().decode("utf-8"))
                        if data.get("status") == "ok":
                            print(
                                f"  [LLM] Gemma-4-E4B-it server ready in {time.time()-t0:.1f}s",
                                flush=True,
                            )
                            return True
            except Exception:
                pass
            time.sleep(1.0)
        raise RuntimeError("llama-server failed to become healthy within timeout")

    def chat(self, system_prompt, user_prompt, max_tokens=1024, temperature=0.75):
        payload = json.dumps(
            {
                "model": "gemma-4-e4b",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_tokens": max(max_tokens, 512),
                "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            txt = re.sub(r"<thought>.*?</thought>", "", txt, flags=re.DOTALL).strip()
            return txt

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=8)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
            time.sleep(1.5)
            print("  [LLM] Gemma-4-E4B-it server stopped (VRAM freed).", flush=True)
