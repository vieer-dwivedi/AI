#!/usr/bin/env python3
"""
One command to run everything:   python run.py

 - loads .env (creates MCP_SECRET automatically on first run)
 - starts the MCP server on 127.0.0.1:PORT
 - prints the local URL to use in your MCP client
"""
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()
ENV_FILE = HERE / ".env"


def load_env() -> None:
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if k.strip() and v != "":
            os.environ.setdefault(k.strip(), v)


def save_env_var(key: str, value: str) -> None:
    with open(ENV_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n{key}={value}\n")


def die(msg: str) -> None:
    print(f"\n[error] {msg}\n")
    sys.exit(1)


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for_port(port: int, timeout: float = 20) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if port_open(port):
            return True
        time.sleep(0.3)
    return False


def codespace_public_url(port: int):
    """If running in GitHub Codespaces, make the port public and return its URL (else None)."""
    name = os.environ.get("CODESPACE_NAME")
    if not name:
        return None
    domain = os.environ.get("GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN", "app.github.dev")
    url = f"https://{name}-{port}.{domain}"

    if shutil.which("gh"):
        for attempt in range(5):  # the forwarded port can take a moment to register
            r = subprocess.run(
                ["gh", "codespace", "ports", "visibility", f"{port}:public", "-c", name],
                capture_output=True, text=True)
            if r.returncode == 0:
                print(f"[codespace] Port {port} set to public.")
                return url
            time.sleep(2)
        print(f"[codespace] Could not set port public automatically:\n{r.stderr.strip()}")
    else:
        print("[codespace] `gh` CLI not found.")
    print(f"[codespace] Set it manually: Ports tab -> right-click {port} -> Port Visibility -> Public")
    return url


def main() -> None:
    load_env()

    root = os.environ.get("MCP_ROOT", "").strip()
    if not root:
        die("Set MCP_ROOT in .env (the folder Claude is allowed to read/write). See .env.example.")
    if not Path(root).expanduser().is_dir():
        die(f"MCP_ROOT is not a directory: {root}")

    if not os.environ.get("MCP_SECRET"):
        s = secrets.token_urlsafe(32)
        save_env_var("MCP_SECRET", s)
        os.environ["MCP_SECRET"] = s
        print("[setup] Generated MCP_SECRET and saved it to .env")

    port = int(os.environ.get("MCP_PORT", "8787"))

    if port_open(port):
        die(f"Port {port} is already in use. Change MCP_PORT in .env or stop the other process.")

    server_cmd = [sys.executable, "-m", "uvicorn", "server:app", "--host", "127.0.0.1",
                  "--port", str(port), "--log-level", "warning"]

    def start() -> subprocess.Popen:
        return subprocess.Popen(server_cmd, cwd=HERE, env=os.environ.copy())

    proc = start()
    if not wait_for_port(port):
        proc.terminate()
        die("Server did not start. Run `pip install -r requirements.txt` and check the output above.")

    secret = os.environ["MCP_SECRET"]
    public = codespace_public_url(port)
    base = public or f"http://127.0.0.1:{port}"
    exec_disabled = (os.environ.get("MCP_ENABLE_EXEC", "1").lower() in ("0", "false", "no")
                     or os.environ.get("MCP_READ_ONLY", "0").lower() in ("1", "true", "yes"))
    print("\n" + "=" * 70)
    print(f" MCP server is running ({'public via Codespaces' if public else 'local only'})")
    print(f" Root folder  : {root}")
    print(f" Read-only    : {os.environ.get('MCP_READ_ONLY', '0')}")
    print(f" Run commands : {'DISABLED' if exec_disabled else 'enabled (bash on this machine)'}")
    print("\n MCP URL:\n")
    print(f"   {base}/{secret}/mcp\n")
    print(" Keep this URL private: anyone who has it can use the file tools.")
    print(" Press Ctrl+C to stop.")
    print("=" * 70 + "\n")

    try:
        while True:
            time.sleep(2)
            if proc.poll() is not None:
                print(f"[warn] server exited (code {proc.returncode}); restarting in 3s...")
                time.sleep(3)
                proc = start()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()