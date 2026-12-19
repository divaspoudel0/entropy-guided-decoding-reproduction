import base64
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

import requests

CREDENTIALS_PATH = Path.home() / ".config" / "molab-repro" / "credentials.json"
EXCLUDED_PARTS = {
    ".git",
    ".orx",
    ".openresearch",
    ".opencode",
    "artifacts",
    "outputs",
    "results",
    "__pycache__",
    ".venv",
    "node_modules",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pdf", ".png", ".jpg", ".jpeg", ".gz"}


def load_credentials():
    path = Path(os.environ.get("MOLAB_CREDENTIALS", CREDENTIALS_PATH))
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["url"].rstrip("/"), data["token"], data["notebook"]


class MolabClient:
    def __init__(self, base_url, token, notebook_id):
        self.base_url = base_url
        self.token = token
        self.notebook_id = notebook_id
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0"})
        self.stable_session_id = None
        self._discover_session()

    def _auth_headers(self):
        return {"Authorization": f"Bearer {self.token}"}

    def _discover_session(self):
        last_error = None
        for attempt in range(720):
            try:
                response = self.session.get(
                    f"{self.base_url}/api/sessions",
                    headers=self._auth_headers(),
                    timeout=30,
                )
                response.raise_for_status()
                sessions = response.json()
                for routing_id, info in sessions.items():
                    if info.get("notebook_id") == self.notebook_id:
                        self.stable_session_id = info["session_id"]
                        return routing_id
                raise RuntimeError(f"Notebook {self.notebook_id} not found")
            except RuntimeError:
                raise
            except Exception as error:
                last_error = error
                time.sleep(min(30, 2**attempt))
        raise RuntimeError(f"session discovery failed after retries: {last_error}")

    def execute(self, code, timeout=120):
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Marimo-Stable-Session-Id": self.stable_session_id,
            "Marimo-Client": "molab-repro-runner",
        }
        response = self.session.post(
            f"{self.base_url}/api/kernel/execute",
            json={"code": code},
            headers=headers,
            stream=True,
            timeout=(15, timeout),
        )
        if response.status_code == 404:
            self._discover_session()
            return self.execute(code, timeout=timeout)
        response.raise_for_status()
        event = None
        data = []
        stdout = []
        stderr = []
        done_payload = None
        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                line = raw_line or ""
                if not line:
                    if data:
                        payload = "\n".join(data)
                        if event == "stdout":
                            stdout.append(json.loads(payload)["data"])
                        elif event == "stderr":
                            stderr.append(json.loads(payload)["data"])
                        elif event == "done":
                            done_payload = json.loads(payload)
                            break
                    event = None
                    data = []
                    continue
                if line.startswith(":"):
                    continue
                field, separator, value = line.partition(":")
                if separator and value.startswith(" "):
                    value = value[1:]
                if field == "event":
                    event = value
                elif field == "data":
                    data.append(value)
        finally:
            response.close()
        if done_payload is None:
            raise RuntimeError("Remote execution ended without a done event")
        output = done_payload.get("output")
        if isinstance(output, dict) and output.get("data"):
            stdout.append(str(output["data"]))
        success = bool(done_payload.get("success"))
        return "".join(stdout), "".join(stderr), success


def build_snapshot_archive(root):
    buffer = io.BytesIO()
    root = Path(root).resolve()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if any(part in EXCLUDED_PARTS or part.startswith(".") for part in relative.parts):
                continue
            if not path.is_file():
                continue
            if path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            archive.add(path, arcname=str(relative))
    return buffer.getvalue()


def build_start_code(run_key, archive_b64, hf_token=None):
    root = f"/marimo/work/orx_runs/{run_key}"
    token_line = f"os.environ[\"HF_TOKEN\"] = {hf_token!r}\n" if hf_token else ""
    return f"""
import base64
import os
import shlex
import subprocess
import sys
import tarfile

{token_line}root = {root!r}
os.makedirs(root, exist_ok=True)
archive_path = os.path.join(root, "snapshot.tar.gz")
with open(archive_path, "wb") as handle:
    handle.write(base64.b64decode({archive_b64!r}))
with tarfile.open(archive_path, "r:gz") as archive:
    archive.extractall(root)
command = (
    f"{{shlex.quote(sys.executable)}} -u run_experiment.py "
    f"> run.log 2>&1; echo $? > exit_code"
)
process = subprocess.Popen(
    ["bash", "-c", command],
    cwd=root,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
with open(os.path.join(root, "pid.txt"), "w") as handle:
    handle.write(str(process.pid))
print("STARTED", process.pid)
"""


def build_poll_code(run_key, offset, wait_seconds=3.0):
    root = f"/marimo/work/orx_runs/{run_key}"
    return f"""
import base64
import json
import os
import time

root = {root!r}
offset = {offset}
wait_seconds = {wait_seconds}
log_path = os.path.join(root, "run.log")
exit_path = os.path.join(root, "exit_code")
deadline = time.time() + wait_seconds
while True:
    size = os.path.getsize(log_path) if os.path.exists(log_path) else 0
    if size > offset or os.path.exists(exit_path) or time.time() >= deadline:
        break
    time.sleep(0.2)
chunk = b""
if os.path.exists(log_path):
    with open(log_path, "rb") as handle:
        handle.seek(offset)
        chunk = handle.read(200000)
done = os.path.exists(exit_path)
exit_code = None
if done:
    with open(exit_path, "r") as handle:
        exit_code = int(handle.read().strip())
payload = {{
    "chunk": base64.b64encode(chunk).decode(),
    "done": done,
    "exit": exit_code,
}}
print("@@POLL@@" + json.dumps(payload))
"""


def build_fetch_code(run_key):
    root = f"/marimo/work/orx_runs/{run_key}"
    return f"""
import base64
import io
import os
import tarfile

root = {root!r}
outputs = os.path.join(root, "outputs")
buffer = io.BytesIO()
with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
    if os.path.isdir(outputs):
        for current, _, files in os.walk(outputs):
            for name in sorted(files):
                path = os.path.join(current, name)
                if os.path.getsize(path) > 25_000_000:
                    continue
                relative = os.path.relpath(path, root)
                archive.add(path, arcname=relative)
print("@@FETCH@@" + base64.b64encode(buffer.getvalue()).decode())
"""


def parse_poll_marker(stdout):
    marker = "@@POLL@@"
    lines = [line for line in stdout.splitlines() if line.startswith(marker)]
    if not lines:
        raise RuntimeError(f"Missing poll marker in remote output: {stdout[:500]}")
    return json.loads(lines[-1][len(marker):])


def parse_fetch_marker(stdout):
    marker = "@@FETCH@@"
    lines = [line for line in stdout.splitlines() if line.startswith(marker)]
    if not lines:
        return b""
    return base64.b64decode(lines[-1][len(marker):])


def execute_with_retries(client, code, timeout=120, attempts=720):
    last_error = None
    for attempt in range(attempts):
        try:
            return client.execute(code, timeout=timeout)
        except Exception as error:
            last_error = error
            delay = min(30, 2 ** attempt)
            print(
                f"[molab] transient error ({type(error).__name__}: {error}); "
                f"retrying in {delay}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"remote execution failed after {attempts} attempts: {last_error}")


def write_fetched_outputs(payload):
    if not payload:
        return []
    root = Path.cwd().resolve()
    written = []
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts:
                continue
            destination = (root / relative).resolve()
            if root not in destination.parents:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                continue
            destination.write_bytes(source.read())
            written.append(str(relative))
    return sorted(written)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    root = Path.cwd()
    base_url, token, notebook_id = load_credentials()
    run_key = os.environ.get("MOLAB_RUN_KEY") or os.environ.get("ORX_RUN_ID")
    if not run_key:
        run_key = f"run-{int(time.time())}-{os.getpid()}"
    run_key = "".join(ch for ch in run_key if ch.isalnum() or ch in "-_.")
    client = MolabClient(base_url, token, notebook_id)
    archive = build_snapshot_archive(root)
    archive_b64 = base64.b64encode(archive).decode()
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    stdout, stderr, success = client.execute(
        build_start_code(run_key, archive_b64, hf_token), timeout=180
    )
    if not success:
        sys.stderr.write(stdout)
        sys.stderr.write(stderr)
        return 2
    if stderr:
        sys.stderr.write(stderr)
    print(f"[molab] started run {run_key} archive_bytes={len(archive)}", flush=True)
    offset = 0
    while True:
        stdout, stderr, success = execute_with_retries(
            client, build_poll_code(run_key, offset, 3.0), timeout=120
        )
        if not success:
            sys.stderr.write(stdout)
            sys.stderr.write(stderr)
            return 3
        payload = parse_poll_marker(stdout)
        chunk = base64.b64decode(payload["chunk"])
        if chunk:
            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
            sys.stdout.flush()
            offset += len(chunk)
        if payload["done"]:
            exit_code = payload["exit"] if payload["exit"] is not None else 1
            fetch_stdout, fetch_stderr, fetch_success = execute_with_retries(
                client, build_fetch_code(run_key), timeout=120
            )
            if fetch_success:
                written = write_fetched_outputs(parse_fetch_marker(fetch_stdout))
                if written:
                    print(f"[molab] fetched {len(written)} files: {', '.join(written)}", flush=True)
            print(f"[molab] run {run_key} finished exit_code={exit_code}", flush=True)
            return exit_code
        time.sleep(0.2)


if __name__ == "__main__":
    sys.exit(main())
