"""Run untrusted generated programs: one subprocess per program, own temp dir, timeout.

On Linux (Kaggle) the child also gets address-space / CPU-time limits via `resource`. On Windows
those limits are unavailable; the timeout still applies (used only for local sanity checks).
This is NOT a security sandbox: only run model outputs on a disposable machine (e.g. Kaggle).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

MEM_LIMIT_BYTES = 4 * 1024**3


def _limits(timeout: float):
    def apply():
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))
        cpu = int(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        os.setsid()
    return apply if sys.platform.startswith("linux") else None


def run(program: str, timeout: float = 10.0) -> dict:
    """Execute `program` with a fresh isolated interpreter. Returns {passed, result}."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}
        if sys.platform == "win32":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        try:
            p = subprocess.run([sys.executable, "-I", path], cwd=d, env=env, timeout=timeout,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, preexec_fn=_limits(timeout))
        except subprocess.TimeoutExpired:
            return {"passed": False, "result": "timeout"}
        if p.returncode == 0:
            return {"passed": True, "result": "passed"}
        err = p.stderr.decode("utf-8", "replace").strip().splitlines()
        return {"passed": False, "result": err[-1][:300] if err else f"exit {p.returncode}"}


def run_many(programs: list[str], timeout: float = 10.0, workers: int | None = None) -> list[dict]:
    workers = workers or min(16, (os.cpu_count() or 2))
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda prog: run(prog, timeout), programs))
