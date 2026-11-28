"""Detached owner of one training/validation process and its terminal receipt."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from contextlib import nullcontext

from openrse.runtime.jobs import _save, _terminate
from openrse.runtime.jobs import lease, device_path


def supervise(path, token):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("owner_token") != token or receipt["status"] != "starting":
        raise ValueError("Supervisor identity mismatch")
    with lease(path.parent / (token + ".lock")):
        receipt.update(supervisor_pid=os.getpid(), heartbeat=time.time())
        (path.parent / "command.log").touch(exist_ok=True)
        child = None
        try:
            resource = receipt.get("device")
            with lease(device_path("job:" + resource)) if resource else nullcontext():
                with (path.parent / "command.log").open("wb") as log:
                    child = subprocess.Popen(
                        receipt["argv"],
                        cwd=receipt["cwd"],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=os.name == "posix",
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    receipt.update(status="running", pid=child.pid)
                    _save(path, receipt)
                    while child.poll() is None:
                        if any(Path(p).exists() for p in receipt.get("cancel_paths", [receipt["cancel_path"]])):
                            receipt["status"] = "interrupted"
                            _terminate(child)
                            break
                        if time.time() >= receipt["started_at"] + receipt["timeout_seconds"]:
                            receipt["status"] = "timed_out"
                            _terminate(child)
                            break
                        if time.time() - receipt["heartbeat"] >= 1:
                            receipt["heartbeat"] = time.time()
                            _save(path, receipt)
                        time.sleep(0.15)
                    if receipt["status"] == "running":
                        receipt["status"] = "success" if child.returncode == 0 else "failed"
                    receipt["returncode"] = child.returncode
        except BaseException as exc:
            if child is not None:
                _terminate(child)
            receipt.update(status="failed", returncode=-1, error_type=type(exc).__name__)
        finally:
            receipt.update(
                finished_at=time.time(), elapsed_seconds=time.time() - receipt["started_at"]
            )
            _save(path, receipt)


if __name__ == "__main__":
    supervise(Path(sys.argv[1]), sys.argv[2])
