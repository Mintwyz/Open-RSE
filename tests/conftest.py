"""Tests must never discover a developer's persistent provider credentials."""

import pytest
import os
import shutil
from pathlib import Path


@pytest.fixture(autouse=True)
def isolated_credentials_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENRSE_CREDENTIALS_FILE", str(tmp_path / "test-credentials.json"))


@pytest.fixture
def native_bash():
    """Find native Git Bash without assuming a contributor's installation drive."""
    if os.name == "posix":
        candidates = [shutil.which("bash")]
    else:
        git = shutil.which("git")
        candidates = [os.environ.get("OPENRSE_BASH")]
        if git:
            candidates.append(str(Path(git).resolve().parent.parent / "bin/bash.exe"))
        candidates.append(str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and "system32" not in {p.lower() for p in Path(candidate).parts}:
            return str(candidate)
    pytest.skip("Native Bash unavailable on this host")
