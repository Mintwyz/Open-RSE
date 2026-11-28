"""The researcher's self-test uses the actual observer environment and input packet."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from openrse.execution import check_runner


@pytest.mark.parametrize("wrapped", ["batch", "repair"])
def test_self_test_unwraps_real_packet_and_filters_environment(tmp_path, monkeypatch, wrapped):
    monkeypatch.setenv("OPENRSE_API_KEY", "test-secret-must-not-reach-observer")
    monkeypatch.setenv("OPENRSE_INPUT", "protected-task-data")
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "AMD64")
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "fixture.py").write_text("value = 17\n", encoding="utf-8")
    script = tmp_path / "check.py"
    script.write_text("""import json, os, runpy, sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
value=runpy.run_path(str(Path(p['shared_directory'])/'fixture.py'))['value']
assert p['observation']['name']=='real-check' and value==17
assert os.environ['PROCESSOR_ARCHITECTURE']=='AMD64'
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert 'OPENRSE_API_KEY' not in os.environ and 'OPENRSE_INPUT' not in os.environ
print(json.dumps({'passed':True,'summary':'Real packet executed','observations':{'value':value}}))
""", encoding="utf-8")
    packet = {"observation": {"name": "real-check"}, "shared_directory": "wrong-old-path"}
    payload = ({"inputs": {"real-check": packet}, "input": packet} if wrapped == "batch"
               else {"input": packet, "prior_checks": []})
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", "-B", check_runner.__file__, "--check", str(script),
        str(path), "--name", "real-check", "--shared-directory", str(shared)],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["observations"] == {"value": 17}


def test_self_test_preserves_checker_error_and_exit_code(tmp_path):
    script = tmp_path / "broken.py"
    script.write_text("import sys\nprint('actual error', file=sys.stderr)\nraise SystemExit(7)\n", encoding="utf-8")
    packet = tmp_path / "input.json"
    packet.write_text('{"observation": {}}', encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", "-B", check_runner.__file__, "--check", str(script), str(packet)],
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 7 and "actual error" in result.stderr


def test_delegated_budget_keeps_persistent_partition_identity():
    from openrse.contracts import AgentTaskResult
    from openrse.runtime.budget import BudgetExceeded
    from openrse.runtime.submission import DelegatedBudgetExceeded
    original = BudgetExceeded("Checker quota exhausted", scope="sub_budget", budget_key="checker:probe:intent")
    wrapped = DelegatedBudgetExceeded(original, AgentTaskResult(task_id="checker", status="failed"))
    assert (wrapped.scope, wrapped.budget_key) == (original.scope, original.budget_key)
