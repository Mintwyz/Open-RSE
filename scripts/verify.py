"""Run offline method and task regression; launch real research with openrse run."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from uuid import uuid4
import xml.etree.ElementTree as ET

from openrse.tasks.autorse.specs import DATASETS
from openrse.workflow import write_json

ROOT = Path(__file__).resolve().parents[1]


def verification_profile(task):
    return import_module(f"openrse.tasks.{task}.verification")


def offline(folder, task):
    import subprocess
    from openrse.methods import build_registry
    from openrse.tasks.acceptance import task_plan

    catalog = {
        m["method_id"]
        for m in build_registry().catalog()
        if m["kind"] == "atomic" and m["method_id"] not in {"decoding_plan", "default"}
    }
    selected = {name: task_plan(name) for name in (DATASETS if task is None else (task,))}
    assigned = [method for plan in selected.values() for method in plan["assigned_methods"]]
    if task is None and (set(assigned) != catalog or len(assigned) != len(catalog)):
        raise ValueError("Each workflow example needs one behavioral verification assignment")
    if set(assigned) - catalog:
        raise ValueError(f"Unknown verification method for {task}")
    instances = []
    task_checks = []
    for name, plan in selected.items():
        for method, selector in plan["offline_cases"].items():
            if not selector:
                raise ValueError(f"Missing offline test for {name}/{method}")
            module, case = selector.split(":")
            node = f"tests/test_{module}.py::test_{case}"
            instances.append(dict(task=name, method=method, case=case, node=node))
        for node in verification_profile(name).PROTOCOL_TESTS:
            task_checks.append(dict(task=name, check="protocol", node=node))
        node = f"tests/test_autorse_preparation.py::test_prepare_and_reopen_task[{name}]"
        task_checks.append(dict(task=name, check="preparation", node=node))
    rows = instances + task_checks
    nodes = sorted({row["node"] for row in rows})
    if any("::" not in node for node in nodes):
        raise ValueError("Verification profiles must name each required pytest case explicitly")

    xml = folder / "pytest.xml"
    xml.unlink(missing_ok=True)
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "--basetemp",
            str(folder / "tmp"),
            "--junitxml",
            str(xml),
            *nodes,
        ],
        cwd=ROOT,
    )
    outcomes = {}
    report_error = None
    try:
        for case in ET.parse(xml).iter("testcase"):
            identity = (case.get("classname"), case.get("name"))
            problems = outcomes.setdefault(identity, [])
            for child in case:
                if child.tag in {"failure", "error", "skipped"}:
                    problems.append(child.get("message") or child.tag)
    except (OSError, ET.ParseError) as exc:
        report_error = f"Cannot read pytest results: {exc}"
    for row in rows:
        path, *classes, test = row["node"].split("::")
        module = Path(path).with_suffix("").parts
        key = (".".join((*module, *classes)), test)
        problems = outcomes.get(key, ["Required test was not executed"])
        row.update(passed=not problems, problems=problems)
        if "method" in row or problems:
            print(
                row["task"],
                row.get("method", row.get("check")),
                row["node"],
                "FAIL " + " / ".join(problems) if problems else "PASS",
                sep=" | ",
            )
    passed = sum(row["passed"] for row in instances)
    checks_passed = sum(row["passed"] for row in task_checks)
    ok = process.returncode == 0 and report_error is None and all(row["passed"] for row in rows)
    write_json(
        folder / "report.json",
        dict(
            mode="offline",
            ok=ok,
            instances=instances,
            passed=passed,
            total=len(instances),
            task_checks=task_checks,
            pytest_exit=process.returncode,
            report_error=report_error,
        ),
    )
    print(
        "PASS" if ok else "FAIL",
        f"{passed}/{len(instances)} offline instances",
        f"{checks_passed}/{len(task_checks)} required task checks",
        folder / "report.json",
        sep=" | ",
    )
    return process.returncode or int(not ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(DATASETS))
    args = parser.parse_args()
    folder = ROOT / "build/verification" / (str(args.task or "all") + "-" + uuid4().hex[:12])
    folder.mkdir(parents=True)
    try:
        return offline(folder, args.task)
    except Exception as exc:
        # Provider exceptions may carry credentials: persist only controlled errors.
        message = (
            str(exc)
            if isinstance(exc, (ValueError, FileNotFoundError, RuntimeError))
            and type(exc).__module__ == "builtins"
            else type(exc).__name__
        )
        write_json(
            folder / "report.json",
            dict(mode="offline", task=args.task, ok=False, passed=False, error=message),
        )
        print(message, folder / "report.json", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
