"""Install a verified copy of the original GroupLens archive in the local task cache."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import shutil


def prepare(root, archive=None):
    import sysconfig

    root = Path(root).resolve()
    installed = Path(sysconfig.get_path("data")) / "share/openrse"
    checkout = Path(__file__).resolve().parents[4]
    for name in ("configs/movielens.yaml", "examples/movielens/model.json"):
        if not (root / name).exists():
            source = installed / name if (installed / name).is_file() else checkout / name
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, root / name)
    target = root / "build/ml-100k.zip"
    target.parent.mkdir(exist_ok=True)
    expected = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return target
    with NamedTemporaryFile(delete=False, dir=target.parent) as handle:
        temporary = Path(handle.name)
    try:
        with (
            Path(archive).open("rb")
            if archive
            else urlopen("https://files.grouplens.org/datasets/movielens/ml-100k.zip", timeout=60)
        ) as src:
            with temporary.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected MovieLens archive digest")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
