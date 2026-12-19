"""Verify exactly the two distributions that will be uploaded to PyPI."""

import subprocess
import sys
import tempfile
import tomllib
import venv
from pathlib import Path

SMOKE_TEST = """
import sys
from importlib.metadata import version
from tensonent.tensor_algebra import kronecker

if version("tensonent") != sys.argv[1]:
    raise SystemExit("Installed version does not match pyproject.toml")
if kronecker([1, 2], [3, 4]).tolist() != [3, 4, 6, 8]:
    raise SystemExit("Unexpected Kronecker product")
"""


def check_install(artifact: Path, version: str) -> None:
    """Install from a local archive with only its declared dependencies."""
    with tempfile.TemporaryDirectory() as workdir:
        env = venv.EnvBuilder(with_pip=True)
        env.create(Path(workdir) / "venv")
        python = (
            Path(workdir)
            / "venv"
            / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        )
        for args in (
            ["-m", "pip", "install", "--no-cache-dir", str(artifact)],
            ["-m", "pip", "check"],
            ["-c", SMOKE_TEST, version],
        ):
            subprocess.run([python, "-I", *args], cwd=workdir, check=True)
    print(f"Verified {artifact.name}", flush=True)


def main(directory: Path) -> None:
    """Reject missing or stale files before running installation checks."""
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as config:
        version = tomllib.load(config)["project"]["version"]
    expected = {f"tensonent-{version}.tar.gz", f"tensonent-{version}-py3-none-any.whl"}
    actual = {path.name for path in directory.iterdir()}
    if actual != expected:
        raise SystemExit(f"Expected {sorted(expected)}, found {sorted(actual)}")
    for name in sorted(expected):
        check_install(directory.resolve() / name, version)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist"))
