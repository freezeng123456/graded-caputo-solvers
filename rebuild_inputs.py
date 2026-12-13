"""Recreate the small synthetic inputs and compare every byte with the held manifest."""
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rebuild(cycle):
    folder = ROOT / "work" / f"cycle{cycle}" / "held"
    expected = (folder / "SHA256SUMS").read_bytes()
    # Run in isolation so the generator cannot replace the recorded manifest.
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for name in ("generate78.py",):
            if (folder / name).is_file():
                shutil.copyfile(folder / name, target / name)
        cmd = [sys.executable, "-B", "generate78.py", "."]
        subprocess.run(cmd, cwd=target, check=True)
        if (target / "SHA256SUMS").read_bytes() != expected:
            raise ValueError(f"Input manifest mismatch in cycle {cycle}")
        for line in expected.decode("ascii").splitlines():
            digest, name = line.split()
            path = target / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
            if path.suffix == ".npz":
                output = folder / name
                if output.exists():
                    if hashlib.sha256(output.read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Refusing to overwrite {output}")
                else:
                    with output.open("xb") as stream:
                        stream.write(path.read_bytes())
                print("Matched", output.relative_to(ROOT))


if __name__ == "__main__":
    for cycle_id in (78,):
        rebuild(cycle_id)
