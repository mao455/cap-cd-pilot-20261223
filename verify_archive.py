"""Check the private export without launching a controller, agent or simulator."""
from pathlib import Path
from hashlib import sha256
import json

ROOT = Path(__file__).resolve().parent

def check(name, expected):
    p = ROOT / name
    if not p.is_file() or p.is_symlink() or sha256(p.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Missing or modified file {name}")

def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def main():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        check(name, digest)
    common = load("delivery/diff.json")["common"]
    for path, digest in common.items():
        if not path.startswith(("sample/", "robot/")):
            check("stage/" + path, digest)
    for name in ("W57224a", "W6b19b4"):
        delivery = load("delivery/" + name + ".json")
        for key, value in common.items():
            if delivery.get(key) != value:
                raise ValueError(f"Unequal common input {key}")
        for path, digest in delivery.items():
            if path.startswith("task/"):
                check("delivery/" + name + "/" + path, digest)
    snaps = list(ROOT.glob("snapshots/*/*/manifest.json"))
    for manifest in snaps:
        for path, digest in load(manifest).items():
            check(manifest.parent / "task" / path, digest)
    print(f"OK: {len(lines)} checksums, {len(common)} common input hashes, {len(snaps)} program snapshots")

if __name__ == "__main__":
    main()
