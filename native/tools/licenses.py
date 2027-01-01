"""Put the license texts of every crate that ends up in the wheel into native/licenses, next to those kept there.

Run before maturin: python native/tools/licenses.py. Cargo says which crates are linked and where their
sources are. A crate whose license text is already kept is left alone; one with none to be found stops the build.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
TEXT = re.compile(r"^(LICEN[CS]E|COPYING|UNLICENSE)", re.IGNORECASE)


def linked(meta: dict) -> list[dict]:
    """The packages the library links: normal dependencies all the way down, without macros that only run in the compiler."""
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen, left = set(), [root]
    while left:
        i = left.pop()
        if i in seen:
            continue
        seen.add(i)
        for d in nodes[i]["deps"]:
            if any(k["kind"] is None for k in d["dep_kinds"]) and not any("proc-macro" in t["kind"] for t in packages[d["pkg"]]["targets"]):
                left.append(d["pkg"])
    return sorted((packages[i] for i in seen - {root}), key=lambda p: p["name"])


def collect(packages: list[dict], into: Path) -> tuple[list[str], list[str]]:
    """Copy what isn't kept yet. Returns the files written and the crates without a text."""
    new, without = [], []
    for p in packages:
        if any(into.glob(f"{p['name']}-*")):
            continue
        texts = sorted(f for f in Path(p["manifest_path"]).parent.iterdir() if f.is_file() and TEXT.match(f.name))
        for f in texts:
            shutil.copyfile(f, into / f"{p['name']}-{f.name}")
            new.append(f"{p['name']}-{f.name}")
        if not texts:
            without.append(f"{p['name']} {p['version']}")
    return new, without


def main() -> int:
    meta = json.loads(subprocess.run(["cargo", "metadata", "--format-version", "1", "--locked", "--manifest-path", str(HERE / "Cargo.toml")],
                                     capture_output=True, check=True, encoding="utf-8").stdout)
    packages = linked(meta)
    new, without = collect(packages, HERE / "licenses")
    print(f"{len(packages)} crates linked: {', '.join(p['name'] for p in packages)}")
    print(f"{len(new)} license texts added: {', '.join(new)}")
    if without:
        print(f"no license text found for: {', '.join(without)}", file=sys.stderr)
    return 1 if without else 0


if __name__ == "__main__":
    raise SystemExit(main())
