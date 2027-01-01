"""The build's step that puts every linked crate's license text into the wheel."""
import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "native" / "tools" / "licenses.py"


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("licenses_tool", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def crate(root: Path, name: str, *files: str, kind: str = "lib") -> dict:
    d = root / name
    d.mkdir()
    for f in files:
        (d / f).write_text(f"{name} {f}", encoding="utf-8")
    return {"id": name, "name": name, "version": "1.0.0", "manifest_path": str(d / "Cargo.toml"), "targets": [{"kind": [kind]}]}


def test_linked_crates_bring_their_license_and_a_missing_one_is_named(tool, tmp_path):
    src, out = tmp_path / "src", tmp_path / "licenses"
    src.mkdir()
    out.mkdir()
    (out / "kept-LICENSE-MIT").write_text("ours", encoding="utf-8")
    packages = [crate(src, "root"), crate(src, "maths", "LICENSE-MIT", "LICENSE-APACHE", "README.md"), crate(src, "deep", "COPYING"),
                crate(src, "kept", "LICENSE"), crate(src, "bare"), crate(src, "macro", "LICENSE", kind="proc-macro"), crate(src, "builder", "LICENSE")]

    def dep(name, kind=None):
        return {"pkg": name, "dep_kinds": [{"kind": kind}]}
    nodes = [{"id": "root", "deps": [dep("maths"), dep("kept"), dep("bare"), dep("macro"), dep("builder", "build")]}, {"id": "maths", "deps": [dep("deep")]},
             *({"id": n, "deps": []} for n in ("deep", "kept", "bare", "macro", "builder"))]
    found = tool.linked({"packages": packages, "resolve": {"root": "root", "nodes": nodes}})
    assert [p["name"] for p in found] == ["bare", "deep", "kept", "maths"]
    new, without = tool.collect(found, out)
    assert new == ["deep-COPYING", "maths-LICENSE-APACHE", "maths-LICENSE-MIT"]
    assert without == ["bare 1.0.0"]
    assert (out / "kept-LICENSE-MIT").read_text(encoding="utf-8") == "ours" and len(list(out.iterdir())) == 4
