"""Build deterministic SHA-256 manifest.json over all tracked repository files (excluding manifest.json)."""

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _guard  # noqa: E402, F401
from _guard import REPO_ROOT


SKIP_NAMES = {"manifest.json"}
SKIP_DIRS = {".git", "__pycache__"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".o", ".pdf", ".tex"}
SKIP_EXACT_REL = {"cpp/crosscheck"}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_repo_files():
    files = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if rel.name in SKIP_NAMES:
            continue
        if p.suffix in SKIP_SUFFIXES:
            continue
        if rel.as_posix() in SKIP_EXACT_REL:
            continue
        files.append((rel.as_posix(), p))
    files.sort(key=lambda x: x[0])
    return files


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "build"
    files = iter_repo_files()
    entries = {rel: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for rel, p in files}
    manifest_path = REPO_ROOT / "manifest.json"
    if mode == "check":
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("files") != entries:
            ex_f = existing.get("files", {})
            diffs = [k for k in set(ex_f) | set(entries) if ex_f.get(k) != entries.get(k)]
            sys.stderr.write(f"MANIFEST MISMATCH: {sorted(diffs)}\n")
            sys.exit(1)
        print(f"MANIFEST VERIFIED: {len(entries)} files match SHA-256.")
    else:
        payload = {"schema": "pc-manifest/1", "problem": "PC-155", "file_count": len(entries), "files": entries}
        manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
        print(f"MANIFEST BUILT: {len(entries)} files.")


if __name__ == "__main__":
    main()
