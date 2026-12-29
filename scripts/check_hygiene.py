"""Hygiene, leak, bytecode, forbidden-file, and Markdown math balance checker for PC-155."""

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _guard  # noqa: E402, F401
from _guard import REPO_ROOT


LEAK_PATTERNS = [
    r"/pscratch/",
    r"/global/homes/",
    r"/home/",
    r"OPENPHYSICS-BENCH CANARY",
    r"f7db0867-a372-446c-8e93-2ede7d987d52",
    r"BEGIN [A-Z ]*PRIVATE KEY",
    r"ghp_[A-Za-z0-9]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"answer_keys/",
]
FORBIDDEN_SUFFIXES = {".pdf", ".tex", ".tar", ".gz", ".zip"}


def check_markdown_math(md_path: pathlib.Path) -> list:
    errs = []
    text = md_path.read_text(encoding="utf-8")
    # Strip fenced code blocks before counting $ / $$
    lines = text.splitlines()
    in_fence = False
    clean_lines = []
    for ln in lines:
        if ln.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            clean_lines.append(ln)
    if in_fence:
        errs.append(f"{md_path.name}: unclosed code fence")
    body = "\n".join(clean_lines)
    # Count $$ delimiters
    dd = len(re.findall(r"(?<!\\)\$\$", body))
    if dd % 2 != 0:
        errs.append(f"{md_path.name}: unbalanced $$ ({dd})")
    # Remove $$...$$ blocks and count single $
    body_no_dd = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", body, flags=re.S)
    sd = len(re.findall(r"(?<!\\)\$", body_no_dd))
    if sd % 2 != 0:
        errs.append(f"{md_path.name}: unbalanced $ ({sd})")
    if re.search(r"^>\s*```math", body, flags=re.M):
        errs.append(f"{md_path.name}: forbidden '> ```math' blockquote")
    return errs


def main() -> None:
    pyc_files = [p for p in REPO_ROOT.rglob("*") if p.suffix in (".pyc", ".pyo") or p.name == "__pycache__"]
    forbidden_files = [p for p in REPO_ROOT.rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix.lower() in FORBIDDEN_SUFFIXES]
    leak_hits = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts or p.name == "check_hygiene.py" or p.name == "crosscheck":
            continue
        if p.suffix in (".png", ".jpg", ".o"):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in LEAK_PATTERNS:
            if re.search(pat, txt):
                leak_hits.append((p.relative_to(REPO_ROOT).as_posix(), pat))

    md_errs = []
    for name in ("README.md", "proof.md", "log.md"):
        p = REPO_ROOT / name
        if p.exists():
            md_errs.extend(check_markdown_math(p))

    print(f"PYC_COUNT={len(pyc_files)}")
    print(f"FORBIDDEN_FILES={len(forbidden_files)}")
    print(f"LEAK_HITS={len(leak_hits)}")
    print(f"MD_MATH_ERRORS={len(md_errs)}")
    if pyc_files or forbidden_files or leak_hits or md_errs:
        for x in pyc_files:
            sys.stderr.write(f"PYC: {x}\n")
        for x in forbidden_files:
            sys.stderr.write(f"FORBIDDEN: {x}\n")
        for rel, pat in leak_hits:
            sys.stderr.write(f"LEAK: {rel} matched {pat}\n")
        for e in md_errs:
            sys.stderr.write(f"MD: {e}\n")
        sys.exit(1)
    print("HYGIENE PASS.")


if __name__ == "__main__":
    main()
