import re
import sys
from pathlib import Path


def has_legacy_base(text):
    return "../_base_/" in text


def fix_legacy_base_paths(text, repo_root):
    base = (repo_root / "configs/_base_").as_posix()
    return (
        text.replace("'../_base_/", f"'{base}/")
        .replace('"../_base_/', f'"{base}/')
    )


def resolve(work_dir, repo_root=None):
    repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
    work_dir = Path(work_dir).resolve()
    local = work_dir / f"{work_dir.name}.py"
    if not local.is_file():
        raise FileNotFoundError(f"config not found: {local}")
    text = local.read_text()
    if not has_legacy_base(text):
        return local
    gen_root = repo_root / "configs/generated"
    if gen_root.is_dir():
        matches = list(gen_root.rglob(f"{work_dir.name}.py"))
        if matches:
            return matches[0].resolve()
    fixed = work_dir / f".{work_dir.name}.test.py"
    fixed.write_text(fix_legacy_base_paths(text, repo_root))
    return fixed.resolve()


if __name__ == "__main__":
    print(resolve(sys.argv[1]))
