"""Pack every tracked file plus the gitignored attachments into dist/bist_harness_submission.zip.

    python scripts/make_zip.py      (run scripts/make_submission.py first)
"""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "bist_harness_submission.zip"
EXTRA = ("data/processed", "data/llm/dataset_v3", "data/live_2026-11-26.tar.gz", "artifacts/llm/qwen_bist_lora/adapter")


def main() -> None:
    files = set(subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")) - {""}
    files = {f for f in files if (ROOT / f).exists()}
    for name in EXTRA:
        path = ROOT / name
        if not path.exists():
            raise SystemExit(f"MISSING: {name}")
        files |= {p.relative_to(ROOT).as_posix() for p in ([path] if path.is_file() else path.rglob("*")) if p.is_file() and p.name != ".DS_Store"}
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as package:
        for name in sorted(files):
            package.write(ROOT / name, f"bist_harness/{name}")
    print(f"wrote {OUT} ({len(files)} files)")


if __name__ == "__main__":
    main()
