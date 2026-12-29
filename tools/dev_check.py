"""Run narrow checks with the current Python, without using the user's database."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OCR = ["test_counter", "test_grid", "test_mail", "test_weight", "test_titles", "test_ocr_benchmark"]

def run(args, env):
    result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace")
    if result.returncode:
        print(result.stdout[-12000:], file=sys.stderr)
    else:
        print(result.stdout[-3000:].rstrip())
    return result.returncode

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["ocr", "updater", "all", "case"])
    parser.add_argument("manifest", nargs="?")
    args = parser.parse_args()
    if args.check == "case" and not args.manifest:
        parser.error("case requires a JSON manifest")
    if args.check != "case" and args.manifest:
        parser.error("manifest is only used with case")
    with tempfile.TemporaryDirectory(prefix="loot-lens-check-") as directory:
        env = dict(os.environ, LOCALAPPDATA=directory, PYTHONIOENCODING="utf-8")
        if args.check == "case":
            return run(["tools/ocr_case.py", str(Path(args.manifest).resolve())], env)
        if args.check == "updater":
            return run(["-m", "unittest", "-q", "test_updater"], env)
        code = run(["-m", "unittest", "-q", *OCR], env)
        if code:
            return code
        code = run(["tools/ocr_case.py", str(ROOT / "tests/ocr-case.json")], env)
        if code or args.check == "ocr":
            return code
        return run(["-m", "unittest", "-q", "test_updater", "test_app"], env)

if __name__ == "__main__":
    sys.exit(main())
