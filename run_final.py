"""Reproduce the selected DATA304 system from a clean work directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from enhanced_bundle import FILES

BASE_FILES = ("dataset.py", "prepare.py", "lexical.py", "dense.py", "phrases.py",
              "rerank.py", "audit.py", "run.sh", "requirements.txt")
STAGES = (
    ("metric.py", (), 4),
    ("review_channels.py", (), 2),
    ("phrase_features.py", (), 2),
    ("rerank_plus.py", (), 2),
    ("categories.py", (), 2),
    ("pretrained.py", (), 2),
    ("semantic_tune.py", (), 4),
    ("backward.py", ("phrase",), 2),
    ("backward.py", ("dense",), 4),
    ("semantic_rank.py", (), 2),
    ("calibrate_final.py", (), 2),
    ("audit_enhanced.py", (), 2),
)
CHECKPOINTS = {
    "model_vnni.onnx": "ad079b2f50c403660a89403f9bc736fbcf1e48383ae215f2cdd2251e9f2388fb",
    "tokenizer.json": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b",
}

def verify_checkpoint(work):
    for name, expected in CHECKPOINTS.items():
        path = work / "cache" / "minilm" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint checksum mismatch: {name}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="Original project_release.zip")
    parser.add_argument("--work", type=Path, default=Path(".data304_work"))
    parser.add_argument("--all-experiments", action="store_true")
    parser.add_argument("--expected-sha256", help="Verify the reproduced CSV against a reference checksum")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    release = args.release.resolve()
    work = args.work.resolve()
    if not release.is_file():
        parser.error(f"Release ZIP not found: {release}")
    if work.exists() and any(work.iterdir()):
        parser.error("Choose an empty work directory for reproducibility.")
    work.mkdir(parents=True, exist_ok=True)
    for name in BASE_FILES + ("calibrate_final.py",):
        shutil.copyfile(root / name, work / name)
    for name, source in FILES.items():
        if name.endswith((".py", ".txt", ".sh")):
            (work / name).write_text(source, encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    if args.all_experiments:
        subprocess.run(["bash", "run_enhanced.sh", str(release)], cwd=work, env=env, check=True)
    else:
        subprocess.run(["bash", "run.sh", str(release)], cwd=work, env=env, check=True)
        for script, arguments, threads in STAGES:
            stage_env = dict(env, OPENBLAS_NUM_THREADS=str(threads))
            subprocess.run([sys.executable, script, *arguments], cwd=work, env=stage_env, check=True)
            if script == "pretrained.py":
                verify_checkpoint(work)
    result = work / "results" / "semantic_final" / "2022320074_final.csv"
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    print(f"Submission: {result}")
    print(f"SHA-256: {digest}")
    if args.expected_sha256 and digest != args.expected_sha256.lower():
        raise SystemExit("Reproduced CSV does not match the reference SHA-256.")

if __name__ == "__main__":
    main()
