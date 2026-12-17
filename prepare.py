"""Install the three input files from the unmodified course archive."""
import hashlib
from pathlib import Path
import sys
import zipfile

archive = Path(sys.argv[1])
target = Path("data")
target.mkdir(exist_ok=True)
files = ("catalog.json","train_gold.json","test_queries.json")
if archive.exists():
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "a0be0faad4ec2d5a40a58974ef8d439606faf49b5ca09e597fbc2f538c85b318":
        raise SystemExit("Unexpected release checksum. Use the original course ZIP.")
    with zipfile.ZipFile(archive) as release:
        for name in files:
            (target/name).write_bytes(release.read("project_release/"+name))
elif not all((target/name).is_file() for name in files):
    raise SystemExit("Download project_release.zip as described in README.md")
