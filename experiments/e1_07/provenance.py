"""Archive source/configuration for reproducible E1-07 stages."""
from pathlib import Path
import shutil
import subprocess

from experiments.e1.protocol import INVENTORY, SCALER
from experiments.e1_06.protocol import AUDIT, frozen_lock, late_protocol
from utils.sp_feature_cache import encoded, file_sha



def archive(output):
    paths = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"]).split(b"\0")
    checksums = {}
    for raw in paths:
        path = Path(raw.decode())
        if path.suffix not in {".py", ".sh", ".yaml", ".yml"} or not path.is_file():
            continue
        target = output / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        checksums[str(path)] = file_sha(target)
    (output / "source_hashes.json").write_bytes(encoded(checksums))

def base_reference():
    lock = frozen_lock()
    base = late_protocol()
    parent = Path(lock["parent"])
    for path, digest in (
            (parent/"protocol.yaml", lock["protocol_sha256"]),
            (AUDIT/"feature_schema.json", base["schema_sha256"]),
            (AUDIT/"cache_manifest.csv", INVENTORY), (AUDIT/"train_scaler.json", SCALER)):
        if file_sha(path) != digest:
            raise ValueError(f"{path}: frozen base artifact differs")
    if (AUDIT/"PASS").read_text().strip() != SCALER:
        raise ValueError("base feature audit pass marker differs")
    return base, lock
