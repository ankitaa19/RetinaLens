"""Create a small, checksummed release-lock handoff without dataset material."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from retinaiq.study import digest


def export(release, out):
    names = ("model.pt", "validation.json", "selection-lock.json", "validation-predictions.csv",
             "validation-calibration.png", "candidate-comparison.json")
    if any(not (release / name).is_file() for name in names):
        raise ValueError("Release directory is incomplete")
    lock = json.loads((release / "selection-lock.json").read_text())
    if lock["evaluation"]["split"] != "test":
        raise ValueError("Release lock has an invalid held-out policy")
    checksums = {f"artifacts/v2-release/{name}": digest(release / name) for name in names}
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = out.with_suffix(".tmp")
    with ZipFile(pending, "w", ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(release / name, f"artifacts/v2-release/{name}")
        archive.writestr("artifacts/v2-release/release-checksums.json", json.dumps(checksums, indent=2, sort_keys=True))
    pending.replace(out)
    print(json.dumps({"archive": str(out), "sha256": digest(out), "lock_sha256": digest(release / "selection-lock.json")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, default=Path("artifacts/v2-release"))
    parser.add_argument("--out", type=Path, required=True)
    export(**vars(parser.parse_args()))
