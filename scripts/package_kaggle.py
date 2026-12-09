"""Create and verify the allowlisted private RetinaIQ Kaggle source archive."""
from hashlib import sha256
import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from retinaiq.preflight import V2_MANIFEST, approved_policy

FILES = (
    "retinaiq/__init__.py", "retinaiq/images.py", "retinaiq/study.py", "retinaiq/models.py",
    "retinaiq/train.py", "retinaiq/metrics.py", "retinaiq/evaluate.py", "retinaiq/explain.py",
    "retinaiq/preflight.py", "retinaiq/kaggle_release.py", "retinaiq/trained_bundle.py", "retinaiq/environment.py", "retinaiq/release_review.py", "retinaiq/supplementary_explanations.py",
    "configs/kaggle.json", "configs/kaggle-selection.json", "configs/kaggle-smoke-v2.json",
    "configs/dataset-v2.json",
    "configs/clinical-features-provenance.json", "data/manifests/checksums.json",
    V2_MANIFEST.as_posix(), "data/manifests-v2/exact-pairs.csv", "data/manifests-v2/verified-near-pairs.csv",
    "data/manifests-v2/quarantine.csv", "data/manifests-v2/clinical-scaler.json", "requirements-kaggle.txt",
)


def main(destination=Path("artifacts/kaggle/RetinaIQ-Kaggle-Phase3-4-v2.zip")):
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
        for name in FILES:
            member = ZipInfo(name)
            member.compress_type = ZIP_DEFLATED
            bundle.writestr(member, Path(name).read_bytes())
    with ZipFile(pending) as bundle:
        if bundle.testzip() is not None or set(bundle.namelist()) != set(FILES):
            raise ValueError("Archive integrity or allowlist check failed")
        for name in bundle.namelist():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or path.suffix not in {".py", ".json", ".csv", ".txt"}:
                raise ValueError(f"Unexpected archive member {name}")
            if bundle.read(name) != Path(name).read_bytes():
                raise ValueError(f"Archive member changed: {name}")
        if sha256(bundle.read(V2_MANIFEST.as_posix())).hexdigest() != approved_policy()["manifest_sha"]:
            raise ValueError("Wrong split packaged")
    pending.replace(destination)
    digest = sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".zip.sha256").write_text(f"{digest}  {destination.name}\n")
    print(f"{destination} · {destination.stat().st_size:,} bytes · SHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", dest="destination", type=Path,
                        default=Path("artifacts/kaggle/RetinaIQ-Kaggle-Phase3-4-v2.zip"))
    main(**vars(parser.parse_args()))
