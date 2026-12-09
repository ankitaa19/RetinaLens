"""Export and locally verify approved v2 experiment evidence."""
import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
import torch

from retinaiq.images import decode, normalize, prepare
from retinaiq.models import load_model, transform_clinical
from retinaiq.preflight import V2_MANIFEST, approved_policy
from retinaiq.study import FEATURES, digest
from retinaiq.train import benchmark

RELEASE = Path("artifacts/v2-release")
FINAL = Path("artifacts/final")
INDEX = "RetinaIQ-artifact-checksums.json"
RELEASE_FILES = {"model.pt", "validation.json", "selection-lock.json", "validation-predictions.csv",
                 "validation-calibration.png", "candidate-comparison.json", "candidate-comparison.csv",
                 "efficiency.png", "mlflow-compatible.json", "model-provenance.json", "model-card.md"}
FINAL_FILES = {"evaluation.json", "evaluation.png", "predictions.csv", "errors.json", "explanation-summary.json"}
REQUIRED = {str(RELEASE / p) for p in RELEASE_FILES} | {str(FINAL / p) for p in FINAL_FILES}
RUN_REPORT = re.compile(r"artifacts/runs/(mobile|efficient|resnet)-(baseline|enhanced|multimodal)/validation\.json")
EXPLANATION = re.compile(r"artifacts/final/[a-zA-Z0-9_-]+-(gradcam|lime|shap|lime-clinical)\.json")
BASELINE = re.compile(r"artifacts/runs/(majority|clinical)-v2/(baseline|validation)\.(json)")
SUPPLEMENTARY_SUMMARY = "artifacts/final/supplementary-clinical-explanation-summary.json"


def report_comparison(root):
    release = root / RELEASE
    reports = json.loads((release / "candidate-comparison.json").read_text())
    rows, events = [], []
    for report in reports:
        config = report["config"]
        scores = report["before"]
        measured = report["selection_benchmark"]
        rows.append(dict(candidate=report["version"], qwk=scores["qwk"], macro_recall=scores["macro_recall"],
                         referable_recall=scores["referable_recall"], severe_recall=scores["recall"][3],
                         proliferative_recall=scores["recall"][4], checkpoint_bytes=measured["model_bytes"],
                         parameters=measured["parameters"], cpu_median_ms=measured["cpu_median_ms"],
                         cpu_p95_ms=measured["cpu_p95_ms"], cpu=measured["benchmark"]["cpu"],
                         epoch_seconds=report["total_epoch_seconds"]))
        events.append(dict(run_name=report["version"], params=config,
                           tags={"split_sha": report["split_sha"], "gpu": report["gpu"], "phase": report["phase"]},
                           metrics={k: v for k, v in scores.items() if isinstance(v, (int, float))},
                           epoch_metrics=report["history"]))
    table = pd.DataFrame(rows)
    table.to_csv(release / "candidate-comparison.csv", index=False)
    (release / "mlflow-compatible.json").write_text(json.dumps(events, indent=2, allow_nan=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = table.candidate
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, x, y, xlabel, ylabel in (
        (axes[0], table.cpu_p95_ms, table.qwk, "CPU p95 latency (ms)", "Validation QWK"),
        (axes[1], table.checkpoint_bytes / 2**20, table.referable_recall, "Checkpoint size (MiB)", "Referable recall"),
    ):
        ax.scatter(x, y)
        for px, py, label in zip(x, y, names):
            ax.annotate(label, (px, py), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.margins(.22)
    fig.savefig(release / "efficiency.png", dpi=130)
    plt.close(fig)


def write_provenance(root):
    release, final = root / RELEASE, root / FINAL
    lock = json.loads((release / "selection-lock.json").read_text())
    evaluation = json.loads((final / "evaluation.json").read_text())
    provenance = dict(
        schema="retinaiq-model-provenance-v1",
        academic_only=True,
        version=lock["version"],
        checkpoint_sha256=lock["checkpoint_sha"],
        split_sha256=lock["split_sha"],
        selection_lock_sha256=digest(release / "selection-lock.json"),
        validation_report_sha256=digest(release / "validation.json"),
        evaluation_report_sha256=digest(final / "evaluation.json"),
        candidate_policy_sha256=lock["policy_sha"],
        config=lock["config"],
        evaluation=evaluation.get("after"),
        limitations=["Academic decision-support prototype", "Clinical features are simulated",
                     "Patient-level isolation is unverified", "Not clinically validated or approved for diagnosis"],
    )
    (release / "model-provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False))
    (release / "model-card.md").write_text(
        f"# RetinaLens model card\n\n"
        f"**Version:** {lock['version']}  \n"
        f"**Checkpoint SHA-256:** `{lock['checkpoint_sha']}`  \n"
        f"**Dataset manifest SHA-256:** `{lock['split_sha']}`\n\n"
        "This is an academic retinal screening decision-support prototype. It is not a medical diagnosis or a "
        "clinically validated device. Age and HbA1c inputs are simulated. Patient-level isolation is unverified. "
        "Low-confidence and poor-quality inputs require human review.\n")


def verify_evidence(root, split_sha):
    release, final = root / RELEASE, root / FINAL
    lock_path = release / "selection-lock.json"
    lock = json.loads(lock_path.read_text())
    evaluation = json.loads((final / "evaluation.json").read_text())
    validation = json.loads((release / "validation.json").read_text())
    if (lock["split_sha"] != split_sha or evaluation["split_sha"] != split_sha
            or validation["split_sha"] != split_sha or evaluation["split"] != "test"
            or evaluation["release_lock_sha"] != digest(lock_path)
            or lock["checkpoint_sha"] != digest(release / "model.pt")
            or evaluation["checkpoint_sha"] != lock["checkpoint_sha"]
            or validation["checkpoint_sha"] != lock["checkpoint_sha"]
            or evaluation["version"] != lock["version"] or validation["version"] != lock["version"]
            or lock["validation_sha"] != digest(release / "validation.json")):
        raise ValueError("Bundle is incompatible with the v2 release lock")
    explanations = lock.get("evaluation", {}).get("explanations", 0)
    if explanations and not (final / "explanation-summary.json").is_file():
        raise ValueError("Locked explanation summary is missing")
    if not lock["config"]["multimodal"] and not (final / "supplementary-clinical-explanation-summary.json").is_file():
        raise ValueError("Image-only release requires validation-only supplementary clinical explanations")
    return lock, evaluation


def export_bundle(root, destination):
    verify_evidence(root, approved_policy()["manifest_sha"])
    report_comparison(root)
    write_provenance(root)
    reports = [path.relative_to(root).as_posix() for path in (root / "artifacts/runs").glob("*/validation.json")
               if RUN_REPORT.fullmatch(path.relative_to(root).as_posix())]
    baselines = [path.relative_to(root).as_posix() for path in (root / "artifacts/runs").glob("*-v2/*.json")
                 if BASELINE.fullmatch(path.relative_to(root).as_posix())]
    explanations = [path.relative_to(root).as_posix() for path in (root / FINAL).glob("*.json")
                    if EXPLANATION.fullmatch(path.relative_to(root).as_posix())]
    supplementary = {SUPPLEMENTARY_SUMMARY} if (root / SUPPLEMENTARY_SUMMARY).is_file() else set()
    paths = sorted(REQUIRED | set(reports) | set(baselines) | set(explanations) | supplementary)
    if len(reports) != 9:
        raise ValueError("Export requires all nine candidate reports")
    if len(baselines) != 4:
        raise ValueError("Export requires majority and clinical baseline reports and definitions")
    checksums = {name: digest(root / name) for name in paths}
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for name in paths:
            bundle.write(root / name, name, compress_type=ZIP_STORED if name.endswith(".pt") else ZIP_DEFLATED)
        bundle.writestr(INDEX, json.dumps(checksums, sort_keys=True, indent=2))
    with ZipFile(pending) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Failed ZIP integrity check")
    pending.replace(destination)
    print(destination, destination.stat().st_size, digest(destination))


def import_bundle(archive, root, manifest, raw):
    expected = approved_policy()
    if digest(manifest) != expected["manifest_sha"]:
        raise ValueError("Local manifest is not the approved v2 manifest")
    destination = root / "artifacts"
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as directory:
        staged = Path(directory)
        with ZipFile(archive) as bundle:
            infos = bundle.infolist()
            names = {entry.filename for entry in infos}
            if (len(names) != len(infos) or not (REQUIRED | {INDEX}) <= names
                    or any(name not in REQUIRED and name != INDEX and name != SUPPLEMENTARY_SUMMARY and not RUN_REPORT.fullmatch(name)
                           and not BASELINE.fullmatch(name)
                           and not EXPLANATION.fullmatch(name)
                           for name in names)
                    or any(entry.is_dir() or entry.compress_size == 0 and entry.file_size > 0
                           or entry.file_size > 100 * max(1, entry.compress_size) for entry in infos)
                    or sum(entry.file_size for entry in infos) > 400*1024**2):
                raise ValueError("Unexpected or oversized ZIP contents")
            checksums = json.loads(bundle.read(INDEX))
            if set(checksums) != names - {INDEX} or sum(bool(RUN_REPORT.fullmatch(name)) for name in names) != 9:
                raise ValueError("Missing bundle checksums or candidate reports")
            bundle.extractall(staged)
        for name, expected_hash in checksums.items():
            if digest(staged / name) != expected_hash:
                raise ValueError(f"Artifact checksum mismatch: {name}")
        lock, evaluation = verify_evidence(staged, expected["manifest_sha"])
        frame = pd.read_csv(manifest, dtype={"id_code": str})
        test = frame[frame.split == "test"]
        records = pd.read_csv(staged / FINAL / "predictions.csv", dtype={"id_code": str})
        if (evaluation["after"]["count"] != expected["counts"]["test"]
                or not records.id_code.equals(test.id_code.reset_index(drop=True))
                or not records.diagnosis.equals(test.diagnosis.reset_index(drop=True))):
            raise ValueError("Held-out rows differ from the approved manifest")
        for prefix in ("original_probability_", "probability_"):
            p = records[[f"{prefix}{i}" for i in range(5)]].to_numpy()
            if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
                raise ValueError("Invalid exported probabilities")
        weights = staged / RELEASE / "model.pt"
        model, checkpoint = load_model(weights)
        if (checkpoint["config"] != lock["config"] or checkpoint["config"]["smoke"]
                or checkpoint["operating_policy"] != lock["operating_policy"]
                or checkpoint["split_sha"] != lock["split_sha"]):
            raise ValueError("Model metadata differs from the release lock")
        row = frame[frame.split == "validation"].iloc[0]
        config = checkpoint["config"]
        image, _ = prepare(decode(raw / "train_images" / row.file), config["size"], config["enhanced"])
        features = transform_clinical([[row[key] for key in FEATURES]], checkpoint["scaler"])
        torch.set_num_threads(2)
        with torch.inference_mode():
            p = (model(torch.from_numpy(normalize(image))[None], torch.from_numpy(features))
                 / checkpoint["temperature"]).softmax(1).numpy()[0]
        if not np.isfinite(p).all() or not np.isclose(p.sum(), 1):
            raise ValueError("Local CPU inference did not yield normalized probabilities")
        local = benchmark(model, config, weights)
        local.update(sample=row.id_code, probabilities=p.tolist(), split_sha=lock["split_sha"],
                     checkpoint_sha=lock["checkpoint_sha"], version=lock["version"])
        publish = dict(checksums)
        extra = {Path("artifacts/selection.json"): lock, RELEASE / "local-cpu-verification.json": local}
        for path, data in extra.items():
            if path.name == "local-cpu-verification.json" and (root / path).is_file():
                existing = json.loads((root / path).read_text())
                if existing.get("checkpoint_sha") != lock["checkpoint_sha"]:
                    raise FileExistsError("Existing local CPU verification belongs to a different checkpoint")
                continue
            (staged / path).write_text(json.dumps(data, indent=2))
            publish[str(path)] = digest(staged / path)
        for name, checksum in publish.items():
            if (root / name).exists() and digest(root / name) != checksum:
                raise FileExistsError(f"Preserve the existing local artifact before importing: {name}")
        for name in publish:
            target = root / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged / name, target)
    print(json.dumps(local, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("--out", type=Path, required=True)
    importer = commands.add_parser("import")
    importer.add_argument("archive", type=Path)
    importer.add_argument("--manifest", type=Path, default=V2_MANIFEST)
    importer.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.mode == "export":
        export_bundle(Path.cwd(), args.out)
    else:
        import_bundle(args.archive, Path.cwd(), args.manifest, args.raw)
