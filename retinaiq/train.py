"""Configurable training, calibration and candidate reports."""
import argparse
import hashlib
import json
import platform
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader

from retinaiq.metrics import summarize, temperature, threshold
from retinaiq.models import RetinaNet, Retinas, fit_clinical, transform_clinical
from retinaiq.study import FEATURES


def config_fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_for(choice):
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def initialize_device(device):
    """Initialize the selected accelerator in this process before CUDA APIs are used."""
    if device.type != "cuda":
        return None
    index = 0 if device.index is None else device.index
    if not torch.cuda.is_available() or index < 0 or index >= torch.cuda.device_count():
        raise RuntimeError(f"Requested CUDA device cuda:{index} is unavailable in this training process")
    torch.cuda.set_device(index)
    selected = torch.device("cuda", index)
    # Allocation makes initialization ordering explicit for subprocess execution.
    probe = torch.empty(1, device=selected)
    del probe
    torch.cuda.synchronize(index)
    torch.cuda.reset_peak_memory_stats(index)
    return selected, index


def cuda_stats(index):
    return dict(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(index),
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(index))


def require_free_disk(path, minimum_bytes=1_500 * 1024**2):
    free = shutil.disk_usage(path).free
    if free < minimum_bytes:
        raise RuntimeError(f"Insufficient writable disk space at {path}: {free / 1024**3:.2f} GiB available, "
                           f"{minimum_bytes / 1024**3:.2f} GiB required for checkpoints")
    return free


def batches(model, loader, loss_fn, device, optimizer=None, ordinal_weight=0, amp_scaler=None):
    model.train(optimizer is not None)
    logits, labels, total = [], [], 0.
    amp = amp_scaler is not None
    with torch.set_grad_enabled(optimizer is not None):
        for image, clinical, label in loader:
            image, clinical, label = (value.to(device, non_blocking=device.type == "cuda")
                                      for value in (image, clinical, label))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                scores = model(image, clinical)
                loss = loss_fn(scores, label)
            scores = scores.float()
            if ordinal_weight:
                target = torch.nn.functional.one_hot(label, 5).float()
                loss = loss + ordinal_weight * (scores.softmax(1).cumsum(1) - target.cumsum(1)).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss. Check inputs, batch size and learning rate.")
            if optimizer is not None:
                optimizer.zero_grad()
                if amp_scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
            total += loss.item() * label.numel()
            logits.append(scores.detach().cpu().numpy())
            labels.append(label.cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels), total / len(loader.dataset)


def save_checkpoint(payload, path):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def run(args):
    config = json.loads(Path(args.config).read_text())
    for key in ("backbone", "multimodal", "enhanced", "ordinal_weight", "batch", "workers", "amp"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    config_sha = config_fingerprint(config)
    seed_all(config["seed"])
    device = device_for(args.device)
    cuda = initialize_device(device)
    if cuda:
        device, cuda_index = cuda
    else:
        cuda_index = None
    if config.get("amp") and device.type != "cuda":
        raise ValueError("FP16 mixed precision requires CUDA")
    if args.session_epochs is not None and args.session_epochs < 1:
        raise ValueError("Session epochs must be positive")
    if device.type == "cpu":
        torch.set_num_threads(2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    free_disk_bytes = require_free_disk(out)
    if config.get("defer_calibration") and not args.baseline:
        if (out / "validation.json").exists():
            raise FileExistsError("Candidate already completed")
        if (out / "resume.pt").exists() and not args.resume:
            raise FileExistsError("An interrupted candidate exists. Resume it or use a fresh output directory.")
    manifest = Path(args.manifest)
    from retinaiq.study import digest
    split_sha = digest(manifest)
    if config.get("dataset_version") == "v2":
        from retinaiq.preflight import approved_policy
        if split_sha != approved_policy()["manifest_sha"]:
            raise ValueError("v2 training requires the approved dataset manifest")
    frame = pd.read_csv(manifest)
    training = frame[frame.split == "train"]
    validation = frame[frame.split == "validation"]
    if config["smoke"]:
        count = config["limit_per_class"]
        training = training.groupby("diagnosis").head(count)
        validation = validation.groupby("diagnosis").head(count)
    scaler = fit_clinical(training)
    start = time.perf_counter()
    history = []
    evaluation_model = None
    if args.baseline:
        labels = validation.diagnosis.to_numpy()
        if args.baseline == "majority":
            counts = np.bincount(training.diagnosis, minlength=5)
            logits = np.tile(np.log(np.maximum(counts / counts.sum(), 1e-12)), (len(validation), 1))
            baseline = {"probabilities": (counts / counts.sum()).tolist()}
        else:
            logistic = LogisticRegression(max_iter=500, class_weight="balanced").fit(
                transform_clinical(training[FEATURES], scaler), training.diagnosis)
            logits = logistic.decision_function(transform_clinical(validation[FEATURES], scaler))
            baseline = {"coefficients": logistic.coef_.tolist(), "intercepts": logistic.intercept_.tolist()}
        (out / "baseline.json").write_text(json.dumps(dict(kind=args.baseline, scaler=scaler, **baseline)))
    else:
        train_data = Retinas(training, args.raw, config, scaler, augment=True)
        val_data = Retinas(validation, args.raw, config, scaler)
        generator = torch.Generator()
        train_loader = DataLoader(train_data, batch_size=config["batch"], shuffle=True,
                                  num_workers=config["workers"], generator=generator,
                                  pin_memory=device.type == "cuda")
        val_generator = torch.Generator().manual_seed(config["seed"])
        val_loader = DataLoader(val_data, batch_size=config["batch"], num_workers=config["workers"],
                                generator=val_generator, pin_memory=device.type == "cuda")
        model = RetinaNet(config["backbone"], config["multimodal"],
                          config["pretrained"] and not args.resume).to(device)
        counts = np.bincount(training.diagnosis, minlength=5)
        weights = len(training) / (5 * np.maximum(1, counts))
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
        optimizer_type = torch.optim.AdamW if config["optimizer"] == "adamw" else torch.optim.SGD
        optimizer = optimizer_type(model.parameters(), lr=config["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
        amp_scaler = torch.amp.GradScaler("cuda") if config.get("amp") else None
        best, stale, first = (-float("inf"), -float("inf")), 0, 0
        best_weights = None
        if args.resume:
            resume = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
            if (resume["config"] != config or resume["split_sha"] != split_sha
                    or resume.get("config_sha", config_sha) != config_sha):
                raise ValueError("Resume config and split must match the original run")
            model.load_state_dict(resume["weights"])
            optimizer.load_state_dict(resume["optimizer"])
            scheduler.load_state_dict(resume["scheduler"])
            first, best, stale, history = resume["epoch"]+1, tuple(resume["best"]), resume["stale"], resume["history"]
            best_weights = resume.get("best_weights")
            if amp_scaler is not None:
                amp_scaler.load_state_dict(resume["amp_scaler"])
        final_epoch = min(config["epochs"], first + (args.session_epochs or config["epochs"]))
        for epoch in range(first, final_epoch if stale < config["patience"] else first):
            epoch_start = time.perf_counter()
            seed_all(config["seed"] + epoch)
            generator.manual_seed(config["seed"]+epoch)
            model.freeze(selective=epoch >= config["freeze_epochs"])
            _, _, train_loss = batches(model, train_loader, loss_fn, device, optimizer, config["ordinal_weight"], amp_scaler)
            logits, labels, val_loss = batches(model, val_loader, loss_fn, device, ordinal_weight=config["ordinal_weight"])
            metrics = summarize(labels, softmax(logits, axis=1))
            qwk = metrics["qwk"] if metrics["qwk"] is not None else -1.
            if config.get("defer_calibration"):
                score = (qwk, metrics["referable_recall"], np.mean(metrics["recall"][3:]), -val_loss)
                score = tuple(float(value) for value in score)
            else:
                score = (qwk, -val_loss)
            history.append(dict(epoch=epoch+1, train_loss=train_loss, validation_loss=val_loss,
                                qwk=metrics["qwk"], macro_recall=metrics["macro_recall"],
                                lr=optimizer.param_groups[0]["lr"], seconds=time.perf_counter()-epoch_start,
                                referable_recall=metrics["referable_recall"],
                                severe_recall=float(np.mean(metrics["recall"][3:])),
                                **(cuda_stats(cuda_index) if cuda_index is not None else {})))
            scheduler.step(score[0])
            payload = dict(config=config, scaler=scaler, weights=model.state_dict(), split_sha=split_sha, config_sha=config_sha)
            if score > best:
                best, stale = score, 0
                if config.get("defer_calibration"):
                    best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                else:
                    save_checkpoint(payload, out / "model.pt")
            else:
                stale += 1
            save_checkpoint(dict(**payload, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                 epoch=epoch, best=list(best), stale=stale, history=history,
                                 rng_protocol="Epoch-boundary reseed: experiment seed plus zero-based epoch",
                                 torch_rng=torch.get_rng_state(), loader_rng=generator.get_state(),
                                 best_weights=best_weights,
                                 amp_scaler=amp_scaler.state_dict() if amp_scaler else None), out / "resume.pt")
            print(history[-1], flush=True)
            if stale >= config["patience"]:
                break
        if final_epoch < config["epochs"] and stale < config["patience"]:
            print(f"Paused after epoch {final_epoch}. Resume from {out / 'resume.pt'}.", flush=True)
            return
        if config.get("defer_calibration"):
            payload = dict(config=config, scaler=scaler, weights=best_weights, split_sha=split_sha, config_sha=config_sha)
        else:
            payload = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(payload["weights"])
        logits, labels, _ = batches(model, val_loader, loss_fn, device)
        evaluation_model = model.cpu().eval()
    deferred = config.get("defer_calibration") and not args.baseline
    temp = 1.0 if deferred else temperature(logits, labels)
    before, after = softmax(logits, axis=1), softmax(logits / temp, axis=1)
    gate = None if deferred else threshold(after, labels)
    report = dict(version=out.name, config=config, baseline=args.baseline, split_sha=split_sha, config_sha=config_sha,
                  phase="smoke" if config["smoke"] else "validation", hardware=platform.platform(),
                  device=str(device), software={"torch": str(torch.__version__), "cuda": torch.version.cuda}, seconds=time.perf_counter()-start, history=history,
                  free_disk_bytes_at_start=free_disk_bytes,
                  temperature=None if deferred else temp, abstain_below=gate,
                  validation_coverage=None if deferred else float((after.max(axis=1) >= gate).mean()),
                  total_epoch_seconds=sum(item.get("seconds", 0) for item in history),
                  gpu=([torch.cuda.get_device_name(cuda_index)] if cuda_index is not None else []),
                  peak_cuda_allocated_bytes=max((item.get("gpu_peak_allocated_bytes") or 0 for item in history), default=0)
                  if device.type == "cuda" else None,
                  peak_cuda_reserved_bytes=max((item.get("gpu_peak_reserved_bytes") or 0 for item in history), default=0)
                  if device.type == "cuda" else None,
                  before=summarize(labels, before), after=summarize(labels, after))
    if evaluation_model is not None:
        payload.update(version=out.name, background=training[FEATURES].sample(min(len(training), 40), random_state=config["seed"])
                       .fillna(dict(zip(FEATURES, scaler["median"]))).values.tolist())
        if not deferred:
            payload.update(temperature=temp, abstain_below=gate)
        save_checkpoint(payload, out / "model.pt")
        report["checkpoint_sha"] = digest(out / "model.pt")
        if deferred:
            np.savez_compressed(out / "validation-logits.npz", logits=logits, labels=labels,
                                ids=validation.id_code.to_numpy(dtype=str))
            report["validation_logits_sha"] = digest(out / "validation-logits.npz")
        report.update(benchmark(evaluation_model, config, out / "model.pt"))
    pending = out / "validation.json.tmp"
    pending.write_text(json.dumps(report, indent=2, allow_nan=False))
    pending.replace(out / "validation.json")
    if args.mlflow and deferred:
        print("Deferred candidate reports are available locally. Register the calibrated release instead.")
    elif args.mlflow:
        from retinaiq.operations import track
        track(out, report)
    print(f"Saved {out / 'validation.json'}")


def cpu_description():
    import subprocess
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    if platform.system() == "Darwin":
        result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return platform.processor() or platform.machine()


def benchmark(model, config, path):
    import resource
    import sys
    torch.set_num_threads(2)
    image = torch.zeros(1, 3, config["size"], config["size"])
    clinical = torch.zeros(1, 2)
    durations = []
    with torch.inference_mode():
        for index in range(25):
            start = time.perf_counter()
            model(image, clinical)
            if index >= 5:
                durations.append((time.perf_counter()-start)*1000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(parameters=sum(p.numel() for p in model.parameters()), model_bytes=path.stat().st_size,
                cpu_median_ms=float(np.median(durations)), cpu_p95_ms=float(np.quantile(durations, .95)),
                process_peak_bytes=peak if sys.platform == "darwin" else peak*1024,
                benchmark=dict(warmup=5, timed=20, threads=2, batch=1, size=config["size"],
                               scope="forward pass only", cpu=cpu_description(), host=platform.platform(),
                               torch=str(torch.__version__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.json")
    parser.add_argument("--manifest", default="data/manifests-v2/splits.csv")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backbone", choices=["mobile", "efficient", "resnet"])
    parser.add_argument("--multimodal", action="store_true", default=None)
    parser.add_argument("--enhanced", action="store_true", default=None)
    parser.add_argument("--ordinal-weight", type=float)
    parser.add_argument("--baseline", choices=["majority", "clinical"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--session-epochs", type=int)
    run(parser.parse_args())

