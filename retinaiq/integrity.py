"""Version 2 duplicate evidence and supervised split construction."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from retinaiq.images import decode
from retinaiq.preflight import V1_SHA
from retinaiq.study import digest, partition

SIZE = 128
SSIM_MIN = .92
EDGE_MIN = .88
MAX_SHIFT = 7
RADII = (0, 2, 4, 6)


def components(ids, edges):
    parent = dict(zip(ids, ids))

    def root(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for left, right in edges:
        a, b = sorted((root(left), root(right)))
        parent[b] = a
    return {key: root(key) for key in ids}


def thumbnail(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return gray


def normalized_image(gray):
    values = gray[24:-24, 24:-24]
    low, high = np.percentile(values, [5, 95])
    return np.clip((gray.astype(np.float32) - low) / max(high-low, 1), 0, 1).astype(np.float32)


def local_ssim(a, b, valid):
    blur = lambda image: cv2.GaussianBlur(image, (11, 11), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb = blur(a*a)-ma*ma, blur(b*b)-mb*mb
    covariance = blur(a*b)-ma*mb
    ratio = (2*ma*mb+.01**2)*(2*covariance+.03**2)/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))
    return float(np.mean(ratio[valid]))


def gradient(image):
    return cv2.Laplacian(cv2.GaussianBlur(image, (5, 5), 1), cv2.CV_32F)


def compare(a, b, ga, gb, window, interior):
    shift, _ = cv2.phaseCorrelate(ga * window, gb * window)
    offsets = [(0., 0.)]
    if np.isfinite(shift).all() and 1 < max(map(abs, shift)) <= MAX_SHIFT:
        offsets.append(shift)
    results = []
    for dx, dy in offsets:
        matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned = b if dx == dy == 0 else cv2.warpAffine(b, matrix, (SIZE, SIZE))
        aligned_edges = gb if dx == dy == 0 else cv2.warpAffine(gb, matrix, (SIZE, SIZE))
        x, y = ga[interior], aligned_edges[interior]
        denom = float(np.linalg.norm(x)*np.linalg.norm(y))
        correlation = float(x @ y / denom) if denom > 1e-6 else 0.
        score = local_ssim(a, aligned, interior)
        results.append((score, correlation, float(dx), float(dy)))
    return max(results, key=lambda item: (item[0] >= SSIM_MIN and item[1] >= EDGE_MIN,
                                          min(item[0]/SSIM_MIN, item[1]/EDGE_MIN)))


def image_cache(frame, raw, out):
    cache = out / "thumbnails-v1-order.npz"
    files = frame.file.to_numpy(dtype=str)
    source = frame.sha256.to_numpy(dtype=str)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if not np.array_equal(files, saved["files"]) or not np.array_equal(source, saved["source"]):
                raise ValueError("Thumbnail order or source checksum changed")
            if any(digest(raw / "train_images" / name) != checksum
                   for name, checksum in zip(files, source)):
                raise ValueError("Raw image changed since the thumbnail cache was built")
            return saved["gray"]
    gray = np.empty((len(files), SIZE, SIZE), dtype=np.uint8)
    for i, name in enumerate(files):
        path = raw / "train_images" / name
        if digest(path) != source[i]:
            raise ValueError(f"Raw file changed: {name}")
        gray[i] = thumbnail(decode(path))
        if (i+1) % 500 == 0:
            print(f"Decoded and hashed {i+1} images", flush=True)
    pending = cache.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, gray=gray, files=files, source=source)
    pending.replace(cache)
    return gray


def investigate(frame, gray):
    exact, candidates = [], []
    entries = list(frame.itertuples(index=False))
    for (i, a), (j, b) in itertools.combinations(enumerate(entries), 2):
        file_match = a.sha256 == b.sha256
        pixels_match = a.pixel_sha256 == b.pixel_sha256 and (a.width, a.height) == (b.width, b.height)
        if file_match or pixels_match:
            exact.append(dict(left=a.id_code, right=b.id_code, file_match=file_match,
                              pixel_match=pixels_match, left_grade=a.diagnosis, right_grade=b.diagnosis))
        else:
            distance = (int(a.phash) ^ int(b.phash)).bit_count()
            if distance <= RADII[-1]:
                candidates.append((i, j, distance))
    print(f"Scoring {len(candidates)} candidate pairs", flush=True)
    images = np.stack([normalized_image(image) for image in gray])
    gradients = np.stack([gradient(image) for image in images])
    grid = np.arange(SIZE) - (SIZE-1)/2
    interior = grid[:, None]**2 + grid[None, :]**2 <= (SIZE*.32)**2
    window = cv2.createHanningWindow((SIZE, SIZE), cv2.CV_32F)
    matches = []
    for i, j, distance in candidates:
        score, corr, dx, dy = compare(images[i], images[j], gradients[i], gradients[j], window, interior)
        matches.append(dict(left=entries[i].id_code, right=entries[j].id_code, distance=distance,
                            ssim=score, gradient_correlation=corr, dx=dx, dy=dy,
                            accepted=score >= SSIM_MIN and corr >= EDGE_MIN,
                            left_grade=entries[i].diagnosis, right_grade=entries[j].diagnosis))
    return pd.DataFrame(exact), pd.DataFrame(matches)


def assign(frame, exact, near, seed):
    exact_groups = components(frame.id_code, exact[["left", "right"]].itertuples(index=False, name=None))
    all_groups = components(frame.id_code, pd.concat([exact, near])[["left", "right"]].itertuples(index=False, name=None))
    ranked = frame.copy()
    ranked["v1_split"] = ranked.split
    ranked["exact_group"] = ranked.id_code.map(exact_groups)
    ranked["group"] = ranked.id_code.map(all_groups)
    conflict = ranked.groupby("exact_group").diagnosis.nunique().loc[lambda x: x > 1].index
    is_conflict = ranked.exact_group.isin(conflict)
    # Quarantine whole components when exact or corroborated near copies disagree.
    adjacent = ranked.group.isin(ranked.loc[is_conflict, "group"])
    all_conflicts = ranked.groupby("group").diagnosis.nunique().loc[lambda x: x > 1].index
    quarantine = ranked.group.isin(all_conflicts)
    ranked["exclusion_reason"] = np.select(
        [is_conflict, adjacent, quarantine],
        ["conflicting_exact_labels", "verified_connection_to_conflicting_exact_group",
         "conflicting_verified_near_labels"], default="")
    kept = partition(ranked.loc[~quarantine].reset_index(drop=True), seed)
    excluded = ranked.loc[quarantine].copy()
    excluded["split"] = "quarantine"
    return pd.concat([kept, excluded]).sort_values("id_code").reset_index(drop=True)


def distributions(frame):
    return pd.crosstab(frame.split, frame.diagnosis).reindex(columns=range(5), fill_value=0).to_dict(orient="index")


def build(v1, raw, out, evidence, seed):
    cv2.setNumThreads(1)
    if digest(v1) != V1_SHA:
        raise ValueError("The integrity study must start from the frozen v1 manifest")
    out.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(v1, dtype={"id_code": str, "group": str}, keep_default_na=True)
    gray = image_cache(frame, raw, evidence)
    exact, near = investigate(frame, gray)
    confirmed = near[near.accepted].copy()
    assigned = assign(frame, exact, confirmed, seed)
    assert assigned.equals(assign(frame, exact, confirmed, seed))
    assert len(assigned) == len(frame) and assigned.id_code.is_unique
    assert assigned.groupby("group").split.nunique().max() == 1
    kept = assigned[assigned.split != "quarantine"]
    assert kept.groupby("exact_group").diagnosis.nunique().max() == 1
    assert kept.groupby("group").diagnosis.nunique().max() == 1
    assigned.to_csv(out / "splits.csv", index=False)
    assigned.loc[assigned.split == "quarantine"].to_csv(out / "quarantine.csv", index=False)
    exact.to_csv(out / "exact-pairs.csv", index=False)
    confirmed.to_csv(out / "verified-near-pairs.csv", index=False)
    near.to_csv(evidence / "candidate-scores.csv", index=False)
    scans = {}
    for radius in RADII:
        edges = near[near.distance <= radius]
        scans[radius] = {}
        for name, selected in [("hash_only", edges), ("verified", edges[edges.accepted])]:
            graph = components(frame.id_code, pd.concat([exact, selected])[["left", "right"]].itertuples(index=False, name=None))
            sizes = pd.Series(graph).value_counts()
            scans[radius][name] = {"near_edges": len(selected), "components": len(sizes),
                                   "largest": int(sizes.max())}
    conflicts = exact[exact.left_grade != exact.right_grade]
    clinical = kept.loc[kept.split == "train", ["age", "hba1c"]]
    from retinaiq.models import fit_clinical
    scaler = fit_clinical(clinical)
    (out / "clinical-scaler.json").write_text(json.dumps(scaler, indent=2))
    report = dict(version="v2", seed=seed, rows=len(assigned), eligible=len(kept), v1_sha=digest(v1),
                  manifest_sha=digest(out / "splits.csv"), v1_distribution=distributions(frame),
                  splits=distributions(assigned), quarantine=assigned.exclusion_reason.replace("", "included").value_counts().to_dict(),
                  exact_pairs=len(exact), file_match_pairs=int(exact.file_match.sum()),
                  pixel_only_pairs=int((~exact.file_match & exact.pixel_match).sum()),
                  conflicting_exact_pairs=len(conflicts), conflicting_file_pairs=int(conflicts.file_match.sum()),
                  conflicting_pixel_only_pairs=int((~conflicts.file_match & conflicts.pixel_match).sum()),
                  unique_direct_conflict_images=len(set(conflicts.left) | set(conflicts.right)),
                  conflicting_exact_groups=assigned.loc[assigned.exclusion_reason == "conflicting_exact_labels", "exact_group"].nunique(),
                  conflicting_verified_near_pairs=int((confirmed.left_grade != confirmed.right_grade).sum()),
                  conflicting_verified_near_groups=assigned.loc[
                      assigned.exclusion_reason == "conflicting_verified_near_labels", "group"].nunique(),
                  clinical_missing_train=clinical.isna().sum().to_dict(),
                  threshold_scan=scans, policy=dict(max_phash=6, ssim_min=SSIM_MIN, edge_min=EDGE_MIN, max_shift=MAX_SHIFT))
    (out / "audit.json").write_text(json.dumps(report, indent=2, default=int))
    print(json.dumps(report, indent=2, default=int), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", type=Path, default=Path("data/manifests/splits.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/manifests-v2"))
    parser.add_argument("--evidence", type=Path, default=Path("artifacts/integrity-v2"))
    parser.add_argument("--seed", type=int, default=41)
    build(**vars(parser.parse_args()))
