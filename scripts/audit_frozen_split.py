"""Recompute pair edges and component diagnostics without changing the split."""
import itertools
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts/mpl").resolve()))

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from retinaiq.preflight import verify  # noqa: E402


def main():
    raw = Path("data/raw")
    root = Path("data/manifests")
    frame = verify(raw, root / "splits.csv", root / "checksums.json").set_index("id_code")
    recorded = json.loads((root / "duplicates.json").read_text())
    entries = list(frame[["sha256", "pixel_sha256", "phash"]].itertuples())
    pairs = {"exact": [], "near": []}
    for left, right in itertools.combinations(entries, 2):
        if left.sha256 == right.sha256 or left.pixel_sha256 == right.pixel_sha256:
            pairs["exact"].append((left.Index, right.Index))
        elif (int(left.phash) ^ int(right.phash)).bit_count() <= 6:
            pairs["near"].append((left.Index, right.Index))
    for kind, edges in pairs.items():
        assert {frozenset(pair) for pair in edges} == {frozenset(pair) for pair in recorded[kind]}
        assert all(frame.at[a, "group"] == frame.at[b, "group"] for a, b in edges)
    groups = frame.groupby("group")
    sizes = groups.size().sort_values(ascending=False)
    mixed = groups.diagnosis.nunique().loc[lambda item: item > 1].index
    largest = frame[frame.group == sizes.index[0]]
    hashes = [int(value) for value in largest.phash]
    diam = max((a ^ b).bit_count() for a, b in itertools.combinations(hashes, 2))
    def distance(pair):
        return (int(frame.at[pair[0], "phash"]) ^ int(frame.at[pair[1], "phash"])).bit_count()

    example_pairs = [
        min((pair for pair in pairs["near"] if frame.at[pair[0], "diagnosis"] ==
             frame.at[pair[1], "diagnosis"]), key=distance),
        max((pair for pair in pairs["near"] if frame.at[pair[0], "diagnosis"] !=
             frame.at[pair[1], "diagnosis"]), key=distance),
    ]
    out = Path("artifacts/pretraining")
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    examples = []
    for axes_row, (a, b) in zip(axes, example_pairs):
        distance = (int(frame.at[a, "phash"]) ^ int(frame.at[b, "phash"])).bit_count()
        examples.append(dict(ids=[a, b], distance=distance,
                             grades=[int(frame.at[i, "diagnosis"]) for i in (a, b)]))
        for axis, sample in zip(axes_row, (a, b)):
            with Image.open(raw / "train_images" / frame.at[sample, "file"]) as image:
                image.thumbnail((500, 500))
                axis.imshow(image)
            axis.set_title(f"{sample}\nGrade {frame.at[sample, 'diagnosis']} · distance {distance}")
            axis.axis("off")
    fig.savefig(out / "near-pair-comparisons.png", dpi=125)
    plt.close(fig)
    result = dict(groups=len(sizes), duplicate_groups=int((sizes > 1).sum()),
                  singletons=int((sizes == 1).sum()), largest_group=int(sizes.iloc[0]),
                  largest_grades=dict(Counter(largest.diagnosis)), largest_group_hash_diameter=diam,
                  conflicting_groups=len(mixed), conflicting_images=int(sizes.loc[mixed].sum()),
                  conflicting_exact_pairs=int(sum(frame.at[a, "diagnosis"] != frame.at[b, "diagnosis"]
                                              for a, b in pairs["exact"])),
                  conflicting_near_pairs=int(sum(frame.at[a, "diagnosis"] != frame.at[b, "diagnosis"]
                                             for a, b in pairs["near"])),
                  exact_pairs=len(pairs["exact"]), near_pairs=len(pairs["near"]),
                  examples=examples)
    (out / "split-audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
