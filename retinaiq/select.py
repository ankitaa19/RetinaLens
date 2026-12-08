"""Compare validation candidates under a documented CPU budget."""
import argparse
import json
from pathlib import Path


def main(runs, out, max_p95_ms):
    reports = [json.loads(path.read_text()) for path in runs.glob("*/validation.json")]
    candidates = [row for row in reports if row["phase"] == "validation" and row.get("cpu_p95_ms") is not None]
    if not candidates:
        raise SystemExit("No full CNN candidates available")
    if len({(row["split_sha"], row["hardware"], json.dumps(row["benchmark"], sort_keys=True))
            for row in candidates}) != 1:
        raise SystemExit("Align splits, CPU hardware and benchmark settings before comparing candidates")
    eligible = [row for row in candidates if row["cpu_p95_ms"] <= max_p95_ms and row["after"]["qwk"] is not None]
    if not eligible:
        raise SystemExit("No candidate meets the configured p95 latency budget")
    selected = max(eligible, key=lambda row: (
        row["after"]["qwk"], row["after"]["referable_recall"], row["after"]["macro_recall"],
        -row["after"]["ece"], -row["cpu_p95_ms"]))
    result = {"candidate": str(runs / selected["version"]), "version": selected["version"],
              "cpu_p95_budget_ms": max_p95_ms, "cpu_p95_ms": selected["cpu_p95_ms"],
              "validation_qwk": selected["after"]["qwk"],
              "validation_referable_recall": selected["after"]["referable_recall"],
              "selection": "CPU budget, then QWK, referable recall, macro recall, ECE and p95 latency"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/selection.json"))
    parser.add_argument("--max-p95-ms", type=float, default=100.)
    main(**vars(parser.parse_args()))
