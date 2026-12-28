"""Run the supplied SSCR scripts in an isolated output folder and check their CSVs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCRIPTS = ["sscr_checks.py", "exact_quantities.py", "community_quantities.py",
           "two_answers.py", "closed_form_audit.py"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "output" / "sscr_analysis")
    parser.add_argument("--figures", action="store_true")
    parser.add_argument("--descriptive-only", action="store_true",
                        help="Check deterministic tables using supplied placebo summaries")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(HERE) or HERE.is_relative_to(output):
        parser.error("Output must be separate from the deposited analysis directory")
    stage = output / "analysis"
    results = stage / "results"
    results.mkdir(parents=True, exist_ok=True)
    report_path = output / "analysis_verification.json"
    report_path.unlink(missing_ok=True)
    environment = os.environ.copy()
    environment["MPLCONFIGDIR"] = str(output / "matplotlib")
    sources = [*SCRIPTS, "audit_hybrid_weights.py", "make_figures.py"]
    source_hashes = {}
    for name in sources:
        source = HERE / name
        shutil.copy2(source, stage / name)
        source_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    expected = HERE / "results"
    seeds = ["similarity_spread.csv"]
    generated = []
    if args.descriptive_only:
        seeds += ["descriptive.csv", "positive_baseline.csv", "activity_stratified_placebo.csv"]
    for name in seeds:
        shutil.copy2(expected / name, results / name)
    for name in SCRIPTS:
        if args.descriptive_only and name == "sscr_checks.py":
            continue
        print(f"Running {name}", flush=True)
        log_path = output / f"{Path(name).stem}.log"
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(stage / name), str(REPO)],
                           cwd=REPO, env=environment, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        generated.append(name)

    checks = []
    for path in sorted(expected.glob("*.csv")):
        if path.name in seeds:
            continue
        actual = pd.read_csv(results / path.name)
        reference = pd.read_csv(path)
        pd.testing.assert_frame_equal(actual, reference, check_dtype=False, rtol=1e-8, atol=1e-10)
        checks.append({"file": path.name, "rows": len(actual), "status": "passed"})
    # The spread table is an extract of the original encoder audit.
    spread = pd.read_csv(expected / "similarity_spread.csv")
    encoders = pd.read_csv(REPO / "materials" / "results" / "encoder_anisotropy.csv")
    match = encoders.loc[encoders.encoder.eq("Qwen3")].reset_index(drop=True)
    columns = list(spread.columns)
    pd.testing.assert_frame_equal(spread, match[columns], check_dtype=False, rtol=1e-8, atol=1e-10)
    report = {"scripts_run": generated, "supplied_summary_files": seeds,
              "source_sha256": source_hashes, "checks": checks,
              "similarity_spread_source_check": "passed"}
    if args.figures:
        subprocess.run([sys.executable, str(stage / "make_figures.py"), str(REPO)],
                       cwd=REPO, env=environment, check=True)
    report["figures_generated"] = args.figures
    temporary = report_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(f"Verified {len(checks)} regenerated CSV files. Report: {output / 'analysis_verification.json'}")


if __name__ == "__main__":
    main()
