"""Verify the 3/2-padding Nyquist repair in SpectralDNS-GPU."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np
import torch

from scripts import verification


ROOT = Path(__file__).resolve().parent


def log(message):
    print(message, flush=True)


def run_nyquist(original, repaired, device, destination):
    log("repaired: Nyquist-plane exclusion in 3/2 dealiasing")
    boundary = verification.run_boundary_gate(original, repaired, device)
    verification.write_csv(destination / "nyquist_boundary.csv", boundary)
    fixed = [row for row in boundary if row["operator"] == "candidate_3_2"]
    original_z = [
        row for row in boundary
        if row["operator"] == "original_negative_control_3_2" and row["axis"] == "z"
    ]
    result = {
        "repaired_cases": len(fixed),
        "repaired_passes": sum(row["pass"] for row in fixed),
        "repaired_max_excluded_fraction": max(row["nyquist_fraction_union"] for row in fixed),
        "original_z_cases": len(original_z),
        "original_z_negative_controls": sum(row["negative_control_pass"] for row in original_z),
        "original_z_roundtrip_range": [
            min(row["roundtrip_relative_l2"] for row in original_z),
            max(row["roundtrip_relative_l2"] for row in original_z),
        ],
    }
    log(json.dumps(result))
    passed = (
        len(boundary) == 18
        and result["repaired_passes"] == result["repaired_cases"] == 9
        and result["original_z_cases"] == result["original_z_negative_controls"] == 3
    )
    return result, passed


def run_conservation(stage, implementation, device, destination):
    log(f"{stage}: inviscid energy and helicity conservation")
    timeseries, runs = verification.run_conservation_gate(
        implementation, ROOT / "inputs", device, log,
        run_matrix=[verification.RUN_MATRIX_E11[0]],
    )
    verification.write_csv(destination / "conservation_timeseries.csv", timeseries)
    verification.write_csv(destination / "conservation_summary.csv", runs)
    conservation, = runs
    energy = conservation["max_abs_relative_E_drift"]
    helicity = conservation["max_abs_relative_H_drift"]
    log(f"{stage}: max energy drift={energy:.8g}; max helicity drift={helicity:.8g}; solver pass={conservation['pass']}")
    complete = conservation["completed_steps"] == conservation["required_steps"]
    if stage == "repaired":
        passed = complete and conservation["pass"]
    else:
        passed = (
            complete and not conservation["pass"]
            and energy > verification.THRESHOLDS["e11_energy_drift"]
            and helicity > verification.THRESHOLDS["e11_helicity_drift"]
        )
    return conservation, passed


def run(stage, output, device, cpu_threads, modules_only):
    destination = output / stage
    destination.mkdir(parents=True, exist_ok=False)
    original_root = ROOT / "solver" / "original"
    original = verification.API(original_root, "nyquist_original")
    implementation = original
    if stage == "repaired":
        repaired_root = ROOT / "solver" / "repaired"
        implementation = verification.API(repaired_root, "nyquist_repaired")

    devices = [torch.device("cpu")]
    if device.type == "cuda":
        devices.append(device)
    environment = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cpu_threads": cpu_threads,
        "operator_devices": [str(item) for item in devices],
        "nyquist_device": str(device) if stage == "repaired" else None,
        "trajectory_device": None if modules_only else str(device),
        "thresholds": verification.THRESHOLDS,
    }
    (destination / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")

    log(f"{stage}: dealiased nonlinear term vs. Fourier convolution reference")
    convolution = verification.run_e23_gate(original, implementation, devices)
    verification.write_csv(destination / "direct_convolution.csv", convolution)
    worst_l2 = max(row["reference_relative_l2"] for row in convolution)
    passed = sum(row["pass"] for row in convolution)
    log(f"{stage}: {passed}/{len(convolution)} nonlinear-term reference records passed; max relative L2={worst_l2:.8g}")
    summary = {
        "implementation": stage,
        "scope": "modules" if modules_only else "full",
        "direct_convolution": {"records": len(convolution), "passed": passed, "max_relative_l2": worst_l2},
        "reproduction_pass": len(convolution) == 21 * len(devices) == passed,
    }

    if not modules_only:
        summary["conservation"], conservation_passed = run_conservation(stage, implementation, device, destination)
        summary["reproduction_pass"] &= conservation_passed
    if stage == "repaired":
        summary["nyquist"], nyquist_passed = run_nyquist(original, implementation, device, destination)
        summary["reproduction_pass"] &= nyquist_passed

    (destination / "summary.json").write_text(
        json.dumps(verification.to_builtin(summary), indent=2) + "\n", encoding="utf-8"
    )
    log(f"{stage}: reproduction pass={summary['reproduction_pass']}")
    return summary


def format_convolution(result):
    if result is None:
        return "Not run."
    return (
        f"{result['passed']}/{result['records']} passed. "
        f"Max. relative L2 error: {result['max_relative_l2']:.2e}."
    )


def format_conservation(result):
    if result is None:
        return "Not run."
    status = "Passed" if result["pass"] else "Failed"
    if result["completed_steps"] != result["required_steps"]:
        status = f"Incomplete ({result['completed_steps']}/{result['required_steps']} steps)"
    return (
        f"{status}. Max. relative drift: energy {result['max_abs_relative_E_drift']:.2e}, "
        f"helicity {result['max_abs_relative_H_drift']:.2e}."
    )


def format_table_r1(original, repaired):
    original_nyquist = repaired_nyquist = "Not run."
    nyquist = repaired.get("nyquist")
    if nyquist is not None:
        original_nyquist = (
            f"{nyquist['original_z_negative_controls']}/{nyquist['original_z_cases']} "
            "z-targeted cases exposed the defect."
        )
        repaired_nyquist = (
            f"{nyquist['repaired_passes']}/{nyquist['repaired_cases']} passed. "
            f"Max. excluded-plane residual fraction: {nyquist['repaired_max_excluded_fraction']:.3g}."
        )

    rows = [
        ("Dealiased nonlinear term vs. Fourier convolution reference", format_convolution(original.get("direct_convolution")),
         format_convolution(repaired.get("direct_convolution"))),
        ("Nyquist-plane exclusion in 3/2 dealiasing", original_nyquist, repaired_nyquist),
        ("Inviscid energy and helicity conservation", format_conservation(original.get("conservation")),
         format_conservation(repaired.get("conservation"))),
    ]
    lines = [
        "Table R1. Verification results for the 3/2-padding case study.",
        "",
        "| Check | Original implementation | Repaired implementation |",
        "| --- | --- | --- |",
    ]
    lines.extend(f"| {check} | {before} | {after} |" for check, before, after in rows)
    thresholds = verification.THRESHOLDS
    lines.extend(["", f"Nonlinear-term reference tolerance (relative L2): {thresholds['e23_reference_relative_l2']:.0e}."])
    conservation = original.get("conservation") or repaired.get("conservation")
    if conservation is not None:
        lines.append(
            f"Conservation run: {conservation['N']}^3 grid, dt={conservation['dt']:g}, "
            f"T={conservation['T']:g}, RK4 on {conservation['device']}. "
            f"Drift tolerances: energy {thresholds['e11_energy_drift']:.0e}, "
            f"helicity {thresholds['e11_helicity_drift']:.0e}."
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Write to a new directory.")
    parser.add_argument("--stage", choices=("all", "original", "repaired"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--modules-only", action="store_true", help="Run the nonlinear-term reference and Nyquist-plane exclusion checks.")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a CPU-only run.")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive.")
    torch.set_num_threads(args.cpu_threads)
    stages = ("original", "repaired") if args.stage == "all" else (args.stage,)
    device = torch.device(args.device)
    summaries = {
        stage: run(stage, args.output, device, args.cpu_threads, args.modules_only)
        for stage in stages
    }
    table = format_table_r1(summaries.get("original", {}), summaries.get("repaired", {}))
    table_path = args.output / "table_r1.md"
    table_path.write_text(table, encoding="utf-8")
    log(f"\n{table}\nSaved Table R1 to {table_path}")
    return 0 if all(summary["reproduction_pass"] for summary in summaries.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

