#!/usr/bin/env python3
"""Run one homogeneous RASPA2 GCMC state with exact-trial COM sampling."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys


FORCE_FIELDS = Path(__file__).resolve().parents[1] / "force_fields"
# Default temperature [K], L [Å], LJ cutoff [Å], activity scale sigma [Å].
MODELS = {"CH4": (285.846, 37.2, 12.0, 3.72), "C2H4": (423.51, 39.6, 10.0, 3.96)}
HEADER = struct.Struct("<8d")
XYZ = struct.Struct("<3d")


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def simulation_input(species, temperature, box, cutoff, fugacity, seed, warmup, production):
    # The patch stops at the trial limits. These cycle counts are upper bounds.
    return f"""SimulationType MonteCarlo
NumberOfCycles {production + 1}
NumberOfInitializationCycles {warmup + 1}
PrintEvery 100000
RandomSeed {seed}
RestartFile no
Forcefield Local
CutOffVDW {cutoff:.16g}
ChargeMethod None
Box 0
BoxLengths {box:.16g} {box:.16g} {box:.16g}
CutOffChargeCharge {cutoff:.16g}
ExternalTemperature {temperature:.16g}
ExternalPressure {fugacity:.16g}
Component 0 MoleculeName {species}
 MoleculeDefinition Local
 FugacityCoefficient 1.0
 TranslationProbability 0.4
 RandomTranslationProbability 0.1
 RotationProbability 0.3
 SwapProbability 0.2
 CreateNumberOfMolecules 0
"""


def validate_frames(path, box, temperature, production, stride):
    frames = last_n = 0
    frames_sha256 = hashlib.sha256()
    with path.open("rb") as source:
        for trial in range(stride, production + stride, stride):
            expected_trial = min(trial, production)
            raw = source.read(HEADER.size)
            if len(raw) != HEADER.size:
                raise ValueError(f"Missing or truncated COM frame at trial {expected_trial}")
            step, n, lx, ly, lz, temp, spare1, spare2 = HEADER.unpack(raw)
            if (
                step != expected_trial
                or not n.is_integer() or not 0 <= n <= 2**31 - 1
                or not all(math.isclose(v, box, rel_tol=2e-12) for v in (lx, ly, lz))
                or not math.isclose(temp, temperature, rel_tol=2e-12)
                or spare1 != 0 or spare2 != 0
            ):
                raise ValueError(f"Invalid COM frame header at trial {expected_trial}")
            last_n = int(n)
            data_size = XYZ.size * last_n
            if data_size > os.fstat(source.fileno()).st_size - source.tell():
                raise ValueError(f"Truncated COM positions at trial {expected_trial}")
            data = source.read(data_size)
            for x, y, z in XYZ.iter_unpack(data):
                if not (0 <= x < lx + 1e-9 and 0 <= y < ly + 1e-9 and 0 <= z < lz + 1e-9):
                    raise ValueError(f"Invalid COM coordinate at trial {expected_trial}")
            frames_sha256.update(raw)
            frames_sha256.update(data)
            frames += 1
        if source.read(1):
            raise ValueError("Unexpected data after the final COM frame")
    return {"frames": frames, "last_trial": production, "last_n": last_n,
            "frames_sha256": frames_sha256.hexdigest()}


def run(args, parser):
    default_temp, default_box, cutoff, sigma_ref = MODELS[args.species]
    temperature = default_temp if args.temperature_k is None else args.temperature_k
    box = default_box if args.box_a is None else args.box_a
    if not (math.isfinite(temperature) and temperature > 0):
        parser.error("temperature must be finite and positive")
    if not (math.isfinite(box) and box > 2 * cutoff):
        parser.error(f"box edge must be greater than twice the cutoff ({2 * cutoff:g} Å)")
    if not (0 <= args.warmup_trials < 2**53 and 0 < args.production_trials < 2**53):
        parser.error("use nonnegative warmup and positive production trials, both below 2**53")
    if not (0 < args.sample_every < 2**53):
        parser.error("sample stride must be positive and below 2**53")
    if not (1 <= args.seed < 2**64):
        parser.error("seed must be a positive 64-bit unsigned integer")
    fugacity = args.fugacity_pa
    if args.beta_mu_star is not None:
        try:
            fugacity = 1.380649e-23 * temperature * 1e30 * math.exp(args.beta_mu_star) / sigma_ref**3
        except OverflowError:
            parser.error("reduced chemical potential yields an unrepresentable fugacity")
    if not (math.isfinite(fugacity) and fugacity > 0):
        parser.error("fugacity must be finite and positive")
    if sys.byteorder != "little":
        parser.error("the bundled RASPA2 patch requires a little-endian host")
    engine = args.engine.resolve()
    if not engine.is_file() or not os.access(engine, os.X_OK):
        parser.error(f"RASPA2 engine is not an executable file: {engine}")
    if args.raspa_dir is None:
        parser.error("pass --raspa-dir or set RASPA_DIR to the RASPA2 installation prefix")
    raspa_dir = args.raspa_dir.resolve()
    if not (raspa_dir / "share/raspa").is_dir():
        parser.error(f"RASPA2 data directory not found: {raspa_dir / 'share/raspa'}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = {
        f"{args.species}.def": FORCE_FIELDS / args.species / "molecule.def",
        **{name: FORCE_FIELDS / name for name in (
            "pseudo_atoms.def", "force_field_mixing_rules.def", "force_field.def")},
    }
    for name, source in inputs.items():
        shutil.copyfile(source, output / name)
    config = output / "simulation.input"
    config.write_text(simulation_input(
        args.species, temperature, box, cutoff, fugacity, args.seed,
        args.warmup_trials, args.production_trials), encoding="ascii")
    case = {
        "species": args.species, "temperature_K": temperature, "box_A": box,
        "cutoff_A": cutoff, "sigma_ref_A": sigma_ref, "beta_mu_star": args.beta_mu_star,
        "fugacity_Pa": fugacity, "seed": args.seed, "engine_sha256": sha256(engine),
        "warmup_trials": args.warmup_trials, "production_trials": args.production_trials,
        "sample_every": args.sample_every, "coords": "molecular COM, Å",
        "inputs_sha256": {name: sha256(output / name) for name in (*inputs, config.name)},
    }
    (output / "case.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")

    env = dict(os.environ, RASPA_DIR=str(raspa_dir),
               CDFT_BULK_WARMUP_TRIALS=str(args.warmup_trials),
               CDFT_BULK_TARGET_TRIALS=str(args.production_trials),
               CDFT_BULK_SAMPLE_EVERY=str(args.sample_every))
    with (output / "raspa.stdout.log").open("xb") as stdout, (output / "raspa.stderr.log").open("xb") as stderr:
        subprocess.run([str(engine), "-d", str(raspa_dir)], cwd=output, env=env,
                       stdout=stdout, stderr=stderr, check=True)

    stderr = (output / "raspa.stderr.log").read_text(encoding="utf-8", errors="replace")
    for name, count in (("WARMUP", args.warmup_trials), ("PRODUCTION", args.production_trials)):
        if re.findall(rf"^CDFT_BULK_{name}_ATTEMPTED=(\d+)$", stderr, re.MULTILINE) != [str(count)]:
            raise ValueError(f"Engine did not report exactly {count} attempted {name.lower()} moves")
    result = validate_frames(output / "com-frames.f64", box, temperature,
                             args.production_trials, args.sample_every)
    restarts = list((output / "Restart/System_0").glob("restart_*"))
    if len(restarts) != 1:
        raise ValueError("Expected exactly one terminal RASPA2 restart")
    terminal = restarts[0]
    component = re.search(r"^Components:\s+\d+\s+\(Adsorbates\s+(\d+),",
                          terminal.read_text(encoding="utf-8"), re.MULTILINE)
    if component is None or int(component[1]) != result["last_n"]:
        raise ValueError("Terminal restart and final COM frame disagree on molecule count")
    result["terminal_restart_sha256"] = sha256(terminal)
    marker = output / ".bulk_complete.json.tmp"
    marker.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    marker.rename(output / "bulk_complete.json")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", choices=MODELS, required=True)
    parser.add_argument("--temperature-k", type=float, help="default is 1.5 times the model critical temperature")
    parser.add_argument("--box-a", type=float, help="cubic box edge in Å, default is 10 reference diameters")
    activity = parser.add_mutually_exclusive_group(required=True)
    activity.add_argument("--fugacity-pa", type=float)
    activity.add_argument("--beta-mu-star", type=float)
    parser.add_argument("--warmup-trials", type=int, required=True)
    parser.add_argument("--production-trials", type=int, required=True)
    parser.add_argument("--sample-every", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--engine", type=Path, required=True, help="RASPA2 simulate with the bundled COM patch")
    parser.add_argument("--raspa-dir", type=Path, default=os.environ.get("RASPA_DIR"))
    parser.add_argument("--output", type=Path, required=True, help="path to a new case directory")
    args = parser.parse_args()
    try:
        run(args, parser)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Bulk GCMC failed: {exc}\n")


if __name__ == "__main__":
    main()
