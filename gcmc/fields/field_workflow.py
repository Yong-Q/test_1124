"""Replay archived CH4 axial GCMC profiles or run and analyze a new field state."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np


HERE = Path(__file__).resolve().parent


def beta_field(z_A, length_A, field):
    z = np.asarray(z_A) % length_A
    potential = np.zeros_like(z, dtype=float)
    well = field["well"]
    if well:
        edge = well["w"] * length_A / 2
        width = length_A / 2 - edge
        potential += well["s"] * np.maximum(0.0, (abs(z - length_A / 2) - edge) / width) ** well["p"]
    for gaussian in field["gaussians"]:
        center = gaussian["mu_fraction"] * length_A
        width = gaussian["sigma_fraction"] * length_A
        potential += gaussian["h"] * np.exp(-0.5 * ((z - center) / width) ** 2)
    return potential


def field_grid(state, bins):
    length = state["box_A"]
    dz = length / bins
    z = (np.arange(bins) + 0.5) * dz
    nodes, weights = np.polynomial.legendre.leggauss(16)
    potential = beta_field(z[:, None] + 0.5 * dz * nodes, length, state["field"]) @ weights / 2
    return z, potential


def rebin(values, bins):
    """Conserve molecule number when regrouping uniform piecewise-constant bins."""
    old = np.linspace(0.0, 1.0, len(values) + 1)
    new = np.linspace(0.0, 1.0, bins + 1)
    overlap = np.minimum(new[1:, None], old[None, 1:]) - np.maximum(new[:-1, None], old[None, :-1])
    return bins * (overlap.clip(0.0) @ values)


def verify(manifest, output):
    reference_path = HERE / "reference.npz"
    if sha256(reference_path.read_bytes()).hexdigest() != manifest["reference_npz_sha256"]:
        raise ValueError("archived reference hash mismatch")
    states = manifest["states"]
    bins = manifest["native_grid"]
    with np.load(reference_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["state_id"], [state["state_id"] for state in states])
        for i, state in enumerate(states):
            length = state["box_A"]
            frames = state["frames"]
            original_bins = state["grid_bins"]
            config = state["field_config_text"].encode()
            if sha256(config).hexdigest() != state["field_config_sha256"]:
                raise ValueError(f"{state['state_id']}: field configuration hash mismatch")
            count = archive["count_per_bin"][i]
            density = count / (frames * length * length * (length / original_bins))
            np.testing.assert_array_equal(density, archive["rho_320_A_minus3"][i])
            reference = rebin(density, bins)
            np.testing.assert_allclose(reference, archive["rho_75_A_minus3"][i], rtol=1e-14, atol=1e-16)
            np.testing.assert_allclose(reference.mean() * length ** 3, state["mean_n"], rtol=1e-14)
            z, potential = field_grid(state, bins)
            np.testing.assert_allclose(potential, archive["beta_v_75"][i], rtol=1e-13, atol=1e-13)
            if output:
                out = output / f"{state['state_id']}.npz"
                with out.open("xb") as stream:
                    np.savez_compressed(stream, z_A=z, beta_v=potential, reference=reference,
                                        reference_original=density, count_per_bin=count,
                                        reference_original_sem=archive["rho_320_sem_A_minus3"][i])
            print(f"{state['state_id']} {state['field_kind']:<8} N={state['mean_n']:9.4f} "
                  f"frames={frames} trials={state['production_trials']}")
    print(f"Verified {len(states)} archived CH4 density profiles.")


def stream_frames(path):
    """Parse little-endian engine COM frames and remove any exact terminal duplicate."""
    last_trial = -1
    previous = None
    with path.open("rb") as stream:
        while header := stream.read(40):
            if len(header) != 40:
                raise ValueError("truncated COM frame header")
            trial, count, length, tracked, recomputed = np.frombuffer(header, dtype="<f8")
            if (not np.isfinite([trial, count, length, tracked, recomputed]).all() or
                    trial < 0 or trial != int(trial) or count < 0 or count != int(count) or
                    count > 1_000_000 or length <= 0):
                raise ValueError("invalid COM frame header")
            payload = stream.read(8 * int(count))
            if len(payload) != 8 * int(count):
                raise ValueError("truncated COM coordinate payload")
            if trial <= last_trial:
                if trial == last_trial and previous == (header, payload) and not stream.read(1):
                    break
                raise ValueError("unordered or unequal duplicate COM record")
            z = np.frombuffer(payload, dtype="<f8")
            if not np.isfinite(z).all() or (z < 0).any() or (z >= length).any():
                raise ValueError("invalid wrapped COM z coordinate")
            last_trial, previous = int(trial), (header, payload)
            yield last_trial, float(length), float(abs(tracked - recomputed)), z


def histogram(state, stream):
    length, bins = state["box_A"], state["grid_bins"]
    count = np.zeros(bins, dtype=np.int64)
    frame_count = 0
    max_drift = 0.0
    numbers = []
    for trial, length_frame, drift, z in stream_frames(stream):
        if abs(length_frame - length) > 1e-8:
            raise ValueError("COM frame box disagrees with field state")
        count += np.histogram(z, bins=bins, range=(0.0, length))[0]
        frame_count += 1
        numbers.append(len(z))
        max_drift = max(max_drift, drift)
    if not frame_count:
        raise ValueError("empty COM stream")
    dz = length / bins
    rho = count / (frame_count * length * length * dz)
    z = (np.arange(bins) + 0.5) * dz
    return {"state_id": state["state_id"], "frames": frame_count, "last_trial": trial,
            "mean_n": float(np.mean(numbers)), "variance_n": float(np.var(numbers)),
            "max_energy_drift_internal": max_drift, "z_A": z.tolist(),
            "beta_v_at_center": beta_field(z, length, state["field"]).tolist(),
            "count_per_bin": count.tolist(), "rho_A_minus3": rho.tolist()}


def write_json(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(state, args):
    target = state["production_trials"] if args.trials is None else args.trials
    warmup = state["warmup_trials"] if args.warmup is None else args.warmup
    stride = state["sample_every_trials"] if args.stride is None else args.stride
    if not (0 < stride <= target < 2 ** 53 and 0 <= warmup < 2 ** 53):
        raise ValueError("require 0 < stride <= trials < 2**53 and 0 <= warmup < 2**53")
    executable = args.engine.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    force_fields = HERE.parent / "force_fields"
    ff_sources = {name: force_fields / name for name in
                  ("force_field.def", "force_field_mixing_rules.def", "pseudo_atoms.def")}
    ff_sources["CH4.def"] = force_fields / "CH4/molecule.def"
    for name, source in ff_sources.items():
        shutil.copyfile(source, out / name)
    config = state["field_config_text"].encode()
    if sha256(config).hexdigest() != state["field_config_sha256"]:
        raise ValueError("field configuration hash mismatch")
    (out / "field_config.txt").write_bytes(config)
    length = state["box_A"]
    template = (HERE / "simulation.input.example").read_text()
    (out / "simulation.input").write_text(template.format(
        production_cycles=target // 20 + 1,
        warmup_cycles=warmup // 20 + 1 if warmup else 0,
        seed=state["seed"], length=length,
        temperature=state["temperature_K"], pressure=state["pressure_Pa"],
    ))
    env = os.environ.copy()
    env.update(CDFT_FIELD_FILE="field_config.txt", CDFT_FIELD_TARGET_TRIALS=str(target),
               CDFT_FIELD_SAMPLE_EVERY=str(stride), CDFT_FIELD_WARMUP_TRIALS=str(warmup))
    write_json(out / "run_input.json", {"state_id": state["state_id"], "target_trials": target,
              "warmup_trials": warmup, "sample_every_trials": stride,
              "field_config_sha256": state["field_config_sha256"],
              "force_fields_sha256": {name: sha256(path.read_bytes()).hexdigest()
                                       for name, path in ff_sources.items()},
              "engine_sha256": sha256(executable.read_bytes()).hexdigest()})
    with (out / "field_stdout.log").open("x") as stdout, (out / "field_stderr.log").open("x") as stderr:
        command = [str(executable)]
        if args.raspa_dir:
            command += ["-d", str(args.raspa_dir.resolve(strict=True))]
        subprocess.run(command, cwd=out, env=env, stdout=stdout, stderr=stderr, check=True)
    profile = histogram(state, out / "field_frames.f64")
    attempted_warmup = re.findall(r"^CDFT_FIELD_WARMUP_ATTEMPTED=(\d+)$",
                                  (out / "field_stderr.log").read_text(), re.MULTILINE)
    if attempted_warmup != [str(warmup)] or profile["last_trial"] != target:
        raise RuntimeError("warmup or production move count differs from the requested target")
    if profile["max_energy_drift_internal"] > 1e-6:
        raise RuntimeError("tracked and recomputed field energies disagree")
    write_json(out / "profile.json", profile)
    print(f'{state["state_id"]}: {profile["frames"]} frames, {target} moves, {out / "profile.json"}')


def main():
    manifest = json.loads((HERE / "states.json").read_text())
    states = {state["state_id"]: state for state in manifest["states"]}
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("verify", help="recompute all 12 profiles from archived histogram counts")
    replay.add_argument("--output", type=Path, help="write regenerated NPZ files into a new directory")
    analyze = commands.add_parser("histogram", help="extract axial density from a native RASPA COM stream")
    analyze.add_argument("case", choices=states)
    analyze.add_argument("stream", type=Path)
    analyze.add_argument("output", type=Path)
    fresh = commands.add_parser("run", help="start a new simulation with the patched RASPA2 field engine")
    fresh.add_argument("case", choices=states)
    fresh.add_argument("engine", type=Path)
    fresh.add_argument("output", type=Path)
    fresh.add_argument("--raspa-dir", type=Path)
    fresh.add_argument("--trials", type=int)
    fresh.add_argument("--warmup", type=int)
    fresh.add_argument("--stride", type=int)
    args = parser.parse_args()
    if args.command == "verify":
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
        verify(manifest, args.output)
    elif args.command == "histogram":
        write_json(args.output, histogram(states[args.case], args.stream))
    else:
        run(states[args.case], args)


if __name__ == "__main__":
    main()
