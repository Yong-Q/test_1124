"""Grand-canonical planar Picard solver for existing CH4 SOG functionals."""

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


LIBRARY = Path(__file__).resolve().parent.parent / "ch4_sog_low_k"


def solve(excess, potential, beta_mu, bulk, steps):
    # Bulk-reservoir Boltzmann initialization is computed from independent
    # uniform training states. The ideal-gas curve is stored as a baseline.
    guess = bulk*torch.exp(-potential)
    ideal = torch.exp(beta_mu-potential)
    q = guess.clamp_min(1.e-30)
    history = []
    damping = .2

    def value(density):
        with torch.enable_grad():
            x = density.detach().requires_grad_()
            excess_value = excess(x)
            dx, = torch.autograd.grad(excess_value,x)
        c1 = -dx.detach()*len(density)
        logq = density.clamp_min(1.e-30).log()
        grand = excess_value.detach().double()+(density.double()*(logq-1+potential-beta_mu)).mean()
        return grand,c1

    energy,c1 = value(q)
    status = 'iteration_limit'
    for it in range(steps+1):
        logq = q.clamp_min(1.e-30).log()
        target_log = beta_mu-potential+c1
        residual = logq-target_log
        gap = float((q*residual.square()).sum().div(q.sum().clamp_min(1.e-20)).sqrt())
        history.append([it,float(energy),gap,float(q.mean()*1000.)])
        if not np.isfinite(history[-1]).all():
            status = 'nonfinite'
            break
        if gap<2.e-3:
            status = 'converged'
            break
        if it==steps:
            break
        target = target_log.clamp(-69.,9.).exp()
        direction = target-q
        slope = float((residual*direction).mean())
        for _ in range(24):
            trial = q+damping*direction
            trial_energy,trial_c1 = value(trial)
            allowance = 8.e-8*max(1.,abs(float(energy)))
            if torch.isfinite(trial_energy) and trial_energy <= energy+min(0.,slope)*1.e-4*damping+allowance:
                q,energy,c1 = trial,trial_energy,trial_c1
                damping = min(.75,1.25*damping)
                break
            damping *= .5
        else:
            status = 'line_search'
            break
    return tuple(x.detach().cpu().numpy() for x in (guess,ideal,q)), np.array(history),status

def density_excess(model, box, side):
    wave = 2 * torch.pi * torch.fft.rfftfreq(side, d=box / side, dtype=torch.float64)
    return lambda q: model.energy(q, wave)


def xi_excess(model, box, side):
    from fixed_kernel import transform

    wave = 2 * torch.pi * torch.fft.rfftfreq(side, d=box / side, dtype=torch.float64)
    directions = np.zeros((len(wave), 3), dtype=int)
    directions[:, 2] = np.arange(len(wave))
    kernel = torch.as_tensor(transform(directions, box, side) / (box / 10.)**3)

    def excess(q):
        marks = torch.fft.irfft(torch.fft.rfft(q)[:, None, None] * kernel, n=side, dim=0)
        return model(marks, wave)

    return excess


def load_model(path, kind, factory):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if "state" in checkpoint:
        if checkpoint.get("model", kind) != kind or checkpoint.get("domain", "CH4-GCMC") != "CH4-GCMC":
            raise ValueError(f"{path} does not contain {kind} weights for CH4 GCMC")
        state = checkpoint["state"]
    else:
        state = checkpoint

    if factory:
        module, sep, name = factory.partition(":")
        if not sep or not module or not name:
            raise ValueError("--factory must be module:function")
        model = getattr(importlib.import_module(module), name)(state)
    elif kind == "density_sog":
        from density_sog import build_from_state

        model = build_from_state(state)
    else:
        from xi_sog import XiSOG

        keys = ("axis", "kernel_norm", "sigma3", "mean", "std", "power_scale")
        model = XiSOG(*(state[key] for key in keys))
    model.load_state_dict(state)
    return model.double().eval().requires_grad_(False)


def profiles(path):
    with np.load(path, allow_pickle=False) as f:
        potential = np.asarray(f["beta_v"], dtype=float)
        if potential.ndim not in (1, 2):
            raise ValueError("beta_v must be a profile or a matrix of profiles")
        potential = np.atleast_2d(potential)
        case_count, size = potential.shape
        values = [np.broadcast_to(np.asarray(f[key], dtype=float), (case_count,))
                  for key in ("box_A", "beta_mu_star", "bulk_reduced")]
        cases = np.broadcast_to(f["state_id"] if "state_id" in f else np.arange(case_count),
                                (case_count,))
    if not case_count or size < 3 or not all(np.isfinite(x).all() for x in [potential, *values]):
        raise ValueError("Provide finite case data and at least three axial cells")
    if np.any(values[0] <= 0) or np.any(values[2] <= 0):
        raise ValueError("Box lengths and reduced bulk densities must be positive")
    return cases.astype(str), potential, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("density_sog", "xi_sog"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path, help="new directory for profiles and convergence")
    parser.add_argument("--factory", help="user module:function that constructs the model from state")
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    if args.model == "xi_sog" or not args.factory:
        sys.path.insert(0, str(LIBRARY))
    model = load_model(args.weights, args.model, args.factory)
    cases, potential, (boxes, mu, bulk) = profiles(args.inputs)
    args.output.mkdir(parents=True, exist_ok=False)
    make_excess = density_excess if args.model == "density_sog" else xi_excess
    cached = {}
    with (args.output / "summary.jsonl").open("x", encoding="utf-8") as summary:
        for i, case in enumerate(cases):
            box, side = float(boxes[i]), potential.shape[1]
            sigma3 = (box / 10.)**3
            if args.model == "xi_sog" and not np.isclose(float(model.sigma3), sigma3):
                raise ValueError(f"{case}: checkpoint and input use different sigma cubed")
            if box not in cached:
                cached[box] = make_excess(model, box, side)
            reduced, history, status = solve(cached[box], torch.from_numpy(potential[i]),
                                             float(mu[i]), float(bulk[i]), args.steps)
            initial, ideal, final = (q / sigma3 for q in reduced)
            filename = f"{i:03d}.npz"
            np.savez_compressed(args.output / filename, state_id=case,
                                box_A=box, beta_mu_star=mu[i], bulk_reduced=bulk[i],
                                z_A=(np.arange(side)+.5)*box/side, beta_v=potential[i],
                                initial_A3=initial, ideal_A3=ideal, final_A3=final, history=history)
            row = dict(state_id=case, file=filename, status=status, steps=int(history[-1, 0]),
                       el_residual=float(history[-1, 2]) if np.isfinite(history[-1, 2]) else None,
                       number=float(final.mean()*box**3) if np.isfinite(final).all() else None)
            line = json.dumps(row, allow_nan=False)
            summary.write(line + "\n")
            summary.flush()
            print(line, flush=True)


if __name__ == "__main__":
    main()
