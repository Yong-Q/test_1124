"""Validate CH2 site density functionals against site-coupled C2H4 GCMC."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, root
import torch

from c2h4_common import SITE_BOND_A, potential
from trajectory import K_B, axial_frames, elements_iter, read_states
from z8_field_model import Z8Field
from density_sog import build_from_state



def orientation_matrix(size, box, bond):
    """Average a periodic, linearly interpolated field over d_z in [-bond, bond]."""
    offsets = np.arange(size)-size//2
    reach = bond*size/box
    # Integrate the triangular interpolation basis over the orientation interval.
    def integral(x):
        x = np.clip(x, -1., 1.)
        return .5+np.sign(x)*(np.abs(x)-.5*x*x)
    weights = (integral(reach-offsets)-integral(-reach-offsets))/(2*reach)
    periodic = np.zeros(size)
    periodic[offsets % size] = weights
    idx = np.arange(size)
    return periodic[(idx[None, :]-idx[:, None]) % size]


def ideal_response(effective, orientation, reduced_activity):
    b = np.exp(-effective)
    return 2*reduced_activity*b*(orientation@b)


def equilibrate(excess, orientation, external, reduced_activity, bulk):
    def excess_field(q):
        x = torch.as_tensor(q, dtype=torch.float64).requires_grad_()
        value = excess(x)
        dx, = torch.autograd.grad(value, x)
        return len(q)*dx.detach().numpy(), float(value.detach())

    def residual(u, v):
        q = ideal_response(np.clip(u, -10, 100), orientation, reduced_activity)
        dex, _ = excess_field(q)
        return u-v-dex

    def solve(target, seed):
        fit = root(residual, seed, args=(target,), method='hybr',
                   options={'xtol': 1e-9, 'maxfev': 1200})
        err = float(np.max(np.abs(residual(fit.x, target))))
        return fit.x, err

    def evaluate(u, err, method):
        q = ideal_response(u, orientation, reduced_activity)
        _, e = excess_field(q)
        grand = float(e+np.mean(q*(external-u-.5)))
        minimum = None
        direction = None
        if err < 1e-6:
            b = np.exp(-u)
            chi = np.diag(q)+2*reduced_activity*(b[:, None]*orientation*b[None, :])
            eig, axes = np.linalg.eigh(chi)
            sqrt_chi = (axes*np.sqrt(np.maximum(eig, 0.)))@axes.T
            hess = len(q)*torch.autograd.functional.hessian(
                excess, torch.from_numpy(q), vectorize=True).numpy()
            stability, modes = np.linalg.eigh(np.eye(len(q))+sqrt_chi@hess@sqrt_chi)
            minimum = float(stability[0])
            if minimum < 0:
                direction = np.linalg.solve(sqrt_chi, modes[:, 0])
                direction /= np.max(np.abs(direction))
        info = dict(residual_max=err, min_stability_eigenvalue=minimum,
                    stable=minimum is not None and minimum > 0., grand_reduced=grand,
                    method=method)
        return (q, info), direction

    def grand_and_grad(u):
        q = ideal_response(u, orientation, reduced_activity)
        dex, energy = excess_field(q)
        mismatch = u-external-dex
        b = np.exp(-u)
        grad = q*mismatch+2*reduced_activity*b*(orientation@(b*mismatch))
        value = energy+np.mean(q*(external-u-.5))
        return value, grad/len(q)

    uniform = np.full_like(external, -.5*np.log(bulk/(2*reduced_activity)))
    direct_u, err = solve(external, uniform+external)
    direct, direction = evaluate(direct_u, err, 'direct')
    if direct[1]['stable']:
        return direct
    best, best_u = direct, direct_u
    seed = uniform
    for fraction in np.linspace(0., 1., 21):
        guess, err = solve(fraction*external, seed)
        if err >= 1e-6:
            break
        seed = guess
    else:
        continued, continued_direction = evaluate(seed, err, 'continuation')
        if continued[1]['stable']:
            return continued
        if err < direct[1]['residual_max']:
            best, best_u, direction = continued, seed, continued_direction

    # A zero-residual saddle can hide a stable, possibly asymmetric solution.
    if direction is not None:
        stable = []
        for sign in (-1, 1):
            trial = minimize(grand_and_grad, best_u+sign*.1*direction, jac=True,
                             method='L-BFGS-B', bounds=[(-5., 20.)]*len(best_u),
                             options={'maxiter': 600, 'ftol': 1e-13, 'gtol': 1e-10})
            u, err = solve(external, trial.x)
            candidate, _ = evaluate(u, err, 'saddle_perturbation')
            if candidate[1]['stable']:
                stable.append(candidate)
        if stable:
            return min(stable, key=lambda item: item[1]['grand_reduced'])
    return best


def mc_reference(case, size, box, production):
    profiles, attempts = [], []
    file = case/'field_frames.f64'
    sites = elements_iter(case/'atoms-elements.bin')
    for frame, molecules in zip(axial_frames(file), sites, strict=True):
        attempt, cell, _, _, centers = frame
        if (cell != box or len(centers) != len(molecules)
                or any(comp != 0 or count != 2 or any(a[0] != 'C' for a in atoms)
                       for comp, count, atoms in molecules)):
            raise ValueError(f'{case}: incompatible CH2 trajectory')
        z = np.fromiter((atom[-1] for _, _, atoms in molecules for atom in atoms),
                        dtype=float, count=2*len(molecules))
        cells = np.minimum(np.floor((z % box)*size/box).astype(int), size-1)
        profiles.append(np.bincount(cells, minlength=size)*size/box**3)
        attempts.append(attempt)
    if len(profiles) < 20 or attempts[-1] != production:
        raise ValueError(f'{case}: incomplete production trajectory')
    # The engine snapshots at cycle boundaries, so attempts are unevenly spaced.
    weights = np.diff(attempts, prepend=0.)
    if np.any(weights < 0):
        raise ValueError(f'{case}: unordered attempts')
    positive = weights > 0
    weights, profiles = weights[positive], np.asarray(profiles)[positive]
    def average(indices):
        return np.average(profiles[indices], weights=weights[indices], axis=0)
    ids = np.arange(len(profiles))
    blocks = np.stack([average(part) for part in np.array_split(ids, 20)])
    early = np.cumsum(weights) <= production/2
    return (average(ids), blocks.std(0, ddof=1)/np.sqrt(len(blocks)),
            average(early), average(~early), len(profiles))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path)
    parser.add_argument('field', type=Path, help='Directory containing one subdirectory per field')
    parser.add_argument('out', type=Path)
    parser.add_argument('--states', type=Path, required=True)
    parser.add_argument('--models', dest='model_names', nargs='+', choices=('z8', 'density'),
                        default=('z8',))
    parser.add_argument('--case', action='append', help='Restrict evaluation to a field ID, repeatable')
    parser.add_argument('--pilots', action='store_true',
                        help='Analyze independent 1.6M-attempt pilot reference trajectories')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.models/'labels.npz') as d:
        if 'ideal_s' not in d.files:
            raise ValueError('Expected CH2 site labels from c2h4_site_compare.py')
        box = float(d['box'][0])
        sigma3 = (box/10.)**3
        fit = d['state_id'].astype(int)%10 != 5
        pressure = d['pressure'][fit]
        order = np.argsort(pressure)
        density = d['rho'][fit][order]*sigma3
        temperature = float(d['temperature'][0])
    size = int(np.ceil(box/.5))
    z = (np.arange(size)+.5)*box/size
    orientation = orientation_matrix(size, box, SITE_BOND_A)
    k = 2*np.pi*torch.fft.rfftfreq(size, d=box/size, dtype=torch.float64)
    models = {}
    if 'z8' in args.model_names:
        z8 = Z8Field(args.models/'z8_weights.pt', box, size).eval().requires_grad_(False)
        models['z8'] = lambda q: z8.energy(q[:, None], k)
    if 'density' in args.model_names:
        checkpoint = torch.load(args.models/'density_weights.pt', weights_only=True)
        density_net = build_from_state(checkpoint['state'])
        density_net.load_state_dict(checkpoint['state'])
        density_net.double().eval().requires_grad_(False)
        models['density'] = lambda q: density_net.energy(q, k)
    rows = []
    states = [s for s in read_states(args.states) if s['kind'] == 'field'
              and (not args.case or s['id'] in args.case)]
    pending = [s['id'] for s in states if not (args.field/s['id']/'DONE').exists()]
    if args.case and set(args.case) != {s['id'] for s in states}:
        parser.error('A requested case is missing from the field state table')
    args.out.mkdir(parents=True, exist_ok=True)
    for state in sorted(states, key=lambda s: s['id']):
        sid = state['id']
        case = args.field/sid
        if sid in pending:
            continue
        production = 1600000 if args.pilots else state['T']
        ref, sem, early, late, frames = mc_reference(case, size, box, production)
        v = potential(z, box, case/'field_config.txt')
        activity = state['P']/(K_B*temperature)*1e-30*sigma3
        bulk = np.interp(np.log(state['P']), np.log(pressure[order]), density)
        data = dict(z_A=z, reference=ref, reference_sem=sem, beta_external=v,
                    reference_early=early, reference_late=late)
        norm = np.linalg.norm(ref)

        def metrics(curve):
            return dict(relL2=float(np.linalg.norm(curve-ref)/norm),
                        mean_site_A3=float(curve.mean()),
                        peak_site_A3=float(curve.max()))

        row = dict(id=sid, production_attempts=production, frames=frames,
                   reference=metrics(ref), reference_half_difference=float(np.linalg.norm(early-late)/norm),
                   reference_sem_relative=float(np.linalg.norm(sem)/norm))
        data['ideal'] = ideal_response(v, orientation, activity)/sigma3
        data['initial'] = data['ideal']*(bulk/(2*activity))
        row['ideal'] = metrics(data['ideal'])
        row['initial'] = metrics(data['initial'])
        for name, excess in models.items():
            q, info = equilibrate(excess, orientation, v, activity, bulk)
            data[name] = q/sigma3
            row[name] = dict(metrics(data[name]), **info)
            row[name]['stable_and_better_than_initial'] = (
                info['stable'] and row[name]['relL2'] < row['initial']['relL2'])
        np.savez_compressed(args.out/f'{sid}.npz', **data)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if not rows:
        raise ValueError(f'No completed field trajectories in {args.field}')
    (args.out/'summary.json').write_text(json.dumps(rows, indent=2)+'\n')
    comparison = dict(completed=len(rows), pending=pending, models={})
    for name in models:
        stable = [row for row in rows if row[name]['stable']]
        comparison['models'][name] = dict(
            stable=len(stable),
            stable_and_better_than_initial=sum(
                row[name]['stable_and_better_than_initial'] for row in stable),
            initial_median_relL2=float(np.median([row['initial']['relL2'] for row in stable]))
            if stable else None,
            final_median_relL2=float(np.median([row[name]['relL2'] for row in stable]))
            if stable else None)
    (args.out/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')


if __name__ == '__main__':
    main()
