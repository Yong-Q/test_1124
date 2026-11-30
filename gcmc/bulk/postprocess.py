"""Finite reciprocal-shell labels from homogeneous RASPA molecular COM frames."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np


def frames(path):
    """Read the original little-endian COM stream, one variable-length frame at a time."""
    last = -1
    with Path(path).open('rb') as stream:
        while header := stream.read(64):
            if len(header) != 64:
                raise ValueError('truncated COM header')
            h = np.frombuffer(header, dtype='<f8')
            trial, n, lx, ly, lz, temperature, energy, flag = h
            cell = np.array([lx, ly, lz])
            if (not np.isfinite(h).all() or trial != int(trial) or trial < 0 or trial <= last
                    or n < 0 or n != int(n) or n > 10_000_000
                    or np.min(cell) <= 0 or temperature <= 0 or flag != int(flag)):
                raise ValueError('invalid COM frame metadata')
            raw = stream.read(24*int(n))
            if len(raw) != 24*n:
                raise ValueError('truncated COM coordinates')
            xyz = np.frombuffer(raw, dtype='<f8').reshape(-1, 3)
            if not np.isfinite(xyz).all() or np.any(xyz < 0) or np.any(xyz >= cell):
                raise ValueError('COM coordinates must be wrapped inside the periodic box')
            last = int(trial)
            yield last, cell, float(temperature), float(energy), int(flag), xyz


def modes():
    vectors = np.array([v for v in product(range(-4,5), repeat=3)
                        if 0 < sum(t*t for t in v) <= 16 and next(t for t in v if t) > 0])
    shells, inverse = np.unique((vectors*vectors).sum(1), return_inverse=True)
    return vectors, shells, inverse, np.bincount(inverse)


def block_sem(signal):
    if len(signal) < 2:
        return np.zeros(np.shape(signal)[1:])
    means = np.stack([part.mean(axis=0) for part in np.array_split(signal,min(20,len(signal)))])
    return means.std(axis=0,ddof=1)/np.sqrt(len(means))


def ess(signal):
    x = signal-signal.mean()
    size = len(x)
    var = np.dot(x,x)/size
    if size < 2 or var == 0:
        return 0.
    tau = 1.
    for lag in range(1,min(size//2,1000),2):
        a = np.dot(x[:-lag],x[lag:])/(size-lag)/var
        b = np.dot(x[:-(lag+1)],x[lag+1:])/(size-lag-1)/var
        if a+b <= 0:
            break
        tau += 2*(a+b)
    return float(min(size,size/tau))


def analyze(path, state, *, sample_every=None, expected_trials=None):
    integer, shells, inverse, multiplicity = modes()
    cell = np.full(3,state['box_A'])
    phase_scale = (2.j*np.pi/cell)[:,None]*integer.T
    counts, intensity = [], []
    previous = 0
    for trial, actual_cell, temperature, energy, flag, xyz in frames(path):
        if flag or energy or not np.allclose(actual_cell,cell,atol=1.e-7,rtol=0.) or \
                not np.isclose(temperature,state['temperature_K'],atol=1.e-7,rtol=0.):
            raise ValueError(f'{path}: expected homogeneous frames at the supplied box and temperature')
        if sample_every is not None and trial-previous != sample_every:
            raise ValueError(f'{path}: unexpected COM frame interval at trial {trial}')
        previous = trial
        counts.append(len(xyz))
        power = np.abs(np.exp(xyz@phase_scale).sum(0))**2
        intensity.append(np.bincount(inverse,weights=power)/multiplicity)
    if not counts or (expected_trials is not None and previous != expected_trials):
        raise ValueError(f'{path}: incomplete COM frame stream')
    counts = np.asarray(counts,dtype=float)
    mean_n = counts.mean()
    rho = mean_n/cell.prod()
    number_ess = ess(counts)
    rho_sem = float(block_sem(counts)/cell.prod())
    reasons = []
    if len(counts) < 200:
        reasons.append('too_few_frames')
    if number_ess < 50:
        reasons.append('insufficient_number_ess')
    result = dict(**state,frames=len(counts),last_trial=previous,mean_N=float(mean_n),
                  density_A_minus3=float(rho),density_sem_A_minus3=rho_sem,number_ess=number_ess,
                  mode_norm_squared=shells.tolist(),independent_modes=multiplicity.tolist(),
                  k_A_minus1=(2*np.pi*np.sqrt(shells)/cell[0]).tolist())
    if rho > 0:
        if rho_sem/rho > .10:
            reasons.append('density_relative_sem_exceeds_0.1')
        power = np.asarray(intensity)
        structure_ess = np.array([ess(y) for y in power.T])
        s = power.mean(0)/mean_n
        s_sem = block_sem(power)/mean_n
        if np.any(structure_ess < 50):
            reasons.append('insufficient_structure_ess')
        if np.any(s <= 0) or np.any(s_sem > .2*s):
            reasons.append('unreliable_structure_factor')
        s0 = counts.var(ddof=1)/mean_n if len(counts)>1 else 0.
        if s0 <= 0:
            reasons.append('nonpositive_number_fluctuation')
        result.update(c1_ref=float(np.log(rho*state['sigma_ref_A']**3)-state['beta_mu_star']),
                      S=s.tolist(), S_sem=s_sem.tolist(), structure_ess=structure_ess.tolist(),
                      S0=float(s0), c2_k0_A3=float((1-1/s0)/rho) if s0>0 else None)
        if np.all(s > 0):
            result.update(c2_k_A3=((1-1/s)/rho).tolist(),
                          c2_k_sem_A3=(s_sem/(rho*s*s)).tolist())
    else:
        reasons.append('zero_mean_density')
    result.update(qualified=not reasons,reasons=reasons)
    return result


def export(rows, path):
    """Write the same numerical fields as the original CH4 SOG label archive."""
    _, shells, _, _ = modes()
    core = ('state_id','mu_index','qualified','temperature_K','beta_mu_star','box_A','mean_N',
            'density_A_minus3','density_sem_A_minus3','number_ess','frames','S0','c2_k0_A3','c1_ref')
    payload = {key:np.asarray([row.get(key) if row.get(key) is not None else np.nan
                               for row in rows]) for key in core}
    for key in ('k_A_minus1','independent_modes','S','S_sem','c2_k_A3','c2_k_sem_A3','structure_ess'):
        payload[key] = np.array([row[key] if row['qualified'] else np.full(len(shells),np.nan)
                                 for row in rows])
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, mode_norm_squared=shells, **payload)


def save_json(path, contents):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(contents,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stream',type=Path)
    p.add_argument('--state-id',required=True)
    p.add_argument('--mu-index',required=True,type=int)
    p.add_argument('--beta-mu-star',required=True,type=float)
    p.add_argument('--sigma-ref-a',required=True,type=float)
    p.add_argument('--box-a',required=True,type=float)
    p.add_argument('--temperature-k',required=True,type=float)
    p.add_argument('--sample-every',type=int)
    p.add_argument('--expected-trials',type=int)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    state=dict(state_id=a.state_id,mu_index=a.mu_index,beta_mu_star=a.beta_mu_star,
               sigma_ref_A=a.sigma_ref_a,box_A=a.box_a,temperature_K=a.temperature_k)
    result=analyze(a.stream,state,sample_every=a.sample_every,expected_trials=a.expected_trials)
    with a.stream.open('rb') as stream:
        result['sha256'] = hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(
            hashlib,'file_digest') else file_hash(stream)
    save_json(a.output,result)
    print(f'{a.state_id}: {result["frames"]} frames, qualified={result["qualified"]}')


def file_hash(stream):
    value = hashlib.sha256()
    for piece in iter(lambda:stream.read(1024*1024),b''):
        value.update(piece)
    return value.hexdigest()


if __name__ == '__main__':
    main()
