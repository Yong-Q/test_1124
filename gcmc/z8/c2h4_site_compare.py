"""Train density SOG and Z8 on the shared density of the two CH2 sites of C2H4."""

import argparse
from pathlib import Path
import struct

import numpy as np

from c2h4_common import SITE_BOND_A, prepare, train
from trajectory import K_B, com_frames, modes

CH2_ELECTRONS = 8.
MOLECULE = np.dtype([
    ('component', '<i4'), ('site_count', '<i4'),
    ('atoms', [('element', 'S8'), ('xyz', '<f8', (3,))], (2,)),
])


def site_power(xyz, vectors, box, inverse, counts):
    from reciprocal import amplitudes

    species = np.zeros(len(xyz), dtype=np.int32)
    amp = amplitudes(xyz, species, vectors, box)[0]
    return np.bincount(inverse, weights=np.abs(amp)**2)/counts


def excess_labels(mean_sites, mean_power, volume, activity, ideal_s):
    rho = mean_sites/volume
    structure = mean_power/mean_sites
    # One molecule contributes two sites to the functional derivative.
    c1 = .5*np.log(rho/(2*activity))
    c2 = (1/ideal_s-1/structure)/rho
    return rho, c1, c2


def bulk_sites(task):
    case, pressure, production, stride, out = task
    path = out/f'{case.name}.npz'
    if path.is_file():
        return
    vectors, shells, inverse, counts = modes()
    numbers, power = [], []
    with (case/'atoms-elements.bin').open('rb') as stream:
        for trial, box, temperature, _, _, com in com_frames(case/'com-frames.f64'):
            header = stream.read(4)
            if len(header) != 4 or struct.unpack('<i', header)[0] != len(com):
                raise ValueError(f'{case}: unpaired site frame at attempt {trial}')
            raw = stream.read(len(com)*MOLECULE.itemsize)
            if len(raw) != len(com)*MOLECULE.itemsize:
                raise ValueError(f'{case}: truncated site frame at attempt {trial}')
            records = np.frombuffer(raw, dtype=MOLECULE)
            atoms = records['atoms']
            if (np.any(records['component'] != 0) or np.any(records['site_count'] != 2)
                    or np.any(atoms['element'] != b'C')):
                raise ValueError(f'{case}: expected two united-atom CH2 sites per molecule')
            delta = atoms['xyz'][:, 1]-atoms['xyz'][:, 0]
            delta -= box*np.rint(delta/box)
            if not np.allclose(np.linalg.norm(delta, axis=1), SITE_BOND_A, atol=1e-5):
                raise ValueError(f'{case}: invalid CH2 bond length at attempt {trial}')
            xyz = atoms['xyz'].reshape(-1, 3)
            numbers.append(len(xyz))
            power.append(site_power(xyz, vectors, box, inverse, counts))
        if stream.read(1):
            raise ValueError(f'{case}: extra site frames')
    if len(numbers) != production//stride or not numbers or trial != production:
        raise ValueError(f'{case}: incomplete production trajectory')
    if not np.allclose(box, box[0]):
        raise ValueError(f'{case}: expected a cubic box')

    n, power = np.asarray(numbers), np.asarray(power)
    volume = np.prod(box)
    activity = pressure/(K_B*temperature)*1e-30
    k = np.sqrt(shells)*2*np.pi/box[0]
    ideal_s = 1+np.sinc(k*SITE_BOND_A/np.pi)
    rho, c1, c2 = excess_labels(n.mean(), power.mean(0), volume, activity, ideal_s)
    n_sum, p_sum = n.sum(), power.sum(0)
    blocks = np.array_split(np.arange(len(n)), 20)
    leave = []
    for idx in blocks:
        size = len(n)-len(idx)
        _, _, sample = excess_labels((n_sum-n[idx].sum())/size,
                                     (p_sum-power[idx].sum(0))/size,
                                     volume, activity, ideal_s)
        leave.append(sample)
    leave = np.asarray(leave)
    sem = np.sqrt((len(blocks)-1)*np.mean((leave-leave.mean(0))**2, axis=0))
    pending = path.with_suffix('.partial.npz')
    np.savez_compressed(pending, rho=rho, c1=c1, c2=c2, c2_sem_A3=sem,
                        structure=power.mean(0)/n.mean(), ideal_s=ideal_s,
                        temperature=temperature, box=box[0], pressure=pressure,
                        frames=len(n))
    pending.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--states', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=('z8', 'density'),
                        default=('z8',))
    args = parser.parse_args()
    prepare(args.root, args.out, args.workers, extract=bulk_sites, states_file=args.states)
    train(args.out, args.epochs, observable='CH2 site density (two sites per molecule)',
          initial_z=CH2_ELECTRONS, models=dict.fromkeys(args.models))
