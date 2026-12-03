"""Readers for GCMC state tables and binary site trajectories."""

from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bulk.postprocess import modes

K_B = 1.380649e-23


def com_frames(path):
    """Read COM frames; the header energy field is returned as-is (0 for old runs, U in K for new)."""
    last = -1
    with Path(path).open('rb') as stream:
        while True:
            header = stream.read(64)
            if not header:
                return
            if len(header) != 64:
                raise ValueError('truncated COM header')
            trial, n, lx, ly, lz, temperature, energy, flag = np.frombuffer(header, dtype='<f8')
            cell = np.array([lx, ly, lz])
            if (not np.isfinite([trial, n, lx, ly, lz, temperature, energy, flag]).all()
                    or trial != int(trial) or trial < 0 or trial <= last
                    or n < 0 or n != int(n) or n > 10_000_000
                    or np.min(cell) <= 0 or temperature <= 0 or flag != int(flag)):
                raise ValueError(f'{path}: invalid COM frame metadata')
            raw = stream.read(24*int(n))
            if len(raw) != 24*n:
                raise ValueError(f'{path}: truncated COM coordinates')
            xyz = np.frombuffer(raw, dtype='<f8').reshape(-1, 3)
            if not np.isfinite(xyz).all() or np.any(xyz < 0) or np.any(xyz >= cell):
                raise ValueError(f'{path}: COM coordinates must be wrapped inside the periodic box')
            last = int(trial)
            yield int(trial), cell, float(temperature), float(energy), int(flag), xyz

def read_states(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        kind, sid, P, cfg, W, T, S, SEED, EST = line.split('\t')
        rows.append(dict(kind=kind, id=sid, P=float(P), cfg=cfg, W=int(W), T=int(T),
                         S=int(S), seed=int(SEED), est=float(EST)))
    return rows


def elements_iter(path):
    """Yield per-frame list of (component, n_atoms, [(element, x, y, z), ...])."""
    with Path(path).open('rb') as fh:
        while True:
            raw = fh.read(4)
            if not raw:
                return
            if len(raw) != 4:
                raise ValueError('truncated element frame header')
            n = struct.unpack('<i', raw)[0]
            mols = []
            for _ in range(n):
                head = fh.read(8)
                if len(head) != 8:
                    raise ValueError('truncated molecule header')
                comp, na = struct.unpack('<ii', head)
                atoms = []
                raw_atoms = fh.read(32 * na)
                if len(raw_atoms) != 32 * na:
                    raise ValueError('truncated atom record')
                for k in range(na):
                    el = raw_atoms[32*k:32*k+8].rstrip(b'\0').decode(errors='replace')
                    x, y, z = struct.unpack_from('<3d', raw_atoms, 32*k+8)
                    atoms.append((el, x, y, z))
                mols.append((comp, na, atoms))
            yield mols


def axial_frames(path):
    header = struct.Struct('<5d')
    with path.open('rb') as f:
        while True:
            raw = f.read(header.size)
            if not raw:
                break
            if len(raw) != header.size:
                raise ValueError('Truncated field header')
            step,n,box,tracked,recomputed = header.unpack(raw)
            if n < 0 or n != int(n) or box <= 0:
                raise ValueError('Invalid field header')
            values = f.read(8*int(n))
            if len(values) != 8*n:
                raise ValueError('Truncated COM positions')
            yield step,box,tracked,recomputed,np.frombuffer(values,dtype='<f8')
