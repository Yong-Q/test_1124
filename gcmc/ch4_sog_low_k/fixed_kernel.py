"""Reciprocal modes and the parameter-free CH4 density-to-Xi grid map."""

from itertools import product

import numpy as np
from scipy.special import sph_harm


WAVE = np.array([
    vector for vector in product(range(-4, 5), repeat=3)
    if 0 < sum(i * i for i in vector) <= 16 and next(i for i in vector if i) > 0
])
SHELLS, SID, COUNTS = np.unique(np.sum(WAVE**2, axis=1), return_inverse=True, return_counts=True)


def harmonics(vectors):
    """Real spherical harmonics in ascending (ell, m) order."""
    vectors = np.asarray(vectors, float)
    radius = np.linalg.norm(vectors, axis=-1)
    cosine = np.divide(vectors[:, 2], radius, out=np.ones_like(radius), where=radius > 0)
    theta = np.arccos(np.clip(cosine, -1, 1))
    phi = np.arctan2(vectors[:, 1], vectors[:, 0])
    out = np.zeros((len(vectors), 16))
    for ell in range(4):
        for m in range(-ell, ell+1):
            z = sph_harm(abs(m), ell, phi, theta)
            column = z.real if m == 0 else np.sqrt(2)*(-1.)**abs(m)*(z.real if m > 0 else z.imag)
            out[:, ell*ell+m+ell] = column
    return out


def basis_values(vectors):
    """Original zero-centered Gaussian radial basis times real harmonics."""
    cutoff = 5.
    r = np.linalg.norm(vectors, axis=-1)
    active = r < cutoff
    u = r[active] / cutoff
    widths = np.geomspace(.5, 2.5, 8)
    out = np.zeros((len(r), 128))
    envelope = (1 - u)**3 * (1 + 3*u + 6*u**2 + 10*u**3 + 15*u**4 + 21*u**5)
    radial = np.exp(-.5 * (r[active, None] / widths)**2) * envelope[:, None]
    angular = harmonics(vectors[active])
    for ell in range(1, 4):
        angular[:, ell**2:(ell+1)**2] *= u[:, None]**ell
    out[active] = (radial[:, :, None] * angular[:, None, :]).reshape(-1, 128)
    return out


def weighted_site_sum(positions, site_weights, box, *, centers=None):
    """Evaluate the 8 × 16 weighted neighbor sum at site or spatial centers.

    With no explicit centers, each input position is a center and excludes its
    own indexed site. Explicit spatial centers retain zero displacement.
    """
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (sites, 3)")
    weights = np.broadcast_to(np.asarray(site_weights, dtype=float), (len(positions),))
    lengths = np.broadcast_to(np.asarray(box, dtype=float), (3,))
    site_centers = centers is None
    points = positions if site_centers else np.atleast_2d(np.asarray(centers, dtype=float))
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("centers must have shape (centers, 3)")
    if np.any(lengths <= 0) or not all(
        np.isfinite(x).all() for x in (positions, weights, lengths, points)
    ):
        raise ValueError("positions, centers and weights must be finite, with positive box lengths")
    marks = np.empty((len(points), 8, 16))
    for i, center in enumerate(points):
        delta = positions - center
        delta -= lengths * np.rint(delta / lengths)
        basis = basis_values(delta)
        if site_centers:
            basis[i] = 0.
        marks[i] = (weights @ basis).reshape(8, 16)
    return marks


def grid_stencil(box, side):
    """Evaluate the original regularized Gaussian and harmonic stencil."""
    spacing = box / side
    extent = int(np.ceil(5. / spacing))
    offsets = np.arange(-extent, extent+1)
    grid = np.stack(np.meshgrid(offsets, offsets, offsets, indexing='ij'), axis=-1).reshape(-1, 3)
    grid = grid[np.linalg.norm(grid*spacing, axis=-1) < 5.]
    # Include zero displacement and assign unit weight to each CH4 carbon site.
    kernel = basis_values(grid*spacing).reshape(-1, 8, 16)*spacing**3
    return grid, kernel


def transform(vectors, box, side):
    """Evaluate the discrete transfer function, with the zero mode first."""
    grid, kernel = grid_stencil(box, side)
    phase = np.exp(2j*np.pi * (vectors @ grid.T) / side)
    transfer = (phase @ kernel.reshape(len(grid), 128)).reshape(-1, 8, 16)
    # Cross-check a real-space impulse and a real density wave on the same stencil.
    step = 1.e-3
    wave = vectors[1]
    center = np.array([2, 4, 6])
    p = 2*np.pi/side
    density = np.cos(p*((grid+center)@wave))
    base = .013
    values = np.stack((base+step*density, base-step*density))
    fd = np.einsum('bo,ona->bna', values, kernel)
    np.testing.assert_allclose((fd[0]-fd[1])/(2*step),
                               (np.exp(1j*p*(center@wave))*transfer[1]).real,
                               atol=1.e-10, rtol=1.e-10)
    np.testing.assert_allclose(transfer[0], kernel.sum(axis=0), atol=1.e-12)
    return transfer
