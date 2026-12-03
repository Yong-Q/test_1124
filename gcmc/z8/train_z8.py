#!/usr/bin/env python3
"""Model A with learnable 8-dimensional species weights z_a (MACE-style embedding).

    chi_{nlm}(x) = sum_a q_a * z_a[n] * K_{nlm}(x)

The fixed kernel K (0 parameters) and the XiSOG architecture are imported
read-only from ch4_sog_low_k. The XiSOG network and z_a are trained together
from scratch. z_a is a 2x8 learnable parameter, initialised from the electron
counts [18]*8 / [36]*8. With that initialization, the input contraction
reduces to the scalar electron-count-weighted density used by model A.

The bulk response contracts the free energy derivatives with the species
kernel projections. The angular energy also contributes at a uniform state
when the learned radial weights leave a nonzero residual perpendicular to
the scalar projection.
"""
import argparse, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
GM = HERE.parent
sys.path.insert(0, str(GM/'ch4_sog_low_k'))
from fixed_kernel import WAVE, SHELLS, SID, COUNTS, transform   # read-only
from xi_sog import XiSOG, wave_data, ANGULAR            # read-only

K_B = 1.380649e-23
ZA, ZB = 18.0, 36.0
PAIRS = ((0, 0), (0, 1), (1, 1))


def load_labels(path):
    d = np.load(path)
    sid = np.asarray(d['state_id']).astype(str)
    idx = np.array([int(s) for s in sid]); order = np.argsort(idx)
    box = float(np.asarray(d['box_A'])[0]); sigma3 = (box/10.)**3
    rA = np.asarray(d['density_Ar_A_minus3'], float)[order]
    rB = np.asarray(d['density_Kr_A_minus3'], float)[order]
    Saa = np.asarray(d['S_Ar_Ar'], float)[order]; Sab = np.asarray(d['S_Ar_Kr'], float)[order]
    Sbb = np.asarray(d['S_Kr_Kr'], float)[order]
    q = np.stack([rA*sigma3, rB*sigma3], 1)
    c1 = np.stack([np.asarray(d['c1_Ar'], float)[order], np.asarray(d['c1_Kr'], float)[order]], 1)
    det = Saa*Sbb - Sab*Sab
    rAm, rBm = rA[:, None], rB[:, None]
    c2 = np.stack([(1 - Sbb/det)/rAm, Sab/det/np.sqrt(rAm*rBm), (1 - Saa/det)/rBm], 1)  # (N,3,14) A^3
    side = int(np.ceil(box/0.5))
    modes = np.vstack((np.zeros((1, 3), dtype=int), WAVE))
    kernel = transform(modes, box, side)                     # (129,8,16) complex
    dc = np.ascontiguousarray(kernel[0].real)                # (8,16)
    kdir = np.ascontiguousarray(kernel[1:]).astype(np.complex64)   # (128,8,16) complex
    k = torch.as_tensor(np.linalg.norm(modes, axis=1)*2*np.pi/box, dtype=torch.float32)
    t = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt)
    norm = t(dc).norm()
    wave = wave_data(k, t(kernel, torch.complex64), t(dc)/norm, norm)
    mu = idx[order]
    return dict(box=box, sigma3=sigma3, q=t(q), c1=t(c1), c2=t(c2),
                dc=t(dc), kdir=t(kdir, torch.complex64), wave=wave,
                train=torch.as_tensor(np.flatnonzero(mu % 10 != 5), dtype=torch.long),
                hold=torch.as_tensor(np.flatnonzero(mu % 10 == 5), dtype=torch.long),
                sid=sid[order])


def add_short_waves(ctx, path, max_sem):
    with np.load(path, allow_pickle=False) as data:
        ids = data['state_id'].astype(int)
        order = np.argsort(ids)
        np.testing.assert_array_equal(ctx['sid'].astype(int), ids[order])
        np.testing.assert_array_equal(data['pairs'], ['Ar_Ar', 'Ar_Kr', 'Kr_Kr'])
        shells = data['mode_norm_squared']
        targets = data['c2_A3'][order]
        sem = data['c2_sem_A3'][order]
        measured = data['measured_mask'][order]
        ideal = data['ideal_candidate_mask'][order]
        counts = data['independent_modes']
    measured &= (sem <= max_sem) & ((sem <= 5.) | (sem <= .30*np.abs(targets)))
    ctx['short_sem_A3'] = torch.as_tensor(sem, dtype=torch.float32)
    ctx['short_k'] = torch.as_tensor(np.sqrt(shells)*2*np.pi/ctx['box'], dtype=torch.float32)
    reach = int(np.sqrt(shells[-1]))
    shell_set = set(shells)
    extra = np.array([v for v in product(range(-reach, reach+1), repeat=3)
                      if sum(x*x for x in v) in shell_set and next(x for x in v if x) > 0])
    extra_sid = np.searchsorted(shells, (extra**2).sum(1))
    np.testing.assert_array_equal(np.bincount(extra_sid), counts)
    box = ctx['box']
    modes = np.vstack((np.zeros((1, 3), dtype=int), extra))
    kernel = torch.as_tensor(transform(modes, box, int(np.ceil(box/.5))), dtype=torch.complex64)
    ctx['kdir'] = torch.cat((ctx['kdir'], kernel[1:]))
    k = torch.as_tensor(np.linalg.norm(extra, axis=1)*2*np.pi/box, dtype=torch.float32)
    ctx['wave'] = (torch.cat((ctx['wave'][0], k)), *ctx['wave'][1:])
    return (torch.as_tensor(np.where(measured, targets, 0.), dtype=torch.float32),
            torch.as_tensor(measured), torch.as_tensor(ideal),
            np.concatenate((SID, len(SHELLS) + extra_sid)))


def masked_mean(values, mask):
    return values.masked_fill(~mask, 0.).sum()/mask.sum().clamp_min(1)


def precision_weights(sem, mask, train, floor):
    """Use inverse squared SEM, normalized per pair over the training states and shells."""
    safe = torch.where(mask, sem.clamp_min(floor), torch.ones_like(sem))
    raw = torch.where(mask, safe.square().reciprocal(), torch.zeros_like(sem))
    mean = raw[train].mean(dim=(0,2), keepdim=True)
    if not torch.all(mean > 0):
        raise ValueError('Expected positive total precision for each pair')
    return raw/mean


def load_block_reference(path, ctx):
    with np.load(path, allow_pickle=False) as data:
        ids = data['state_id'].astype(int)
        order = np.argsort(ids)
        np.testing.assert_array_equal(ctx['sid'].astype(int), ids[order])
        np.testing.assert_array_equal(data['mode_norm_squared'], SHELLS)
        np.testing.assert_array_equal(data['pairs'], ['Ar_Ar', 'Ar_Kr', 'Kr_Kr'])
        return tuple(torch.as_tensor(data[key][order], dtype=torch.float32) for key in
                     ('c2_sem_A3','inverse_compressibility','inverse_compressibility_sem'))


def prepare_shell_contractions(ctx):
    """Average the z-independent quadratic kernel contractions in each shell."""
    norm = ctx['dc'].norm()
    # Power terms can cancel when a species vector is nearly constant.
    axis = (ctx['dc']/norm).double()
    radial = torch.eye(axis.shape[0], dtype=axis.dtype)[:, :, None]
    dc_projection = axis.square().sum(1)
    dc_residual = radial*axis - dc_projection[:, None, None]*axis
    lift = (ctx['kdir']/norm).to(torch.complex128)
    s = (lift*axis).sum(-1)
    r = radial[None]*lift[:, None] - s[:, :, None, None]*axis
    averages = ctx['shell_average'].T.double()

    def shell_mean(values):
        return (averages @ values.reshape(len(r), -1)).reshape(-1, *values.shape[1:])

    projection = shell_mean((s[:, :, None]*s[:, None, :].conj()).real)
    power = []
    cross = []
    for sl in ANGULAR:
        rr = r[..., sl].flatten(2)
        power.append(shell_mean((rr @ rr.mH).real))
        overlap = rr.conj() @ dc_residual[..., sl].flatten(1).T.to(rr.dtype)
        cross.append(shell_mean((s[:, :, None, None]*overlap[:, None]).real))
    ctx['shell_contractions'] = (dc_projection, dc_residual, projection,
                                 torch.stack(power, dim=-1), torch.stack(cross, dim=-1))
    counts = ctx['shell_average'].sum(0)
    assert torch.allclose(counts, torch.ones_like(counts))
    k = ctx['wave'][0]
    ctx['shell_wave'] = (torch.cat((k[:1], (averages @ k[1:].double()).to(k.dtype))),)


def second_axis(axis):
    radial = torch.linspace(-1., 1., axis.shape[0], dtype=axis.dtype)
    offset = (radial[:, None]*axis.square()).sum()/axis.square().sum()
    contrast = radial - offset
    direction = axis*contrast[:, None]
    return direction/direction.norm(), contrast


class SpatialXiSOG(XiSOG):
    """The original nonlocal and angular terms, with local energy supplied separately."""
    def __init__(self, *args):
        super().__init__(*args)
        del self.local

    def f_local(self, q):
        return torch.zeros_like(q)


class TwoProjectionLocal(nn.Module):
    def __init__(self, axes, center, scale):
        super().__init__()
        for name, value in [('axes', axes), ('center', center), ('scale', scale)]:
            self.register_buffer(name, value)
        self.net = nn.Sequential(nn.Linear(2, 48), nn.Softplus(),
                                 nn.Linear(48, 48), nn.Softplus(), nn.Linear(48, 1))
        with torch.no_grad():
            self.net[-1].weight.mul_(.01)
            self.net[-1].bias.zero_()

    def forward(self, coordinates):
        return coordinates[..., 0]*self.net((coordinates-self.center)/self.scale).squeeze(-1)

    def prepare(self, ctx):
        lift = ctx['kdir'].to(torch.complex128)/ctx['dc'].norm().double()
        jac0 = torch.einsum('nm,hnm->nh', ctx['dc'].double()/ctx['dc'].norm().double(),
                            self.axes.double())
        jac = torch.einsum('knm,hnm->knh', lift, self.axes.to(lift.dtype))
        product = (jac[:, :, None, :, None]*jac[:, None, :, None, :].conj()).real
        means = ctx['shell_average'].T.double() @ product.flatten(1)
        ctx['local2_contractions'] = jac0, means.reshape(-1, *product.shape[1:])

    def bulk(self, q, z, contractions, training):
        jac0, grams = contractions
        z = z.double()
        j0 = (z @ jac0).to(q.dtype)
        coords = q @ j0
        gradient, = torch.autograd.grad(self(coords).sum(), coords, create_graph=True)
        hessian = torch.stack([
            torch.autograd.grad(gradient[:, h].sum(), coords, create_graph=training,
                                retain_graph=training or h == 0)[0]
            for h in range(2)], dim=1)
        transfer = torch.stack([torch.einsum('i,kijhl,j->khl', z[a], grams, z[b])
                                for a,b in PAIRS]).to(q.dtype)
        return -(gradient @ j0.T), -torch.einsum('nhl,pkhl->npk', hessian, transfer)


def fixed_contractions(z, dc, kdir, power_scale):
    """Per-species scalar s_a(k), s_a(0), and per-pair residual powers.

    z   : (2,8) float; dc: (8,16) real (k=0); kdir: (nk,8,16) complex.
    Returns s0 (2,) real, s (2,nk) complex, power (3,nk,4) real.
    """
    norm = dc.norm()
    axis = dc/norm                                    # (8,16)
    lift = kdir/norm                                  # (nk,8,16) complex
    L = (lift*axis).sum(-1)                           # (nk,8) complex
    L0 = (axis*axis).sum(-1)                          # (8,) real, sums to 1
    zr = z                                            # float (2,8)
    zc = z.to(torch.complex64)                        # complex (2,8)
    s0 = torch.stack([(zr[a]*L0).sum() for a in range(2)])             # (2,) real
    s = torch.stack([zc[a] @ L.T for a in range(2)])                   # (2,nk) complex
    ps = power_scale.to(torch.float32)                    # (4,)
    power = torch.zeros(3, kdir.shape[0], 4, dtype=torch.float32)
    for p, (a, b) in enumerate(PAIRS):
        ra = zc[a][None, :, None]*lift - s[a][:, None, None]*axis
        rb = zc[b][None, :, None]*lift - s[b][:, None, None]*axis
        for l, sl in enumerate(ANGULAR):
            power[p, :, l] = (ra[..., sl]*rb[..., sl].conj()).real.sum((1, 2))/ps[l]
    return s0, s, power


def responses(model, q, wave, training):
    """XiSOG bulk derivatives with the graph retained during training."""
    # Keep q connected to z: the density dependence of F'(q) and F''(q) must
    # contribute to the gradient of the c1/c2 losses with respect to z.
    q = q.requires_grad_(True)
    if isinstance(model, SpatialXiSOG):
        first = second = torch.zeros_like(q)
    else:
        local = model.f_local(q)
        first, = torch.autograd.grad(local.sum(), q, create_graph=True)
        second, = torch.autograd.grad(first.sum(), q, create_graph=training, retain_graph=training)
    lin1, _, lin2, _, lin3 = model.spatial
    h1 = lin1(model.normalize(q)).tanh(); h2 = lin2(h1).tanh()
    h1g = (1-h1.square())*lin1.weight[:, 0]/model.std
    h2g = (1-h2.square())*(h1g@lin2.weight.T)
    a, b = lin3(h2).chunk(2, dim=-1)
    bg = h2g@lin3.weight[6:].T
    d = model.difference(wave[0])
    parallel = second[:, None] + a@d.T.square() + (b + q[:, None]*bg)@d.T
    perpendicular = model.angular(model.normalize(q)) + model.excess_shift[1:]*model.power_scale
    return -first, parallel, perpendicular            # (B,), (B,nk), (B,4)


def angular_slopes(model, q):
    """First and second derivatives of the angular coefficients in q."""
    first, _, second, _, last = model.angular
    h1 = first(model.normalize(q)).tanh()
    h2 = second(h1).tanh()
    w1 = first.weight[:, 0] / model.std
    dh1 = (1 - h1.square()) * w1
    ddh1 = -2 * h1 * dh1 * w1
    w2 = dh1 @ second.weight.T
    dh2 = (1 - h2.square()) * w2
    ddh2 = (1 - h2.square()) * (ddh1 @ second.weight.T) - 2 * h2 * dh2 * w2
    return dh2 @ last.weight.T, ddh2 @ last.weight.T


class ZVecXi(nn.Module):
    def __init__(self, base, z_init, local2=None):
        super().__init__()
        self.base = base
        self.local2 = local2
        self.z = nn.Parameter(torch.as_tensor(z_init, dtype=torch.float32))

    def forward(self, ctx, index, training):
        if 'shell_contractions' in ctx:
            c1, c2 = self.shell_response(ctx, index, training)
            if self.local2 is not None:
                local1, local2 = self.local2.bulk(ctx['q'][index], self.z,
                                                ctx['local2_contractions'], training)
                c1 = c1 + local1
                c2 = c2 + local2*ctx['sigma3']
            return c1, c2
        if self.local2 is not None:
            raise ValueError('Prepare shell contractions for the two-projection model')
        q = ctx['q'][index]
        dc = ctx['dc']
        axis = self.base.axis
        scale = self.base.power_scale
        s0, s, power = fixed_contractions(self.z, dc, ctx['kdir'], scale)
        qscalar = q @ s0                                      # (B,)
        c1z, parallel, perp = responses(self.base, qscalar, ctx['wave'], training)
        dperp, ddperp = angular_slopes(self.base, qscalar)
        residual0 = self.z[:, :, None]*axis - s0[:, None, None]*axis
        bulk_residual = torch.einsum('ba,anm->bnm', q, residual0)
        residual_k = (self.z[:, None, :, None]*ctx['kdir'][None]/self.base.kernel_norm
                      - s[:, :, None, None]*axis)
        bulk_power = torch.stack([bulk_residual[..., sl].square().sum((1, 2))
                                  for sl in ANGULAR], dim=-1)/scale
        bulk_cross0 = torch.stack([
            torch.einsum('bnm,anm->ba', bulk_residual[..., sl], residual0[..., sl])
            for sl in ANGULAR], dim=-1)/scale
        bulk_cross_k = torch.stack([
            torch.einsum('bnm,aknm->bak', bulk_residual[..., sl].to(s.dtype),
                         residual_k[..., sl])
            for sl in ANGULAR], dim=-1)/scale
        c1 = (c1z - .5*(dperp*bulk_power).sum(-1))[:, None]*s0
        c1 = c1 - (perp[:, None, :]*bulk_cross0).sum(-1)
        parallel = parallel[:, 1:] + .5*(ddperp*bulk_power).sum(-1)[:, None]
        nk = s.shape[1]
        c2 = torch.zeros(q.shape[0], 3, nk, device=q.device)
        for p, (a, b) in enumerate(PAIRS):
            term_par = parallel*((s[a]*s[b].conj()).real)[None, :]
            term_perp = perp @ power[p].T
            cross = (s[a, :, None]*bulk_cross_k[:, b].conj()
                     + s[b, :, None]*bulk_cross_k[:, a].conj()).real
            c2[:, p] = -(term_par + term_perp + (dperp[:, None, :]*cross).sum(-1))
        if 'shell_average' in ctx:
            shell = c2 @ ctx['shell_average']
        else:
            shell = torch.stack([c2[:, :, SID == sh].mean(2) for sh in range(len(SHELLS))], dim=-1)
        return c1, shell*ctx['sigma3']

    def shell_response(self, ctx, index, training):
        q = ctx['q'][index]
        dc_proj, dc_residual, projection, power, cross = ctx['shell_contractions']
        scale = self.base.power_scale
        z = self.z.double()
        s0 = (z @ dc_proj).to(q.dtype)
        bulk_weights = q.double() @ z
        qscalar = q @ s0
        c1z, parallel, perp = responses(self.base, qscalar, ctx['shell_wave'], training)
        dperp, ddperp = angular_slopes(self.base, qscalar)
        residual0 = torch.einsum('ai,inm->anm', z, dc_residual)
        bulk_residual = torch.einsum('bi,inm->bnm', bulk_weights, dc_residual)
        bulk_power = torch.stack([bulk_residual[..., sl].square().sum((1, 2))
                                  for sl in ANGULAR], dim=-1).to(q.dtype)/scale
        bulk_cross0 = torch.stack([
            torch.einsum('bnm,anm->ba', bulk_residual[..., sl], residual0[..., sl])
            for sl in ANGULAR], dim=-1).to(q.dtype)/scale
        c1 = (c1z - .5*(dperp*bulk_power).sum(-1))[:, None]*s0
        c1 = c1 - (perp[:, None]*bulk_cross0).sum(-1)
        parallel = parallel[:, 1:] + .5*(ddperp*bulk_power).sum(-1)[:, None]
        pairs = []
        for a, b in (PAIRS if len(z) == 2 else ((0, 0),)):
            za, zb = z[a], z[b]
            pair_proj = torch.einsum('i,kij,j->k', za, projection, zb).to(q.dtype)
            pair_power = torch.einsum('i,kijl,j->kl', za, power, zb).to(q.dtype)/scale
            symmetric = za[:, None]*zb + zb[:, None]*za
            pair_cross = torch.einsum('ij,kijhl->khl', symmetric, cross).to(q.dtype)/scale
            angular_cross = torch.einsum('bhl,khl->bk', bulk_weights.to(q.dtype)[:, :, None]*dperp[:, None],
                                         pair_cross)
            pairs.append(-(parallel*pair_proj + perp@pair_power.T + angular_cross))
        return c1, torch.stack(pairs, dim=1)*ctx['sigma3']


def stats(pred, ref):
    err = (pred-ref).square().mean()
    return dict(rmse=float(err.sqrt()), r2=float(1-err/ref.var(unbiased=False)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--save-checkpoints', action='store_true',
                   help='Save weights at the periodic bulk evaluation epochs')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--z-init', default='electron', choices=('electron', 'unit'))
    p.add_argument('--z-lr', type=float, default=0.03, help='Adam learning rate for the element vectors')
    p.add_argument('--short-waves', type=Path)
    p.add_argument('--max-short-sem', type=float, default=20.)
    p.add_argument('--ideal-tail', action='store_true')
    p.add_argument('--base-shell-weight', choices=('directions', 'equal'), default='directions',
                   help='weight the base c2 loss by direction count or equally by shell')
    p.add_argument('--c1-weight', type=float, default=1.,
                   help='relative weight of the normalized c1 loss')
    p.add_argument('--base-aa-weight', type=float, default=1.,
                   help='relative weight of Ar-Ar in the base c2 loss')
    p.add_argument('--two-projections', action='store_true',
                   help='use two scalar projections of xi in the local free energy')
    p.add_argument('--block-labels', type=Path, help='Ar/Kr block-jackknife archive')
    p.add_argument('--sem-weight', action='store_true', help='use inverse variance of the finite-wave labels')
    p.add_argument('--sem-floor', type=float, default=5., help='SEM floor in Å³ for inverse weighting')
    p.add_argument('--short-k-cut', type=float, help='zero short-wave label weights at or above this k in Å⁻¹')
    p.add_argument('--thermo-weight', type=float, default=0.,
                   help='relative loss weight for the dimensionless inverse compressibility')
    a = p.parse_args()
    if a.ideal_tail and a.short_waves is None:
        p.error('--ideal-tail requires --short-waves')
    if not np.isfinite(a.c1_weight) or a.c1_weight <= 0:
        p.error('--c1-weight must be finite and positive')
    if not np.isfinite(a.base_aa_weight) or a.base_aa_weight <= 0:
        p.error('--base-aa-weight must be finite and positive')
    if (a.sem_weight or a.thermo_weight) and a.block_labels is None:
        p.error('--sem-weight and --thermo-weight require --block-labels')
    if not np.isfinite(a.thermo_weight) or a.thermo_weight < 0:
        p.error('--thermo-weight must be finite and nonnegative')
    if not np.isfinite(a.sem_floor) or a.sem_floor <= 0:
        p.error('--sem-floor must be finite and positive')
    if a.short_k_cut is not None and (not a.sem_weight or a.short_waves is None
                                    or not np.isfinite(a.short_k_cut) or a.short_k_cut <= 0):
        p.error('--short-k-cut requires --short-waves, --sem-weight and a positive k')
    torch.set_num_threads(a.threads); torch.manual_seed(617)
    ctx = load_labels(a.labels)
    tr, ho = ctx['train'], ctx['hold']
    if a.block_labels:
        base_sem, thermo_ref, thermo_sem = load_block_reference(a.block_labels, ctx)
    nbase = len(SHELLS)
    if a.short_waves:
        extra, measured, ideal, shell_ids = add_short_waves(ctx, a.short_waves, a.max_short_sem)
        if not measured[tr].any() or not measured[ho].any():
            raise ValueError('Expected screened short-wave labels in both splits')
        if a.sem_weight:
            fit_mask = measured
            if a.short_k_cut is not None:
                fit_mask = measured & (ctx['short_k'] < a.short_k_cut)
            extra_weights = precision_weights(ctx['short_sem_A3'], fit_mask, tr, a.sem_floor)
            extra_scale = (extra[tr].square()*extra_weights[tr]).mean().clamp_min(1e-12)
        else:
            extra_scale = masked_mean(extra[tr].square(), measured[tr]).clamp_min(1e-12)
    if a.short_waves or a.two_projections:
        weights = torch.nn.functional.one_hot(torch.as_tensor(shell_ids if a.short_waves else SID)).float()
        ctx['shell_average'] = weights / weights.sum(0)
        prepare_shell_contractions(ctx)
    z0 = torch.tensor([[ZA]*8, [ZB]*8]) if a.z_init == 'electron' else torch.ones(2, 8)
    dc = ctx['dc']; norm = dc.norm()
    axis = dc/norm
    local2 = None
    if a.two_projections:
        extra_axis, contrast = second_axis(axis)
        # Seed a small composition contrast while keeping the original DC projection.
        z0 = z0*(1 + .12*torch.tensor([[1.],[-1.]])*contrast)
    scalar_weights = z0 @ axis.square().sum(1) if a.two_projections else z0[:, 0]
    qeff = ctx['q'][tr] @ scalar_weights
    mean, std = qeff.mean(), qeff.std().clamp_min(1e-6)
    factory = SpatialXiSOG if a.two_projections else XiSOG
    base = factory(axis, norm, torch.tensor(ctx['sigma3']), mean, std, ctx['wave'][-1]).float()
    if a.two_projections:
        axes = torch.stack((axis, extra_axis))
        jac0 = torch.einsum('nm,hnm->nh', axis, axes)
        coords = ctx['q'][tr] @ (z0 @ jac0)
        local2 = TwoProjectionLocal(axes, coords.mean(0), coords.std(0).clamp_min(.05*std))
        local2.prepare(ctx)
    # Start the excess response near zero while retaining random hidden weights.
    with torch.no_grad():
        networks = (base.spatial, base.angular) if local2 is not None else (base.local, base.spatial, base.angular)
        for network in networks:
            network[-1].weight.mul_(.01)
            network[-1].bias.zero_()
    model = ZVecXi(base, z0, local2)
    network_parameters = [p for name,p in model.named_parameters() if name != 'z']
    opt = torch.optim.Adam([{'params': network_parameters},
                            {'params': [model.z], 'lr': a.z_lr}], lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    rng = torch.Generator().manual_seed(619)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.save_checkpoints:
        (a.out/'checkpoints').mkdir()
    shell_weights = (torch.as_tensor(COUNTS, dtype=ctx['c2'].dtype)
                     if a.base_shell_weight == 'directions' else torch.ones(nbase))
    shell_weights /= shell_weights.mean()
    base_weights = torch.tensor([a.base_aa_weight, 1., 1.])[:, None]*shell_weights
    if a.sem_weight:
        base_weights = base_weights*precision_weights(
            base_sem, torch.isfinite(base_sem) & (base_sem >= 0), tr, a.sem_floor)
    else:
        base_weights = base_weights.expand_as(ctx['c2'])
    s1 = ctx['c1'][tr].square().mean().clamp_min(1e-12)
    s2 = (ctx['c2'][tr].square()*base_weights[tr]).mean().clamp_min(1e-12)
    # Keep the ideal-tail normalization tied to the reference baseline.
    direction_weight = torch.as_tensor(COUNTS, dtype=ctx['c2'].dtype)
    tail_scale = (ctx['c2'][tr].square()*direction_weight).mean()/direction_weight.mean()
    tail_scale = tail_scale.clamp_min(1e-12)
    report = dict(model='z8_xi_sog', z_init=a.z_init, parameters=sum(x.numel() for x in model.parameters()),
                  trainable_z=model.z.numel(), lr=a.lr, z_lr=a.z_lr,
                  base_shell_weight=a.base_shell_weight, c1_weight=a.c1_weight,
                  base_aa_weight=a.base_aa_weight, two_projections=a.two_projections,
                  sem_weight=a.sem_weight, thermo_weight=a.thermo_weight, epochs=[])
    if a.block_labels:
        report.update(block_labels=str(a.block_labels), sem_floor_A3=a.sem_floor,
                      short_k_cut_A_minus1=a.short_k_cut)
    if a.thermo_weight:
        thermo_precision = thermo_sem.clamp_min(.05).square().reciprocal()
        thermo_precision = thermo_precision/thermo_precision[tr].mean()
        thermo_scale = (thermo_ref[tr].square()*thermo_precision[tr]).mean().clamp_min(1e-12)
    if a.short_waves:
        report['short_waves'] = dict(labels=str(a.short_waves), max_sem_A3=a.max_short_sem,
                                     retained=[int(measured[i].sum()) for i in (tr, ho)],
                                     ideal_tail=a.ideal_tail,
                                     ideal_candidates=[int(ideal[i].sum()) for i in (tr, ho)])
    def prediction(index, training):
        if not a.thermo_weight and (training or a.block_labels is None):
            return (*model(ctx, index, training), None)
        q = ctx['q'][index].detach().requires_grad_(True)
        c1, c2 = model({**ctx, 'q': q}, torch.arange(len(q)), True)
        composition = (q/q.sum(1, keepdim=True)).detach()
        slope, = torch.autograd.grad((c1*composition).sum(), q, create_graph=training,
                                     retain_graph=training)
        inverse = 1-q.sum(1)*(slope*composition).sum(1)
        return c1, c2, inverse

    def evaluate(index, training=False):
        c1, c2, inverse = prediction(index, training)
        base_c2 = c2[:, :, :nbase]
        result = dict(c1=stats(c1, ctx['c1'][index]),
                      c1_species={name: stats(c1[:, i], ctx['c1'][index,i])
                                  for i, name in enumerate(('Ar','Kr'))},
                      c2=stats(base_c2, ctx['c2'][index]),
                      pairs={n: stats(base_c2[:, k], ctx['c2'][index][:, k])
                             for k, n in enumerate(('AA', 'AB', 'BB'))})
        if a.short_waves:
            pred = c2[:, :, nbase:]
            keep = measured[index]
            result['short_c2_A3'] = stats(pred[keep], extra[index][keep])
            result['short_pairs_A3'] = {name: stats(pred[:,i][keep[:,i]], extra[index,i][keep[:,i]])
                                        for i,name in enumerate(('AA','AB','BB'))}
            result['ideal_tail_rms_A3'] = float(masked_mean(pred.square().mean(1), ideal[index]).sqrt())
        if inverse is not None:
            result['inverse_compressibility'] = stats(inverse, thermo_ref[index])
            result['inverse_compressibility_min'] = float(inverse.detach().min())
        return result
    # Record the untrained, from-scratch initialization before optimization.
    row0 = dict(epoch=0, loss=None, train=evaluate(tr), hold=evaluate(ho), z=model.z.detach().tolist())
    report['epochs'].append(row0)
    print('epoch0 (from-scratch initialization):', json.dumps(row0['hold']), flush=True)
    for epoch in range(1, a.epochs+1):
        order = tr[torch.randperm(len(tr), generator=rng)]
        losses = []
        for ids in order.split(a.batch):
            opt.zero_grad(set_to_none=True)
            c1, c2, inverse = prediction(ids, True)
            l1 = (c1-ctx['c1'][ids]).square().mean()/s1
            l2 = ((c2[:, :, :nbase]-ctx['c2'][ids]).square()*base_weights[ids]).mean()/s2
            terms = [l1, l2]
            if a.short_waves:
                pred = c2[:, :, nbase:]
                err = (pred-extra[ids]).square()
                extra_loss = ((err*extra_weights[ids]).mean() if a.sem_weight
                              else masked_mean(err, measured[ids]))
                terms.append(extra_loss/extra_scale)
                if a.ideal_tail:
                    terms.append(masked_mean(pred.square().mean(1), ideal[ids])/tail_scale)
            total = a.c1_weight*terms[0]+sum(terms[1:])
            if inverse is not None:
                thermo = ((inverse-thermo_ref[ids]).square()*thermo_precision[ids]).mean()/thermo_scale
                terms.append(thermo)
                total = total + a.thermo_weight*thermo
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack([term.detach() for term in terms]))
        scheduler.step()
        if epoch in (1, 5) or epoch % 10 == 0 or epoch == a.epochs:
            row = dict(epoch=epoch, loss=torch.stack(losses).mean(0).tolist(),
                       train=evaluate(tr), hold=evaluate(ho), z=model.z.detach().tolist())
            report['epochs'].append(row); print(json.dumps(row), flush=True)
            if a.save_checkpoints:
                torch.save(dict(model='z8_xi_sog', state=model.state_dict()),
                           a.out/'checkpoints'/f'{epoch:03d}.pt')
    torch.save(dict(model='z8_xi_sog', state=model.state_dict()), a.out/'weights.pt')
    (a.out/'summary.json').write_text(json.dumps(report, indent=2))
    print('saved', a.out)


if __name__ == '__main__':
    main()
