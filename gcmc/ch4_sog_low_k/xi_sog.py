"""Original nonlinear Xi–SOG energy and bulk response."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn


WIDTHS = (.7, 1.5, 3., 6., 9., 12.)
ANGULAR = tuple(slice(l*l, (l+1)**2) for l in range(4))


def wave_data(k, kernel, axis, norm, power_scale=None):
    lift = kernel/norm
    scalar = (lift*axis).sum(dim=(-1, -2))
    residual = lift-scalar[:, None, None]*axis
    power = torch.stack([residual[..., s].abs().square().sum((-1, -2)) for s in ANGULAR], -1)
    if power_scale is None:
        power_scale = power[1:].mean(0).clamp_min(1.e-14)
    return k, scalar.abs().square(), power/power_scale, power_scale


class XiSOG(nn.Module):
    def __init__(self, axis, norm, sigma3, mean, std, power_scale):
        super().__init__()
        for name, v in [('axis', axis), ('kernel_norm', norm), ('sigma3', sigma3),
                        ('mean', mean), ('std', std), ('power_scale', power_scale)]:
            self.register_buffer(name, v)
        self.register_buffer('excess_shift', mean.new_zeros(5), persistent=False)
        self.local = nn.Sequential(nn.Linear(1, 48), nn.Softplus(),
                                   nn.Linear(48, 48), nn.Softplus(), nn.Linear(48, 1))
        self.spatial = nn.Sequential(nn.Linear(1, 24), nn.Tanh(),
                                     nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 12))
        self.angular = nn.Sequential(nn.Linear(1, 24), nn.Tanh(),
                                     nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 4))
        self.log_width = nn.Parameter(torch.tensor(WIDTHS).log())
        with torch.no_grad():
            self.spatial[-1].weight.mul_(.1)
            self.spatial[-1].bias.zero_()
            self.angular[-1].weight.mul_(.1)
            self.angular[-1].bias.zero_()

    def normalize(self, q):
        return ((q-self.mean)/self.std)[..., None]

    def projection(self, xi):
        x = xi*(self.sigma3/self.kernel_norm)
        q = (x*self.axis).sum((-1, -2))
        return x, q

    def difference(self, k):
        return torch.expm1(-.5*(k[..., None]*self.log_width.exp()).square())

    def f_local(self, q):
        return q*self.local(self.normalize(q)).squeeze(-1)+.5*self.excess_shift[0]*q.square()

    def forward(self, xi, wave):
        """Reduced free energy from a periodic Xi field and its rFFT wave magnitudes."""
        x, q = self.projection(xi)
        residual = x-q[..., None, None]*self.axis
        ndim = q.ndim
        dims = tuple(range(ndim))
        target_shape = q.shape
        fft = torch.fft.rfftn(q, dim=dims)
        d = torch.fft.irfftn(fft[..., None]*self.difference(wave), s=target_shape, dim=dims)
        a, b = self.spatial(self.normalize(q)).chunk(2, dim=-1)
        angular = self.angular(self.normalize(q))
        power = torch.stack([residual[..., s].square().sum((-1, -2)) for s in ANGULAR], -1)
        return (self.f_local(q)+.5*(a*d.square()+b*q[..., None]*d).sum(-1)
                +.5*((angular/self.power_scale+self.excess_shift[1:])*power).sum(-1)).mean()

    def bulk(self, xi, packet, training):
        _, q = self.projection(xi)
        q = q.detach().requires_grad_()
        local = self.f_local(q)
        first, = torch.autograd.grad(local.sum(), q, create_graph=True)
        second, = torch.autograd.grad(first.sum(), q, create_graph=training, retain_graph=training)
        # Analytic slope of the smooth density-dependent SOG amplitudes.
        linear1, _, linear2, _, linear3 = self.spatial
        h1 = linear1(self.normalize(q)).tanh()
        h2 = linear2(h1).tanh()
        h1_grad = (1-h1.square())*linear1.weight[:, 0]/self.std
        h2_grad = (1-h2.square())*(h1_grad@linear2.weight.T)
        a, b = linear3(h2).chunk(2, dim=-1)
        b_grad = h2_grad@linear3.weight[6:].T
        k, projection, power, _ = packet
        d = self.difference(k)
        parallel = second[:, None]+a@d.T.square()+(b+q[:, None]*b_grad)@d.T
        perpendicular = self.angular(self.normalize(q))+self.excess_shift[1:]*self.power_scale
        rho_hessian = parallel*projection+perpendicular@power.T
        return -first, -rho_hessian, parallel, perpendicular


def verify(net, raw, wave, kernel, packet):
    copy = deepcopy(net).double()
    phase = torch.arange(64, dtype=torch.float64, device=raw.device)*2*torch.pi/64
    index = (1, 5, 12)
    for i in index:
        xi = raw[i].double()
        vectors = torch.arange(33, dtype=torch.float64, device=raw.device)*wave[i]
        base = xi.expand(len(phase), *xi.shape)
        dxi = (torch.exp(1j*phase[:, None, None])*kernel[i].to(torch.complex128)).real
        dxi = np.sqrt(2.)*dxi/copy.sigma3
        e = torch.zeros((), device=raw.device, dtype=torch.float64, requires_grad=True)
        f = copy(base+e*dxi, vectors)
        first, = torch.autograd.grad(f, e, create_graph=True)
        h, = torch.autograd.grad(first, e)
        dpacket = tuple(v.double() for v in packet)
        p1, p2, _, _ = copy.bulk(xi[None], dpacket, False)
        torch.testing.assert_close(-h, p2[0, i], rtol=2.e-5, atol=1.e-6)
        f0 = copy(base+e*copy.axis*copy.kernel_norm/copy.sigma3, vectors)
        gd, = torch.autograd.grad(f0, e)
        torch.testing.assert_close(-gd, p1[0], rtol=2.e-5, atol=1.e-6)
