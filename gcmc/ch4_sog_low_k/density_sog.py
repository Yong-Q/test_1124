"""The 1,427-parameter CH4 GCMC density-only SOG functional."""

import numpy as np
import torch
from torch import nn


class _OriginalLocalSOG(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(1,32),nn.Softplus(),nn.Linear(32,1))
        self.amplitude = nn.Sequential(nn.Linear(1,16),nn.Tanh(),nn.Linear(16,6))
        self.linear_amplitude = nn.Sequential(nn.Linear(1,16),nn.Tanh(),nn.Linear(16,6))
        self.log_width = nn.Parameter(torch.tensor([.7,1.5,3.,6.,9.,12.]).log())

    def local_energy(self,q):
        return q*self.local(q[...,None]).squeeze(-1)

    def multipliers(self,wave):
        return torch.exp(-.5*(wave[...,None]*self.log_width.exp())**2)

    def energy(self,q,k):
        spectrum=torch.fft.rfft(q)
        filtered=torch.fft.irfft(spectrum[:,None]*self.multipliers(k),n=len(q),dim=0)
        delta=filtered-q[:,None]
        weight=self.amplitude(q[:,None])
        linear_weight=self.linear_amplitude(q[:,None])
        quadratic=weight*delta.square()
        linear=linear_weight*q[:,None]*delta
        return (self.local_energy(q)+.5*(quadratic+linear).sum(-1)).mean()

    def bulk(self,q,k,training):
        with torch.enable_grad():
            q=q.detach().requires_grad_()
            first,=torch.autograd.grad(self.local_energy(q).sum(),q,create_graph=True)
            second,=torch.autograd.grad(first.sum(),q,create_graph=training,retain_graph=training)
            difference=self.multipliers(k)-1.
            first_layer, _, last_layer = self.linear_amplitude
            hidden=first_layer(q[:,None]).tanh()
            linear_weight=last_layer(hidden)
            derivative=((1.-hidden.square())*first_layer.weight[:,0])@last_layer.weight.T
            linear_factor=linear_weight+q[:,None]*derivative
            curvature=(self.amplitude(q[:,None])[:,None]*difference.square()
                       +linear_factor[:,None]*difference).sum(-1)
        return -first,-(second[:,None]+curvature)



class DensitySOG(_OriginalLocalSOG):
    def __init__(self, center, scale):
        # Build the original base first to preserve the reference RNG order.
        super().__init__()
        self.register_buffer("density_center", torch.tensor(center))
        self.register_buffer("density_scale", torch.tensor(scale))
        self.local = nn.Sequential(nn.Linear(1, 32), nn.Softplus(),
                                   nn.Linear(32, 32), nn.Softplus(), nn.Linear(32, 1))

    def local_energy(self, q):
        density = (q - self.density_center) / self.density_scale
        return q * self.local(density[..., None]).squeeze(-1)


def build_from_state(state):
    return DensitySOG(float(state["density_center"]), float(state["density_scale"]))


def verify(model, box, side):
    """Check the bulk formulas against autograd of the energy used by Picard."""
    from copy import deepcopy

    n, mode = 15, 2
    model = deepcopy(model).cpu().double()
    q = torch.full((n,), .3, dtype=torch.float64, requires_grad=True)
    basis = np.sqrt(2.) * torch.cos(torch.arange(n, dtype=torch.float64) * (2*torch.pi*mode/n))
    k = 2*torch.pi*torch.fft.rfftfreq(n, d=box/side, dtype=torch.float64)
    first, second = model.bulk(q[:1], k[mode:mode+1], False)
    gradient, = torch.autograd.grad(model.energy(q, k), q, create_graph=True)
    hessian_wave, = torch.autograd.grad((basis*gradient).sum(), q)
    torch.testing.assert_close(-gradient.sum(), first[0], rtol=1.e-7, atol=1.e-9)
    torch.testing.assert_close(-(hessian_wave*basis).sum(), second[0, 0],
                               rtol=1.e-7, atol=1.e-9)
