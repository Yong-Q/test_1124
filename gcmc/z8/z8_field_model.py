"""Planar energy evaluation from a trained Z8 checkpoint."""

import numpy as np
import torch

from train_z8 import SpatialXiSOG, TwoProjectionLocal, XiSOG, transform


class Z8Field(torch.nn.Module):
    def __init__(self, path, box, size):
        super().__init__()
        state = torch.load(path, map_location='cpu', weights_only=True)['state']
        keys = ('axis', 'kernel_norm', 'sigma3', 'mean', 'std', 'power_scale')
        local_state = {key[7:]: value for key, value in state.items()
                       if key.startswith('local2.')}
        factory = SpatialXiSOG if local_state else XiSOG
        self.base = factory(*(state['base.' + key] for key in keys)).double()
        self.base.load_state_dict({key[5:]: value for key, value in state.items()
                                   if key.startswith('base.')})
        self.local2 = None
        if local_state:
            self.local2 = TwoProjectionLocal(*(local_state[k] for k in ('axes', 'center', 'scale'))).double()
            self.local2.load_state_dict(local_state)
        sigma3 = (box / 10.)**3
        if not np.isclose(float(self.base.sigma3), sigma3):
            raise ValueError('Z8 checkpoint and field box use different reduced densities')
        modes = np.zeros((size // 2 + 1, 3), dtype=int)
        modes[:, 2] = np.arange(len(modes))
        kernel = torch.from_numpy(transform(modes, box, size)) / sigma3
        self.register_buffer('kernel', kernel[:, None] * state['z'].double()[None, :, :, None])

    def energy(self, q, k):
        rho_hat = torch.fft.rfft(q, dim=0)
        xi_hat = (rho_hat[:, :, None, None] * self.kernel).sum(dim=1)
        xi = torch.fft.irfft(xi_hat, n=len(q), dim=0)
        energy = self.base(xi, k)
        if self.local2 is not None:
            coords = torch.einsum('knm,hnm->kh', xi, self.local2.axes)
            coords = coords*(self.base.sigma3/self.base.kernel_norm)
            energy = energy + self.local2(coords).mean()
        return energy
