"""Train the original low-wavevector CH4 density SOG or Xi-SOG."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from fixed_kernel import COUNTS as SHELL_COUNTS
from fixed_kernel import SHELLS, SID, WAVE, transform
from density_sog import DensitySOG, verify as verify_density
from xi_sog import XiSOG, verify as verify_xi, wave_data


LABELS = Path(__file__).resolve().parent / 'data' / 'CH4.npz'
MODEL = 'xi_sog'
PARAMETERS = 4199
DENSITY_MODEL = 'density_sog'
DENSITY_PARAMETERS = 1427


def data(path, device, *, with_xi=True):
    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(values, device=device, dtype=dtype)

    with np.load(path, allow_pickle=False) as archive:
        order = np.argsort(archive['mu_index'])
        box = float(archive['box_A'][order[0]])
        np.testing.assert_allclose(archive['box_A'], box)
        side = int(np.ceil(box/.5))
        sigma3 = (box/10.)**3
        mu = archive['mu_index'][order]
        rho = tensor(archive['density_A_minus3'][order])
        q = rho * sigma3
        label1 = q.log() - tensor(archive['beta_mu_star'][order])
        label2 = tensor(archive['c2_k_A3'][order][:, SID] / sigma3)
        np.testing.assert_array_equal(archive['mode_norm_squared'], SHELLS)
        np.testing.assert_array_equal(archive['independent_modes'], np.tile(SHELL_COUNTS, (len(mu), 1)))
        states = archive['state_id'][order]

    modes = np.vstack((np.zeros((1, 3), dtype=int), WAVE))
    k = tensor(np.linalg.norm(modes, axis=1) * 2 * np.pi / box)
    train = tensor(np.flatnonzero(mu % 10 != 5), torch.long)
    hold = tensor(np.flatnonzero(mu % 10 == 5), torch.long)
    if (len(train), len(hold)) != (270, 30):
        raise ValueError('Expected the original 270 training and 30 holdout CH4 states')
    context = dict(box=box, n=side, sigma3=sigma3, q=q, k=k, train=train, hold=hold,
                   label1=label1, label2=label2, states=states)
    if with_xi:
        kernel = tensor(transform(modes, box, side), torch.complex64)
        dc = kernel[0].real
        norm = dc.norm()
        context.update(xi=rho[:, None, None]*dc, kernel=kernel,
                       wave=wave_data(k, kernel, dc/norm, norm))
    return context


def build(context, device, model_name=MODEL):
    q = context['q']
    train = context['train']
    mean, std = q[train].mean(), q[train].std()
    if model_name == DENSITY_MODEL:
        return DensitySOG(float(mean), float(std)).to(device)
    dc = context['kernel'][0].real
    norm = dc.norm()
    return XiSOG(dc/norm, norm, q.new_tensor(context['sigma3']), mean, std, context['wave'][-1]).to(device)


def predict(model, context, index, training, model_name=MODEL):
    if model_name == DENSITY_MODEL:
        return model.bulk(context['q'][index], context['k'][1:], training)
    c1, c2, *_ = model.bulk(context['xi'][index], context['wave'], training)
    return c1, c2[:, 1:]


def score(prediction, reference):
    error = (prediction - reference).square().mean()
    return dict(rmse=float(error.sqrt()), r2=float(1-error/reference.var(unbiased=False)),
                relative_rmse=float((error/reference.square().mean()).sqrt()))


def publish(report, out):
    partial = out / 'summary.partial'
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    partial.replace(out / 'summary.json')


def main(args):
    started = perf_counter()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    model_name = args.model
    use_xi = model_name == MODEL
    context = data(args.labels, device, with_xi=use_xi)
    torch.manual_seed(617)
    model = build(context, device, model_name)
    weights = sum(p.numel() for p in model.parameters())
    expected = PARAMETERS if use_xi else DENSITY_PARAMETERS
    assert weights == expected, (weights, expected)

    def verify():
        if use_xi:
            verify_xi(model, context['xi'], context['k'], context['kernel'], context['wave'])
        else:
            verify_density(model, context['box'], context['n'])

    verify()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = torch.Generator(device=device).manual_seed(619)
    train, hold = context['train'], context['hold']
    label1, label2 = context['label1'], context['label2']
    scale1, scale2 = label1[train].square().mean(), label2[train].square().mean()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(model=model_name, parameters=weights, K_parameters=0,
                  cases=[len(train), len(hold)], observed_waves=len(WAVE), epochs=[],
                  grid_shape=[context['n']]*3, batch=args.batch)

    def stats(index):
        batches = (predict(model, context, i, False, model_name) for i in index.split(args.batch))
        p1, p2 = (torch.cat(x).detach() for x in zip(*batches))
        sigma3 = context['sigma3']
        return dict(c1=score(p1, label1[index]), c2_A3=score(p2*sigma3, label2[index]*sigma3))

    print(json.dumps(report), flush=True)
    for epoch in range(1, args.epochs+1):
        losses = []
        shuffled = train[torch.randperm(len(train), generator=rng, device=device)]
        for ids in shuffled.split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            p1, p2 = predict(model, context, ids, True, model_name)
            l1 = (p1-label1[ids]).square().mean()/scale1
            l2 = (p2-label2[ids]).square().mean()/scale2
            (l1+l2).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
            losses.append(torch.stack((l1.detach(), l2.detach())))
        if epoch in (1, 5) or epoch % 10 == 0 or epoch == args.epochs:
            row = dict(epoch=epoch, loss=torch.stack(losses).mean(0).tolist(),
                       train=stats(train), holdout=stats(hold))
            report['epochs'].append(row)
            publish(report, args.out)
            print(json.dumps(row), flush=True)

    verify()
    torch.save(dict(model=model_name, domain='CH4-GCMC', state=model.state_dict()), args.out/'weights.pt')
    report['seconds'] = perf_counter() - started
    publish(report, args.out)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='new output directory')
    parser.add_argument('--model', choices=(MODEL, DENSITY_MODEL), default=MODEL)
    parser.add_argument('--labels', type=Path, default=LABELS, help='original CH4 label archive')
    parser.add_argument('--epochs', type=positive_int, default=150)
    parser.add_argument('--batch', type=positive_int, default=24)
    parser.add_argument('--device', default='cpu', help='PyTorch device, e.g. cpu or cuda')
    parser.add_argument('--threads', type=positive_int, default=1, help='PyTorch CPU thread count')
    main(parser.parse_args())
