"""Shared C2H4 dataset, training and external-potential utilities."""

from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from trajectory import read_states

SITE_BOND_A = 1.33


def prepare(root, out, workers, *, extract, states_file):
    states = read_states(states_file)
    bulk = sorted((s for s in states if s['kind']=='bulk' and
                   (root/'bulk'/s['id']/'DONE').is_file()), key=lambda x:x['id'])
    out.mkdir(exist_ok=True, parents=True)
    if not bulk:
        raise ValueError(f'No completed bulk states in {root}')
    cached = out/'bulk_states'
    cached.mkdir(exist_ok=True)
    snapshot = out/'included_states.json'
    if snapshot.exists():
        selected = set(json.loads(snapshot.read_text()))
        bulk = [s for s in bulk if s['id'] in selected]
        if len(bulk) != len(selected):
            raise ValueError('Previously selected bulk data are missing')
    else:
        snapshot.write_text(json.dumps([s['id'] for s in bulk],indent=2)+'\n')
    tasks = [(root/'bulk'/s['id'], s['P'], s['T'], s['S'], cached) for s in bulk]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(extract,tasks),1):
            if i % 25 == 0:
                print(f'Bulk {i}/{len(tasks)}',flush=True)
    rows = []
    for s in bulk:
        with np.load(cached/f"{s['id']}.npz") as data:
            rows.append(dict(data))
    labels = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(out/'labels.npz', state_id=[s['id'] for s in bulk], **labels)
    print('Saved',out/'labels.npz',flush=True)


def train(out, epochs, *, observable='molecular COM', initial_z=16., models=('z8', 'density')):
    import torch
    from train_z8 import XiSOG, ZVecXi, prepare_shell_contractions, SID, SHELLS, COUNTS, WAVE
    from fixed_kernel import transform
    from xi_sog import wave_data
    from density_sog import DensitySOG

    def score(a,b):
        if not b.numel():
            return dict(r2=None, rmse=None)
        mse = (a.detach()-b).square().mean()
        variance = b.var(unbiased=False)
        return dict(r2=float(1-mse/variance) if variance > 0 else None,
                    rmse=float(mse.sqrt()))

    torch.set_num_threads(1)
    with np.load(out/'labels.npz') as d:
        ids=d['state_id'].astype(int)
        box=float(d['box'][0])
        sigma3=(box/10.)**3
        q=torch.as_tensor(d['rho']*sigma3,dtype=torch.float32)
        y1=torch.as_tensor(d['c1'],dtype=torch.float32)
        y2=torch.as_tensor(d['c2'],dtype=torch.float32)
        sem=torch.as_tensor(d['c2_sem_A3'],dtype=torch.float32)
    fit,hold=[torch.as_tensor(np.flatnonzero(f)) for f in (ids%10!=5,ids%10==5)]
    modes0=np.vstack((np.zeros((1,3),dtype=int),WAVE))
    kernel=torch.as_tensor(transform(modes0,box,int(np.ceil(box/.5))),dtype=torch.complex64)
    dc=kernel[0].real
    axis=dc/dc.norm()
    k=torch.as_tensor(np.linalg.norm(modes0,axis=1)*2*np.pi/box,dtype=torch.float32)
    weight=torch.nn.functional.one_hot(torch.as_tensor(SID)).float()
    ctx=dict(q=q[:,None],dc=dc,kdir=kernel[1:],wave=wave_data(k,kernel,axis,dc.norm()),
             sigma3=sigma3,shell_average=weight/weight.sum(0))
    prepare_shell_contractions(ctx)
    shell_k=torch.as_tensor(np.sqrt(SHELLS)*2*np.pi/box,dtype=torch.float32)
    sw=torch.as_tensor(COUNTS,dtype=torch.float32)
    sw=sw/sw.mean()
    s1=y1[fit].square().mean()
    s2=(y2[fit].square()*sw).mean()
    for name in models:
        if (out/f'{name}_summary.json').is_file():
            continue
        torch.manual_seed(617)
        rng=torch.Generator().manual_seed(619)
        if name=='z8':
            z0=torch.full((1,8),initial_z)
            qz=q[fit]*initial_z
            base=XiSOG(axis,dc.norm(),torch.tensor(sigma3),qz.mean(),qz.std(),ctx['wave'][-1])
            with torch.no_grad():
                for head in (base.local,base.spatial,base.angular):
                    head[-1].weight.mul_(.01)
                    head[-1].bias.zero_()
            model=ZVecXi(base,z0)
            opt=torch.optim.Adam([{'params':model.base.parameters()},
                                  {'params':[model.z],'lr':.03}],lr=.001)
            def predict(ii,training):
                c1,c2=model(ctx,ii,training)
                return c1[:,0],c2[:,0]
        else:
            model=DensitySOG(float(q[fit].mean()),float(q[fit].std()))
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            def predict(ii,training):
                c1,c2=model.bulk(q[ii],shell_k,training)
                return c1,c2*sigma3
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
        summary=dict(model=name, observable=observable, box_A=box,
                     train=ids[fit].tolist(),hold=ids[hold].tolist(), epochs=[])
        for ep in range(1,epochs+1):
            for batch in fit[torch.randperm(len(fit),generator=rng)].split(12):
                opt.zero_grad(set_to_none=True)
                c1,c2=predict(batch,True)
                l1=(c1-y1[batch]).square().mean()/s1
                l2=((c2-y2[batch]).square()*sw).mean()/s2
                (l1+l2).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
                opt.step()
            scheduler.step()
            if ep==1 or ep%10==0 or ep==epochs:
                row=dict(epoch=ep)
                for group,ii in (('fit',fit),('hold',hold)):
                    c1,c2=predict(ii,False)
                    mask=(sem[ii]<=20)&((sem[ii]<=5)|(sem[ii]<=.30*y2[ii].abs()))
                    row[group]=dict(c1=score(c1,y1[ii]), c2=score(c2,y2[ii]),
                                    c2_low_sem=score(c2[mask],y2[ii][mask]))
                summary['epochs'].append(row)
                print(name,json.dumps(row),flush=True)
        p1,p2=predict(hold,False)
        np.savez_compressed(out/f'{name}_hold.npz',state=ids[hold],
                            c1=p1.detach().numpy(),c2=p2.detach().numpy(),
                            c1_ref=y1[hold].numpy(),c2_ref=y2[hold].numpy(),k=shell_k.numpy())
        torch.save(dict(model=name,state=model.state_dict()),out/f'{name}_weights.pt')
        if name=='z8':
            summary['z_initial']=z0.tolist()
            summary['z_final']=model.z.detach().tolist()
        (out/f'{name}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')


def potential(z, box, path):
    tokens=path.read_text().split()
    if tokens[0]!='well' or tokens[5]!='gauss':
        raise ValueError(f'{path}: unknown field format')
    on,s,w,p=map(float,tokens[1:5])
    v=on*s*(np.maximum(np.abs(z-.5*box)-.5*w*box,0)/(.5*box*(1-w)))**p if on else np.zeros_like(z)
    for height,center,width in np.array(tokens[7:],float).reshape(int(tokens[6]),3):
        v+=height*np.exp(-.5*((z-center)/width)**2)
    return v
