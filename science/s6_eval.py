"""Independent processes for train-only calibration and frozen deployment."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import benchmark as b
from s6_plan import HERE, plan, select, encode, digest, TEST, GRID
from verify import verify_trials
from s5_eval import deviations

D=b.ROOT/'s6'
LOCK=HERE/'s6_calibration.json'
P=plan()
if LOCK.read_bytes()!=encode(P):
    raise ValueError('calibration protocol changed')


def actor(key):
    path=(b.ROOT/'s5' if key.startswith('rev-') else b.ROOT)/'jobs'/key/'policy.onnx'
    if b.sha(path)!=P['actors'][key]:
        raise ValueError(key)
    return path


def player(point):
    alpha,k,d,rate=point
    class Deployment(b.XYPlayer):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.bam.kp_fw=self.bam.kp_fw*k
            if d:
                self.bam.friction_viscous*=d
            act=self.bundle.act
            def apply(obs,step):
                raw=np.clip(act(obs,step),-3.,3.)
                diff=(1-alpha)*(raw-self.last_action)
                return self.last_action+np.clip(diff,-rate,rate)
            self.bundle.act=apply
    return Deployment


def calibrate_trial(job):
    kind,i,key,r,c=job
    dest=D/'calibration'/f'{kind}-{i}'/key
    dest.mkdir(parents=True,exist_ok=True)
    with patch.object(b,'XYPlayer',player(GRID[kind][i])):
        t=b.trial((dest,int(key.split('-')[-1]),actor(key),r,c,
                   'mj' if key.startswith('rev') else 'mx',P['steps']))
    return dict(variant=kind,index=i,key=key,**t)


def calibrate():
    if not all(r in b.locked('train') for r in P['clips']):
        raise ValueError('train mismatch')
    (D/'calibration').mkdir()
    jobs=[(kind,i,key,r,c) for kind in GRID for i in range(len(GRID[kind]))
          for key in P['actors'] for r in P['clips'] for c in P['cases']]
    with ProcessPoolExecutor(32,initializer=b.init_worker) as pool:
        rows=list(pool.map(calibrate_trial,jobs))
    b.save(D/'calibration/trials.json',rows)
    b.save(D/'calibration/frozen.json',freeze())


def freeze():
    trials=D/'calibration/trials.json'
    return dict(protocol=digest(LOCK),trials=digest(trials),
                selected=select(json.loads(trials.read_text())))


def replay(name,verify):
    kind,key=name.split('_')
    seed=int(key.split('-')[-1])
    if kind=='train':
        from s6_endpoint import endpoint
        policy=endpoint(key)
        point=None
    else:
        policy=actor(key)
        lock=HERE/'s6_frozen.json'
        if lock.read_bytes()!=encode(freeze()):
            raise ValueError('deployment changed')
        point=freeze()['selected'][kind]['point']
    if digest(HERE/'locks/test.json')!=TEST:
        raise ValueError('test lock')
    rows=b.locked('test')
    dest=D/('eval-'+name)
    if verify:
        verify_trials(rows,dest,{seed:policy},149732)
        if not (dest/'survivors.json').is_file():
            raise ValueError('missing diagnostic')
        deviations(dest,seed,rows)
    else:
        with patch.object(b,'XYPlayer',player(point) if point else b.XYPlayer):
            b.run(dest,{seed:policy},rows=rows)
        deviations(dest,seed,rows)


if __name__=='__main__':
    if sys.argv[1:] == ['calibrate']:
        calibrate()
    elif len(sys.argv)==2 or sys.argv[2:]==['--verify']:
        replay(sys.argv[1],len(sys.argv)==3)
    else:
        raise ValueError('expected KEY [--verify]')
