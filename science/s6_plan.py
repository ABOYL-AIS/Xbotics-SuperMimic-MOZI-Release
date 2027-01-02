"""Deployment preregistration. Never reads held-out metrics for selection."""
import hashlib
import math
import json
from pathlib import Path
from itertools import product
from s5_plan import SEEDS, TRAIN, TEST

HERE = Path(__file__).resolve().parent
ARMS = ('sm','rev-sm')
VARIANTS = ('smooth','gain','rate','combo')
GRID = {
    'smooth': [(0.08,1.,0.,6.),(0.18,1.,0.,6.)],
    'gain': [(0.,0.97,1.03,6.),(0.,1.03,0.97,6.)],
    'rate': [(0.,1.,0.,1.5),(0.,1.,0.,2.5)],
    'combo': [(a,k,d,r) for a,(k,d),r in product((.08,.18),((.97,1.03),(1.03,.97)),(1.5,2.5))],
}
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def plan():
    path=HERE/'locks/train.json'
    if digest(path)!=TRAIN:
        raise ValueError("train lock")
    data=json.loads(path.read_text())
    clips=[]
    used=set()
    for s in range(1,5):
        for row in sorted(data,key=lambda r:r['npz']):
            category=row['name'].split('_')[0].rstrip('0123456789')
            if row['subject']==s and row['steps']>=600 and category not in used:
                clips.append(row)
                used.add(category)
                break
    if len(clips)!=4:
        raise ValueError('insufficient diversity')
    actors={}
    for arm in ARMS:
        for seed in SEEDS:
            key=f'{arm}-{seed}'
            src=HERE/'evidence'/('s2' if arm=='sm' else 's5')/key/'receipt.json'
            actors[key]=json.loads(src.read_text())['done']['policy.onnx']
    return dict(train=TRAIN, clips=clips, actors=actors, steps=600,
                cases=['nominal','slip'], grid=GRID, rank=['failures','sum_g_mm','index'])

def select(rows):
    p=plan()
    result={}
    for kind,points in GRID.items():
        ranks=[]
        for i in range(len(points)):
            subset=[t for t in rows if (t['variant'],t['index'])==(kind,i)]
            expect=set(product(p['actors'],[r['name'][:-4] for r in p['clips']],p['cases']))
            if len(subset)!=len(expect):
                raise ValueError('calibration count')
            for t in subset:
                expect.remove((t['key'],t['clip'],t['case']))
                if (t['policy']!=p['actors'][t['key']] or t['n_steps']!=p['steps']
                    or t['engine']!=('mj' if t['key'].startswith('rev') else 'mx')):
                    raise ValueError('calibration mismatch')
            ranks.append([sum(t['failed'] for t in subset),math.fsum(t['g_mpjpe_mm'] for t in subset),i])
        result[kind]=dict(ranks=ranks,point=points[min(ranks)[-1]])
    if len(rows)!=sum(map(len,GRID.values()))*48:
        raise ValueError('extra trials')
    return result

def encode(v):
    return (json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()

if __name__=='__main__':
    with (HERE/'s6_calibration.json').open('xb') as f:
        f.write(encode(plan()))


def mx_steps(tick):
    if not 0 <= tick <= 24576:
        raise ValueError("outside mixed budget")
    return 128 * (tick // 256) + max(0, tick % 256 - 128)


def jobs():
    return {f"{a}-{seed}": (a, seed, 2048*24576)
            for a in ("slip-sm", "dual-sm") for seed in SEEDS}


def keys():
    return [f"{k}_{a}-{s}" for k in VARIANTS for a in ARMS for s in SEEDS] + [
        "train_"+job for job in jobs()]
