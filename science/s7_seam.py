"""Replay first-segment sampler counterexamples on CPU without touching checkpoints."""
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from rl.tasks.supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from s7_runtime import resume_boundary
import s7_runtime as runtime
from s7_train import budget
from s7_device import FIX, REV

D = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"


def check(s, step):
    n = len(s._frames)
    k = s._step
    before = {name:v.clone() for name,v in vars(s).items() if torch.is_tensor(v)}
    state = dict(step=step, extra=dict(sampler=vars(s)))
    if not k:
        assert resume_boundary(state,n) == dict(cursor=0,cut=0)
        assert all(torch.equal(getattr(s,key),v) for key,v in before.items())
        assert s._step == 0
        return
    open_lanes = ~s._dones()[:,k-1]
    def sensitivity():
        # Do not alter the original sampler or read stale data as new rewards.
        clone = copy.deepcopy(s)
        clone._rewards[:,k:] = 0.
        clone._frames[:,k:] = 0
        for key in ("_terminated","_clip_end","_timed_out"):
            getattr(clone,key)[:,k:] = False
        old = clone._returns()[:,:k]
        clone._rewards[:,k] += 1
        return clone._returns()[:,:k]-old
    delta = sensitivity()
    assert torch.equal(delta[:,-1]!=0, open_lanes)
    torch.testing.assert_close(delta[:,-1], open_lanes.float()*.99, rtol=0,atol=3e-5)
    result = resume_boundary(state,n)
    assert result == dict(cursor=k,cut=int(open_lanes.sum()))
    assert resume_boundary(state,n) == dict(cursor=k,cut=0)
    assert s._step == k
    before["_timed_out"][:,k-1] |= open_lanes
    assert all(torch.equal(getattr(s,key),v) for key,v in before.items())
    fixed = sensitivity()
    assert torch.count_nonzero(fixed) == 0
    # Termination takes priority over clip end, then ordinary timeout bootstrap.
    j = k-1
    nxt = (s._frames[:,j]+1).clamp(max=s.frame_count-1)
    v = torch.where(s._terminated[:,j],0.,
                    torch.where(s._clip_end[:,j],s.value.mean(),s.value[s._bins(nxt)]))
    torch.testing.assert_close(s._returns()[:,j],s._rewards[:,j]+.99*v)
    return dict(**result, before=int((delta[:,-1]!=0).sum()),
                after=int(torch.count_nonzero(fixed)), lanes=n)


def synthetic():
    assert resume_boundary(dict(step=0),8) is None
    for k in range(20):
        s = ReturnSampler(ReturnSamplerCfg(),8,160,8,1.)
        s.value.copy_(torch.arange(8,dtype=torch.float32))
        s._frames.fill_(38)
        s._rewards.fill_(.125)
        s._step = k
        for bit, mask in enumerate((s._terminated,s._clip_end,s._timed_out)):
            mask[:,k-1] = (torch.arange(8) & (1 << bit)).bool()
        check(s,20+k)
    for bad in (-1,1,20):
        s._step = bad
        try:
            resume_boundary(dict(step=20,extra=dict(sampler=vars(s))),8)
        except ValueError:
            continue
        raise AssertionError("invalid cursor accepted")
    print("All 20 cursors, 8 mask combinations and 3 invalid cursors passed")


def counterexample(rev,arm):
    folder, = (D/"lease").glob("*/probe-"+rev+"/"+arm+"/first")
    path = folder/"latest.pt"
    with path.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    report = json.loads((folder/"probe.json").read_bytes())
    if digest != report["checkpoint"] or rev != report["git_commit"]:
        raise ValueError("probe checkpoint")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    assert state["id"] == ("probe-"+arm,20261229,rev,report["lock"])
    assert state["step"] == report["stop"]
    tensors = state["extra"]["sampler"]
    s = ReturnSampler(ReturnSamplerCfg(),len(tensors["value"]),2528373,report["envs"],1.)
    vars(s).update({k:v.clone() if torch.is_tensor(v) else v for k,v in tensors.items()})
    result = check(s,state["step"])
    print(rev[:7],arm,json.dumps(dict(**result,checkpoint=digest),sort_keys=True))
    return result


def dry_loop():
    """Exercise the production control flow with counters, no simulation or optimizer."""
    from contextlib import ExitStack, nullcontext, redirect_stdout
    from io import StringIO
    import sys
    job = budget("ppo",42)
    counts = dict(steps=0, updates=0, resets=0, builds=0, saves=0)
    param = object()
    actor = NS(mlp=NS(parameters=lambda:iter([param])),obs_normalizer=NS(count=0))
    opt = NS(state={param:{"step":0}})
    def reset():
        counts["resets"] += 1
    def build(obs):
        counts["builds"] += 1
        assert obs == 0
        return NS(actor=actor,critic=None,optimizer=opt,storage=None,learning_rate=.001,
                  compute_returns=returns,update=update)
    def step(alg,obs,env,advance):
        assert obs == counts["steps"] and alg.actor is actor
        counts["steps"] += 1
        actor.obs_normalizer.count += job["envs"]
        return counts["steps"]
    def returns(obs):
        assert obs == counts["steps"] == (counts["updates"]+1)*24
    def update():
        counts["updates"] += 1
        opt.state[param]["step"] += 20
        return {}
    def checkpoint(state,stop,*args):
        counts["saves"] += 1
        assert stop == counts["saves"]*384
    r = NS(env=NS(reset=reset),_seed_sim_history=lambda:None,motion=None,
           motion_cmd=NS(time_steps=torch.zeros(1),_external_probs=None),_sampler=NS(_step=0))
    log = StringIO()
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(runtime.train,N=job["envs"],STEPS=job["steps"],
                            INTERVAL=384,observation=lambda r:0,checkpoint=checkpoint))
        stack.enter_context(patch.multiple(runtime.native,observations=lambda x:x,build=build,
                            step=step,export=lambda *args:None))
        stack.enter_context(patch.multiple(torch.cuda,synchronize=lambda:None,max_memory_allocated=lambda:0))
        stack.enter_context(patch.object(Path,"exists",return_value=False))
        stack.enter_context(patch.object(runtime,"open",lambda *args:nullcontext(log),create=True))
        stack.enter_context(redirect_stdout(StringIO()))
        assert runtime.ppo_run(r,dict(step=0,wall=0.)) is actor
    assert "s7_probe" not in sys.modules
    assert counts == dict(steps=24576,updates=1024,resets=1,builds=1,saves=64)
    last = json.loads(log.getvalue().splitlines()[-1])
    assert last["adam"] == 20480 and last["transitions"] == budget("sm",42)["transitions"] == 100663296
    print("PPO control flow only (mock transitions)", counts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    dry_loop()
    synthetic()
    here = Path(__file__).resolve().parent
    for name in ("s7_runtime.py","s7_probe.py","s7_train.py","s7_ppo.py","train.py"):
        assert (here/name).read_bytes() == (D/"releases"/FIX/"science"/name).read_bytes()
    import inspect
    assert Path(inspect.getfile(ReturnSampler)).read_bytes() == (
        D/"releases"/FIX/"rl/tasks/supermimic/runners/reset_sampling.py").read_bytes()
    for arm, count in (("sm",2002),("ppo",3916)):
        assert counterexample(REV,arm)["before"] == count
        result = counterexample(FIX,arm)
        folder, = (D/"lease").glob("*/probe-"+FIX+"/"+arm+"/resume")
        restored = json.loads((folder/"probe.json").read_bytes())
        assert result["before"] > 0
        assert restored["boundary"] == dict(cursor=result["cursor"],cut=result["before"],
                                             verified_before_step=True)
