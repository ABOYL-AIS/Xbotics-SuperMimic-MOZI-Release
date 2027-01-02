"""Training-only BeyondMimic motion clock and sampler checks, without Isaac simulation."""
import ast
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import torch

TRAIN = "0bc19c27560fc04f7b2819b6629b82152b94bf8492d21295e06ba1c7fe4b4ff6"
COMMANDS = "532506807c8b1b0e535f8aaa46e6c9c8180546d2"


class MotionClock:
    def __init__(self, lengths):
        self.length = lengths
        self.bins = lengths // 50 + 1
        self.ends = self.bins.cumsum(0)
        self.start = self.ends - self.bins
        self.failure = torch.zeros(int(self.ends[-1]), device=lengths.device)
        self.count = torch.zeros_like(self.failure)
        self.base = torch.repeat_interleave(.1*(lengths / lengths.sum())/self.bins, self.bins)

    def index(self, clip, frame):
        b = self.bins[clip]
        return self.start[clip] + torch.minimum((frame*b)//self.length[clip], b-1)

    def probabilities(self):
        weight = self.failure + self.base  # width-one normalized kernel
        return weight / weight.sum()

    def decode(self, ids, noise):
        clip = torch.searchsorted(self.ends, ids, right=True)
        step = ((ids-self.start[clip]+noise)/self.bins[clip]*(self.length[clip]-1)).long()
        return clip, step

    def resample(self, clip, frame, terminated):
        if torch.any(terminated):
            failed = self.index(clip[terminated], frame[terminated])
            self.count[:] = torch.bincount(failed, minlength=len(self.count))
        ids = torch.multinomial(self.probabilities(), len(frame), replacement=True)
        return self.decode(ids, torch.rand(len(ids), device=ids.device))

    def advance(self, clip, frame, terminated):
        frame = frame + 1
        reset = frame >= self.length[clip]
        if torch.any(reset):
            clip = clip.clone()
            clip[reset], frame[reset] = self.resample(clip[reset],frame[reset],terminated[reset])
        self.failure = .001*self.count + .999*self.failure
        self.count.zero_()
        return clip, frame, reset


def original(path):
    # Compare the pinned method without importing the Isaac runtime.
    raw = path.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest() == COMMANDS
    method, = [n for n in ast.walk(ast.parse(raw))
               if isinstance(n,ast.FunctionDef) and n.name=="_adaptive_sampling"]
    context = dict(Sequence=Sequence, math=math, torch=torch,
                   sample_uniform=lambda lo,hi,shape,device: lo+(hi-lo)*torch.rand(shape,device=device))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),context)
    return context[method.name]


def compare(fn, length):
    n = 4096
    clock = MotionClock(torch.tensor([length]))
    bins = length//50 + 1
    term = SimpleNamespace(terminated=torch.zeros(n,dtype=torch.bool))
    env = SimpleNamespace(termination_manager=term)
    state = SimpleNamespace(
        _env=env, bin_count=bins, motion=SimpleNamespace(time_step_total=length),
        time_steps=torch.arange(n)%length, device="cpu",
        cfg=SimpleNamespace(adaptive_uniform_ratio=.1,adaptive_kernel_size=1),
        kernel=torch.ones(1), bin_failed_count=torch.zeros(bins), _current_bin_failed=torch.zeros(bins),
        metrics={k:torch.zeros(n) for k in ("sampling_entropy","sampling_top1_prob","sampling_top1_bin")})
    for step in range(16):
        term.terminated = torch.rand(n)<(step%4)*.2
        state.time_steps[0] = length
        old = state.time_steps.clone()
        rng = torch.get_rng_state()
        fn(state,torch.arange(n))
        torch.set_rng_state(rng)
        c,t = clock.resample(torch.zeros(n,dtype=torch.long),old,term.terminated)
        assert torch.equal(t,state.time_steps) and not c.any()
        assert torch.equal(clock.count,state._current_bin_failed)
        assert torch.all(state.metrics["sampling_top1_prob"] == clock.probabilities().max())
        state.bin_failed_count = .001*state._current_bin_failed + .999*state.bin_failed_count
        state._current_bin_failed.zero_()
        _,t,reset = clock.advance(c,t,term.terminated)
        assert not reset.any() and torch.equal(clock.failure,state.bin_failed_count)
        state.time_steps += 1


def run(file, commands):
    assert __debug__
    raw = file.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TRAIN
    rows = json.loads(raw)
    assert len(rows) == 579 and all(r["split"]=="train" for r in rows)
    lengths = torch.tensor([r["steps"]+1 for r in rows])
    assert lengths.sum() == 2528373 and lengths.min()>50
    torch.set_num_threads(1)
    torch.manual_seed(20261229)
    fn = original(commands)
    for t in (int(lengths[0]),int(lengths.min()),int(lengths.max())):
        compare(fn,t)
    clock = MotionClock(lengths)
    clip = torch.arange(len(rows))
    probs = clock.probabilities()
    assert torch.all(probs>0)
    mass = torch.zeros_like(lengths,dtype=torch.float32)
    ids = torch.arange(len(probs))
    c,t = clock.decode(ids,torch.zeros_like(probs))
    mass.scatter_add_(0,c,probs)
    torch.testing.assert_close(mass,lengths/lengths.sum(),atol=1e-8,rtol=1e-5)
    assert torch.equal(clock.index(clip,0),clock.start)
    assert torch.equal(clock.index(clip,lengths),clock.ends-1)
    assert torch.equal(c[clock.start],clip) and torch.equal(c[clock.ends-1],clip)
    for eps in (0.,.9999):
        c,t = clock.decode(ids,torch.full_like(probs,eps))
        assert ((0<=t)&(t<lengths[c])).all()
    done = torch.zeros_like(clip,dtype=torch.bool)
    c,t,r = clock.advance(clip,lengths-2,done)
    assert torch.equal(t,lengths-1) and torch.equal(c,clip) and not r.any()
    c,t,r = clock.advance(c,t,done)
    assert r.all() and ((0<=t)&(t<lengths[c])).all()
    print("BM CLOCK PASS 3 x 16 x 4096 draws, 579 resets,",len(ids),"bins")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
