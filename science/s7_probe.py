"""Train-only S7 device acceptance. No official endpoints or S7 test references."""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import train
import s7_ppo as native
from s7_runtime import references, resume_boundary, ppo_run, tensor_sha
from rl.tasks.supermimic.runners.exporter import _SingleEncoderOnnx

SEED = 20261229
SPANS = {"sm":128, "ppo":24}


def signature(r):
    env = r.env.unwrapped
    def terms(m):
        return [[k, getattr(t.func, "__qualname__", type(t.func).__name__),
                 getattr(t,"weight",None), getattr(t,"time_out",None),
                 {name:v for name,v in t.params.items() if type(v) in (int,float,str,bool)}]
                for k,t in zip(m.active_terms, m._term_cfgs, strict=True)]
    return dict(reward=terms(env.reward_manager), termination=terms(env.termination_manager),
                sampling=r.cfg.sampling_mode, command=r.motion_cmd.cfg.sampling_mode,
                dt=env.step_dt, auto_reset=env.cfg.auto_reset, clip=r.env.clip_actions,
                events=sorted(env.cfg.events))


def instrument(r, report):
    """One-shot injection into three manager lanes, before auto-reset, never in formal runs."""
    env = r.env.unwrapped
    tm, rm = env.termination_manager, env.reward_manager
    original = tm.compute
    normal = r.env.step
    calls = 0
    total = torch.zeros(5, device=r.device, dtype=torch.long)
    rewards = []

    def inject():
        original()
        tm.terminated[:3] = tm.terminated.new_tensor([True, False, True])
        tm.time_outs[:3] = tm.time_outs.new_tensor([False, True, True])
        tm.compute = original
        return tm.dones

    if report["start"] == 0:
        tm.compute = inject

    def measured(a):
        nonlocal calls
        if calls == 0 and report["start"]:
            sampler = r._sampler
            cursor = report["boundary"]["cursor"]
            assert sampler._step == cursor
            if cursor:
                assert sampler._dones()[:,cursor-1].all()
            report["boundary"]["verified_before_step"] = True
        result = normal(a)
        _, reward, done, extras = result
        timeout = extras["time_outs"]
        assert torch.equal(done.bool(), tm.terminated | tm.time_outs)
        assert torch.equal(timeout, tm.time_outs)
        assert (env.episode_length_buf[done.bool()] == 0).all()
        scale = env.step_dt if rm._scale_by_dt else 1.
        torch.testing.assert_close(rm._step_reward.sum(-1)*scale, reward, atol=2e-5, rtol=1e-5)
        assert torch.isfinite(reward).all()
        t = r.motion_cmd.time_steps
        assert (t >= 0).all() and (t < r.motion.time_step_total).all()
        if calls == 0:
            report["sampled_frames"] = int(t.unique().numel())
            assert report["sampled_frames"] > 1
        if report["arm"] == "ppo":
            rewards.append((reward.clone(), timeout.clone()))
        total.add_(torch.stack([x.sum() for x in (done.bool(), tm.terminated,
                                                   timeout, tm.terminated & timeout,
                                                   tm.terminated & ~timeout)]))
        calls += 1
        return result

    r.env.step = measured
    def finish():
        assert calls == report["stop"]-report["start"]
        report["done"], report["terminated"], report["timeout"], report["both"], report["true_end"] = total.tolist()
        assert report["done"] == report["timeout"]+report["true_end"]
        if not report["start"]:
            assert report["both"] >= 1
    return finish, rewards


def sm_run(r, state, report):
    actor = r.policy_learner.actor
    orig = train.restore
    def restore(*args):
        orig(*args)
        report["before"] = tensor_sha(next(actor.encoders.parameters()))
    train.restore = restore
    step = r.step
    def checked():
        result = step()
        buf = r.replay_buffer
        t = buf._storage[:,(buf._step-1)%buf.buffer_size]
        tm = r.env.unwrapped.termination_manager
        assert torch.equal(t["terminated"].flatten(), tm.terminated & ~tm.time_outs)
        assert torch.equal(t["truncated"].flatten(), tm.time_outs)
        if not state["step"] and "injected" not in report:
            report["injected"] = [t[k].flatten()[:3].int().tolist() for k in ("terminated","truncated")]
        return result
    r.step = checked
    train.fit(r, "sm", state)
    report["after"] = tensor_sha(next(actor.encoders.parameters()))
    assert report["before"] != report["after"]
    row = json.loads(Path("train.jsonl").read_text().splitlines()[-1])
    assert row["step"] == train.STEPS
    report["seconds"] = row["seconds"]-state["wall"]
    return actor


@torch.no_grad()
def reference(r, actor, arm):
    actor.eval()
    td = train.observation(r)
    x = native.observations(td)
    if arm == "sm":
        net = _SingleEncoderOnnx(actor, "motion", native.WIDTHS)
        y = actor(td)
    else:
        net = actor.as_onnx(verbose=False)
        y = actor(x)
    net = torch.nn.Sequential(net, torch.nn.Hardtanh(-3.,3.)).eval()
    torch.testing.assert_close(net(x["mozi"]), y.clamp(-3,3), atol=1e-4, rtol=1e-5)
    cpu = net.cpu()
    traced = torch.jit.trace(cpu, x["mozi"][:1].cpu())
    torch.testing.assert_close(traced(x["mozi"][:8].cpu()), y[:8].cpu().clamp(-3,3),
                               atol=1e-4, rtol=1e-5)
    traced.save("reference.pt")


def main(arm, phase, revision):
    if not __debug__ or phase not in ("first","resume") or arm not in SPANS:
        raise ValueError("probe only")
    rows = references()
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    start = 0 if phase == "first" else SPANS[arm]
    train.N = 2048 if arm == "sm" else 4096
    span = 48 if arm == "ppo" and start else SPANS[arm]
    train.STEPS = start + span
    train.INTERVAL = SPANS[arm]
    if start:
        previous = json.loads(Path("../first/probe.json").read_bytes())
        assert train.digest(Path("latest.pt")) == previous["checkpoint"]
    state = train.journal("probe-"+arm, SEED, revision)
    assert state["step"] == start
    seam = resume_boundary(state,train.N)
    r = train.environment(SEED, Path.cwd(), "sm")
    try:
        assert r.motion.time_step_total == 2528373 and r.motion.num_clips == 579
        assert {p.name for p in r.motion.files} == {Path(t["file"]).name for t in rows}
        assert r._sampler is not None and r.env.unwrapped.cfg.auto_reset
        report = dict(boundary=seam, arm=arm, start=start, stop=train.STEPS, envs=train.N, seed=SEED,
                      git_commit=revision, lock=train.digest(train.LOCK), motion=r.motion.sha256,
                      device=torch.cuda.get_device_name(), task=signature(r))
        finish, rewards = instrument(r, report)
        actor = sm_run(r,state,report) if arm == "sm" else ppo_run(r,state,report,rewards)
        finish()
        if start:
            assert previous["after"] == report["before"]
            report["parent"] = previous["checkpoint"]
            reference(r, actor, arm)
            report["reference"] = train.digest(Path("reference.pt"))
        report.update(peak_bytes=torch.cuda.max_memory_allocated(),
                      reserved_bytes=torch.cuda.max_memory_reserved(),
                      transitions_s=train.N*span/report["seconds"],
                      checkpoint=train.digest(Path("latest.pt")),
                      onnx=train.digest(Path("policy.onnx")))
        with open("probe.json","x") as out:
            json.dump(report,out,sort_keys=True,allow_nan=False)
        print("PROBE PASS", arm, phase, report["transitions_s"], report["peak_bytes"])
    finally:
        r.logger.close()
        r.env.unwrapped.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
