"""Training-only common code for the matched arms and their short GPU probes."""
import hashlib
import json
import time
from pathlib import Path

import torch
import train
import s7_ppo as native
from s7_train import rollouts

HERE = Path(__file__).resolve().parent
D = train.ROOT/"s7"


def resume_boundary(state, envs):
    """Cut only unfinished lanes in the CPU copy, before either arm resets."""
    step = state["step"]
    if not step:
        return None
    sampler = state["extra"]["sampler"]
    cursor = sampler["_step"]
    masks = [sampler[k] for k in ("_terminated","_clip_end","_timed_out")]
    if (type(cursor) is not int or cursor != step % 20
            or any(m.shape != (envs,20) or m.dtype != torch.bool for m in masks)):
        raise ValueError("bad return sampler window")
    if not cursor:
        return dict(cursor=0, cut=0)
    term, end, timeout = (m[:,cursor-1] for m in masks)
    unfinished = ~(term | end | timeout)
    timeout.logical_or_(unfinished)
    return dict(cursor=cursor, cut=int(unfinished.sum()))


def references():
    native.config()
    train.TRAIN = D/"refs-v1"
    train.LOCK = HERE/"s7locks/train.json"
    plan = json.loads((HERE/"s7locks/plan.json").read_bytes())
    expected = plan["locks"]["train.json"]
    if train.digest(train.LOCK) != expected or train.digest(train.TRAIN/"train.json") != expected:
        raise ValueError("train lock")
    rows = json.loads(train.LOCK.read_bytes())
    base = train.TRAIN/"train"
    if (len(rows) != 579 or {train.TRAIN/r["file"] for r in rows} != set(base.iterdir())
            or set(plan["styles"]["train"]) != {r["style"] for r in rows}):
        raise ValueError("training population")
    for r in rows:
        p = train.TRAIN/r["file"]
        if (r["split"] != "train" or p != base/(r["name"][:-4]+".npz")
                or p.resolve() != p or train.digest(p) != r["npz"]):
            raise ValueError("training reference")
    return rows


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def ppo_run(r, state, report=None, rewards=None):
    r.env.reset()
    r._seed_sim_history()
    obs = native.observations(train.observation(r))
    alg = native.build(obs)
    if state["step"]:
        extra = state["extra"]
        alg.learning_rate = extra["lr"]
        for k,v in extra["sampler"].items():
            setattr(r._sampler, k, v.to(r.device) if torch.is_tensor(v) else v)
        if extra["probs"] is not None:
            r.motion_cmd.set_sampling_distribution(extra["probs"].to(r.device))
    train.restore(state, [alg.actor, alg.critic], [alg.optimizer])
    if state["step"]:
        assert alg.optimizer.param_groups[0]["lr"] == alg.learning_rate
        r.env.reset()
        r._seed_sim_history()
        obs = native.observations(train.observation(r))
    if report is not None:
        report["before"] = tensor_sha(next(alg.actor.mlp.parameters()))
    torch.cuda.synchronize()
    begin = time.monotonic()
    for stop in rollouts(state["step"],train.STEPS):
        for _ in range(24):
            times = r.motion_cmd.time_steps.clone()
            def advance(new, a, reward, done, timeout):
                r._advance_sim_history(new["actor"], a, done)
                term = r.env.unwrapped.termination_manager.terminated
                end = r.motion_cmd.at_clip_end
                weights = r._sampler.record(times, reward, term & ~timeout, end, timeout & ~end)
                if weights is not None:
                    r.motion_cmd.set_sampling_distribution(weights)
                return train.observation(r)
            obs = native.step(alg, obs, r.env, advance)
        s = alg.storage
        alg.compute_returns(obs)
        if rewards is not None:
            for i,(reward, timeout) in enumerate(rewards):
                target = reward + .99*torch.where(timeout, s.values[i,:,0], 0.)
                torch.testing.assert_close(s.rewards[i,:,0], target)
                ends = s.dones[i,:,0].bool()
                torch.testing.assert_close(s.returns[i,ends,0], target[ends], atol=1e-5,rtol=1e-5)
            if stop == 24:
                report["injected"] = [[float(x) for x in col[:3]] for col in
                                      (rewards[0][0], s.values[0,:,0], s.returns[0,:,0])]
                assert abs(report["injected"][1][2]) > 1e-7
            rewards.clear()
        losses = alg.update()
        torch.cuda.synchronize()
        duration = time.monotonic()-begin
        adam = int(alg.optimizer.state[next(alg.actor.mlp.parameters())]["step"])
        assert int(alg.actor.obs_normalizer.count) == train.N*stop
        assert adam == stop//24*20
        if report is not None:
            report.update(seconds=duration, losses=losses, adam=adam,
                          after=tensor_sha(next(alg.actor.mlp.parameters())))
            assert report["before"] != report["after"]
        elif stop % train.INTERVAL == 0 or Path("checkpoint.request").exists():
            row = dict(step=stop, transitions=stop*train.N, seconds=state["wall"]+duration,
                       adam=adam, losses=losses, peak_gib=torch.cuda.max_memory_allocated()/2**30)
            with open("train.jsonl","a") as out:
                print(json.dumps(row,allow_nan=False),file=out)
            print(row,flush=True)
        if stop % train.INTERVAL == 0 or stop == train.STEPS or Path("checkpoint.request").exists():
            extra = dict(lr=alg.learning_rate, probs=r.motion_cmd._external_probs,
                         sampler={k:v for k,v in vars(r._sampler).items()
                                  if torch.is_tensor(v) or k=="_step"})
            train.checkpoint(state, stop, state["wall"]+duration,
                             [alg.actor, alg.critic], [alg.optimizer], extra)
    native.export(alg.actor, Path("policy.onnx"), "probe-ppo" if report is not None else "s7-ppo", r.motion)
    return alg.actor
