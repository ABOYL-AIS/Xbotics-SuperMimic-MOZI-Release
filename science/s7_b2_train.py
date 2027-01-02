"""One-shot B2 runner. The CPU probe never shares a ledger with GPU jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import re
import functools
import math
from contextlib import contextmanager, nullcontext
import time
from dataclasses import asdict

PROCESS_START = time.monotonic()

import numpy as np
import onnxruntime as ort
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.models import MLPModel
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from s7_b2_env import D, PLAN, ManagerBasedRlEnv, config, sources, SCALE, KP, KD, INERTIA, EFFORT
from s7_b2_ledger import BUDGET, FORMAL, Ledger, check, claim, digest, schedule, validate_kl, write
from s7_mjlab import LOCK


def finite(x):
    if isinstance(x, dict):
        for v in x.values():
            finite(v)
    elif isinstance(x, (tuple, list)):
        for v in x:
            finite(v)
    elif isinstance(x, torch.Tensor):
        check(torch.isfinite(x).all().item(), "nonfinite tensor")
    elif isinstance(x, float):
        check(np.isfinite(x), "nonfinite scalar")


def load_actor(path, it, envs):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    finite(saved)
    count = (it+1) * 24
    check(saved["iter"] == it and saved["infos"]["env_state"]["common_step_counter"] == count,
          "saved iteration")
    for role in ("actor", "critic"):
        state = saved[role+"_state_dict"]
        check(int(state["obs_normalizer.count"]) == count*envs, "normalization count")
        var, std = state["obs_normalizer._var"], state["obs_normalizer._std"]
        check((std >= 0).all().item() and torch.allclose(std.square(), var, rtol=1e-5, atol=1e-8),
              "normalization moments")
    steps = {int(v["step"]) for v in saved["optimizer_state_dict"]["state"].values()}
    check(steps == {(it+1)*20}, "Adam steps")
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    actor = MLPModel(TensorDict({"actor":torch.zeros(1, 110)}, batch_size=[1]), cfg.obs_groups, "actor", 19,
                     hidden_dims=list(cfg.actor.hidden_dims), activation=cfg.actor.activation,
                     obs_normalization=True, distribution_cfg=cfg.actor.distribution_cfg)
    actor.load_state_dict(saved["actor_state_dict"], strict=True)
    return actor.eval()


def open_graph(file):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])


@torch.no_grad()
def compare(pt, onnx, it, envs):
    actor = load_actor(pt, it, envs)
    net = open_graph(onnx)
    inputs = torch.randn(64, 110, generator=torch.Generator().manual_seed(20261229))
    ref = actor(TensorDict({"actor": inputs}, batch_size=[64])).numpy()
    actual = np.concatenate([net.run(None, {net.get_inputs()[0].name: x[None]})[0] for x in inputs.numpy()])
    check(actual.shape == ref.shape == (64, 19), "actor shape")
    return float(np.abs(ref - actual).max())


class Runner(MjlabOnPolicyRunner):
    # Export only the normalized actor. A single baked time axis cannot
    # represent 579 independent references. Never catch export failures.
    def save(self, path, infos=None):
        begin = time.monotonic()
        it = self.current_learning_iteration
        check(Path(path).name == f"model_{it}.pt", "unexpected save path")
        self.ledger.export(it, lambda p: MjlabOnPolicyRunner.save(self, str(p), infos),
                           lambda p: self.export_policy_to_onnx(str(p.parent), p.name),
                           lambda p, o: compare(p, o, it, self.ledger.envs))
        if self.ledger.start["mode"] == "gpu-probe":
            self.save_times.append(time.monotonic() - begin)


def dry_loop():
    # Run the installed 5.0.1 control flow. Replace the expensive work with
    # counters. This proves branch timing, not that 30k updates took place.
    class Counter:
        def __init__(self):
            self.steps = self.updates = 0
            self.saved = []
            self.writer = None
            self.device = "cpu"
            self.is_distributed = False
            self.current_learning_iteration = 0
            self.env = self.alg = self.logger = self
            self.cfg = dict(num_steps_per_env=24, save_interval=500, check_for_nan=False,
                            algorithm=dict(rnd_cfg=None))
            self.log_dir = "."
            self.learning_rate = self.output_std = None
            self.rnd = None

        def to(self, device):
            return self

        def noop(self, *args, **kwargs):
            return self

        train_mode = get_observations = act = process_env_step = compute_returns = noop
        log = get_policy = stop_logging_writer = noop

        def init_logging_writer(self):
            self.writer = True

        def step(self, actions):
            self.steps += 1
            return self, self, self, {}

        def update(self):
            self.updates += 1
            return {}

        def save(self, path):
            it = self.current_learning_iteration
            check(Path(path).name == f"model_{it}.pt" and self.updates == it+1
                  and self.steps == self.updates*24, "RSL save timing")
            self.saved.append(it)

    test = Counter()
    OnPolicyRunner.learn(test, 30000)
    check(test.saved == schedule(30000) and test.steps * 4096 == PLAN["transitions"], "RSL schedule")
    return dict(branches=len(test.saved), final=test.saved[-1], simulated=test.steps * 4096)


def make_runner(vec, folder, device, seed):
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.seed, cfg.logger, cfg.upload_model = seed, "tensorboard", False
    check((cfg.save_interval, cfg.max_iterations, cfg.num_steps_per_env, cfg.clip_actions)
          == (500, 30000, 24, None), "runner configuration")
    return Runner(vec, asdict(cfg), str(folder), device=device)

@contextmanager
def observe_kl(algorithm):
    """Read the existing single-device adaptive PPO KL without a second forward pass."""
    check(not algorithm.is_multi_gpu and algorithm.schedule == "adaptive"
          and algorithm.desired_kl is not None
          and (algorithm.num_learning_epochs, algorithm.num_mini_batches) == (5, 4),
          "unexpected KL schedule")
    actor = algorithm.actor
    check("get_kl_divergence" not in vars(actor), "KL already wrapped")
    original = actor.get_kl_divergence
    batch = []

    @functools.wraps(original)
    def observe(*args, **kwargs):
        native = original(*args, **kwargs)
        # Same reduction as the pinned PPO.update. Return its original tensor untouched.
        batch.append(torch.mean(native.detach()))
        return native

    def take():
        check(len(batch) == 20, "KL batch count")
        values = torch.stack(batch).cpu().tolist()
        batch.clear()
        result = dict(count=len(values), mean=math.fsum(values)/len(values), minibatches=values)
        validate_kl(result)
        return result

    actor.get_kl_divergence = observe
    try:
        yield take
        check(not batch, "unlogged KL")
    finally:
        del actor.get_kl_divergence


def run(ledger, device, probe=None):
    start = time.monotonic()
    configure_torch_backends()
    cpu = device == "cpu"
    if not cpu:
        torch.cuda.reset_peak_memory_stats()
    evidence = dict(schedule=dry_loop()) if cpu else {}
    env = ManagerBasedRlEnv(cfg=config(ledger.envs, 42), device=device)
    vec = RslRlVecEnvWrapper(env)
    cmd = env.command_manager.get_term("motion")
    # Fail before the default reward manager can replace invalid terms with zero.
    def guard(fn):
        @functools.wraps(fn)
        def checked(*args, **kwargs):
            value = fn(*args, **kwargs)
            finite(value)
            return value
        return checked

    for term in env.reward_manager.active_terms:
        reward_cfg = env.reward_manager.get_term_cfg(term)
        reward_cfg.func = guard(reward_cfg.func)
    if cpu:
        # Separate preflight with state injections. No probe state or weights
        # are ever consumed by the GPU entry.
        from s7_b2_probe import assets, contacts, reset_checks, masks
        evidence["fk_max"] = assets(env, cmd)
        evidence["contact"] = contacts(env)
        reset_checks(env, cmd)
        evidence["ends"] = 579
        evidence["masks"] = masks(vec, make_runner(vec, ledger.folder, device, 20261229).alg)
        # Discard the injected simulator and normalization history.
        env.close()
        del vec, env, cmd
        env = ManagerBasedRlEnv(cfg=config(ledger.envs, 42), device=device)
        vec = RslRlVecEnvWrapper(env)
        for term in env.reward_manager.active_terms:
            reward_cfg = env.reward_manager.get_term_cfg(term)
            reward_cfg.func = guard(reward_cfg.func)
    runner = make_runner(vec, ledger.folder, device, 42)
    runner.ledger = ledger
    runner.save_times = []
    runner.logger.git_status_repos = []
    runner.cfg["check_for_nan"] = True
    check(runner.current_learning_iteration == 0 and env.common_step_counter == 0, "not fresh")
    original_log = runner.logger.log
    times = []
    ends = []

    def log(**kw):
        check(runner.logger.writer is not None and runner.logger.logger_type == "tensorboard", "writer")
        finite(kw["loss_dict"])
        finite(kw["action_std"])
        finite(kw['learning_rate'])
        finite(env.sim.data.qpos)
        finite(env.sim.data.qvel)
        original_log(**kw)
        seconds = kw["collect_time"] + kw["learn_time"]
        check(runner.logger.tot_timesteps == env.common_step_counter * ledger.envs, "measured budget")
        ledger.log(kw["it"], runner.logger.tot_timesteps, kw["loss_dict"], seconds,
                   kl=take_kl() if take_kl else None)
        times.append(seconds)
        if probe is not None:
            torch.cuda.synchronize()
            ends.append(time.monotonic())
        if len(times) == 1:
            evidence["cold_seconds"] = time.monotonic() - start

    runner.logger.log = log
    monitor = observe_kl(runner.alg) if ledger.start["mode"] in FORMAL else nullcontext()
    with monitor as take_kl:
        runner.learn(ledger.updates, init_at_random_ep_len=True)
    runner.logger.writer.flush()
    runner.logger.writer.close()
    check(runner.current_learning_iteration == ledger.updates-1, "final iteration")
    if not cpu:
        hot = sum(times[1:]) / (len(times)-1)
        evidence.update(hot_sps=ledger.envs*24/hot, estimated_compute_seconds=hot*29999+evidence["cold_seconds"],
                        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    if probe is not None:
        from s7_b2_gpu import estimate, sample
        # End-to-end intervals include logging and synchronization. Exclude
        # the first export from the gap between the first two log messages.
        hot = [b-a for a, b in zip(ends, ends[1:])]
        hot[0] -= runner.save_times[0]
        cold = ends[0] - PROCESS_START
        probe.update(cold_seconds=cold, hot_seconds=hot, save_seconds=runner.save_times,
                     final_sample=sample(str(probe["card"])),
                     **estimate(cold, hot, runner.save_times))
        evidence["wall"] = probe
    evidence.update(saved=ledger.saved, envs=ledger.envs, updates=ledger.count, scale=SCALE,
                    kp=KP, kd=KD, effort=EFFORT, armature=INERTIA, mode=ledger.start["mode"])
    write(ledger.folder / "metrics.json", evidence)
    env.close()
    ledger.finish()
    print("B2 PASS", json.dumps(evidence, sort_keys=True))


def interrupt(signum, frame):
    raise InterruptedError(signum)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=tuple(BUDGET))
    parser.add_argument("revision")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    check(__debug__, "optimized mode")
    check(re.fullmatch("[0-9a-f]{40}", args.revision), "entry revision")
    repo = Path(__file__).resolve().parent.parent
    for name in ("s7_b2_env.py", "s7_b2_ledger.py", "s7_b2_parity.py", "s7_b2_probe.py", "s7_b2_train.py",
                 "s7_b2_gpu.py", "s7_b2.sh", "s7_cpu.sh", "s7_uni_train.py", "s7_mjlab.py", "s7_plan.py",
                 "s7_b2_audit.py", "s7_b2_gpu_audit.py", "s7_b2_capacity.py", "s7_beyond_probe.py"):
        raw = subprocess.check_output(["git", "-C", repo, "show", args.revision+":science/"+name])
        check(raw == (repo/"science"/name).read_bytes(), name)
    sources(PLAN)
    cpu = args.mode == "cpu"
    admission = None
    probe = None
    if cpu:
        check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
              and args.folder.resolve().is_relative_to(D / "tmp"), "CPU only")
    else:
        check(os.environ.get("AIS242_B2_APPROVED") == args.mode + "@" + args.revision,
              "separate B2 authorization required")
        from s7_b2_gpu import exclusive
        if args.mode == "train4080":
            from s7_b2_capacity import archived, originals
            check(os.environ.get("AIS242_FORMAL_RELEASE") == args.revision, "separate formal release required")
            proof = archived()
            check(originals(D) == (proof["metrics"], proof["scheduler"], proof["digests"]),
                  "4080 capacity evidence changed")
        claim(D, args.mode, args.folder, args.revision)
        admission = exclusive(args.mode, torch.cuda)
        if args.mode == "gpu-probe":
            probe = dict(admission)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    ledger = Ledger(args.folder, args.mode, 42, args.revision, LOCK)
    if admission is not None:
        ledger.start["admission"] = admission
    with ledger:
        with (ledger.folder / "git_commit.txt").open("x") as f:
            print(args.revision, file=f)
        run(ledger, "cpu" if cpu else "cuda:0", probe)


if __name__ == "__main__":
    main()
