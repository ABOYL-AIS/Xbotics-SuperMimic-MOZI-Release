"""CPU-only KL equivalence check on fixed synthetic observations. No simulator or scoring."""
import hashlib
import json
import os
from pathlib import Path
import sys

from s7_b2_ledger import check, digest, validate_kl
from s7_mjlab import ROOT, LOCK

ARCHIVE = ROOT / "evidence/s7/b2-kl.json"
SHA256 = "63e0e62107b14f26f32877925eefe6b566d7a0cb6ce5dddf6afa57a982ee240b"


def fingerprint(alg):
    """Digest every actor, critic, Adam and RNG tensor after each optimizer step."""
    import torch
    h = hashlib.sha256()

    def record(x):
        if isinstance(x, torch.Tensor):
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.detach().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x):
                record(k)
                record(x[k])
        elif isinstance(x, (tuple, list)):
            for v in x:
                record(v)
        else:
            h.update(repr(x).encode() + b"\0")

    record((alg.actor.state_dict(), alg.critic.state_dict(), alg.optimizer.state_dict(),
            alg.learning_rate, torch.get_rng_state()))
    return h.hexdigest()


def replay(observed):
    import torch
    from contextlib import nullcontext
    from tensordict import TensorDict
    from rsl_rl.algorithms import PPO
    from rsl_rl.models import MLPModel
    from rsl_rl.storage import RolloutStorage
    from s7_b2_train import observe_kl
    from s7_ppo import config

    _, cfg, options = config()
    torch.manual_seed(20261229)
    n = 8

    def fixture():
        return TensorDict({"actor": torch.randn(n, 110), "critic": torch.randn(n, 209)}, batch_size=[n])

    obs = fixture()

    def model(role, size):
        m = getattr(cfg, role)
        return MLPModel(obs, cfg.obs_groups, role, size, hidden_dims=list(m.hidden_dims),
                        activation=m.activation, obs_normalization=m.obs_normalization,
                        distribution_cfg=dict(m.distribution_cfg) if m.distribution_cfg else None)

    storage = RolloutStorage("rl", n, 24, obs, (19,), device="cpu")
    alg = PPO(model("actor", 19), model("critic", 1), storage, device="cpu", **options)
    history, native, updates = [], [], []

    def after_step(*_):
        if not observed:
            # Independent oracle, only in this test. Read the actual scalar used by PPO.
            frame = sys._getframe(1)
            while frame is not None and frame.f_code is not PPO.update.__code__:
                frame = frame.f_back
            check(frame is not None and frame.f_locals["self"] is alg, "native optimizer caller")
            native.append(float(frame.f_locals["kl_mean"]))
        history.append(fingerprint(alg))

    with alg.optimizer.register_step_post_hook(after_step), \
            (observe_kl(alg) if observed else nullcontext()) as take:
        for _ in range(2):
            with torch.no_grad():
                for _ in range(24):
                    alg.act(obs)
                    obs = fixture()
                    alg.process_env_step(obs, torch.randn(n), torch.zeros(n, dtype=torch.long), {})
                alg.compute_returns(obs)
            losses = alg.update()
            updates.append(dict(losses=losses, lr=alg.learning_rate,
                                kl=take() if observed else native[-20:]))
    check("get_kl_divergence" not in vars(alg.actor), "observer was not removed")
    return history, updates


def collect():
    import torch
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available(), "CPU only")
    torch.set_num_threads(1)
    baseline, expected = replay(False)
    logged, actual = replay(True)
    check(len(baseline) == 40 and baseline == logged, "optimization trajectory changed")
    for a, b in zip(expected, actual, strict=True):
        check(a["kl"] == b["kl"]["minibatches"] and a["lr"] == b["lr"] and a["losses"] == b["losses"],
              "native KL, learning rate or losses changed")
    return dict(protocol=LOCK, device="cpu", synthetic_seed=20261229, environments=8, rollout=24,
                updates=actual, native_kl=[r["kl"] for r in expected],
                baseline=baseline, instrumented=logged)


def validate(data):
    check(data["protocol"] == LOCK and data["device"] == "cpu" and data["synthetic_seed"] == 20261229
          and data["environments"] == 8 and data["rollout"] == 24, "fixture")
    check(len(data["updates"]) == 2 and len(set(data["baseline"])) == len(data["baseline"]) == 40
          and data["baseline"] == data["instrumented"], "Adam trajectory")
    for row, native in zip(data["updates"], data["native_kl"], strict=True):
        validate_kl(row["kl"])
        check(row["kl"]["minibatches"] == native and row["lr"] > 0, "KL mismatch")
    json.dumps(data, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        report = collect()
        validate(report)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        check(not sys.argv[1:] and digest(ARCHIVE) == SHA256, "KL receipt digest")
        validate(json.loads(ARCHIVE.read_bytes()))
        print("B2 synthetic CPU: 40 native KL observations and optimizer steps identical")
