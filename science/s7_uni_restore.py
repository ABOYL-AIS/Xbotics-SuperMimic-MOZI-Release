"""Native CPU load, reset, FK, observation and reward checks. Run in an empty directory."""
import sys
from pathlib import Path

import numpy as np
import torch

from s7_uni import A, BODIES, C, D, SEED, digest, make, verify


@torch.no_grad()
def check(folder):
    assert __debug__ and not any(Path.cwd().iterdir())
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rows = verify()
    source = D/"refs-v1"/rows[0]["file"]
    assert digest(source) == rows[0]["npz"]
    assert digest(D/"external/train.pt") == "e6800437a14fdc712e1f0d0c31d830785abb2eab8f7849d674b58d75429d2c7d"
    learner,_ = make(Path.cwd())
    learner.load(folder/"last.pt")
    mdp = learner.mdp
    motion = mdp.motion
    state = learner.state_dict(optimizers=False)
    assert state["iteration"] == state["ema_updates"] == 2
    assert learner.buffer.size == 0 and not learner.config.checkpoint_replay
    saved = torch.load(folder/"ckpt_000002.pt",map_location="cpu",weights_only=True)
    for key,tensor in state["models"]["policy"].items():
        assert torch.equal(tensor,saved["models"]["policy"][key])
    frames = torch.tensor([0,5,11,20])
    env = learner.env
    env.reset_to_frames(frames)
    command = env._supermimic_command
    assert torch.equal(command.f,frames)
    env.reset_to_frames(torch.tensor([9]),env_ids=torch.tensor([1]))
    assert command.f.tolist()==[0,9,11,20]
    frames = torch.arange(64)
    ref = motion.ref_state(frames)
    pos,rot,vel,ang,q,qd = ref
    xyz,_,_,_ = mdp.kin.forward(*ref)
    with np.load(source,allow_pickle=False) as x:
        at = [C.index(j) for j in A]
        bodies = [x["body_names"].tolist().index(name) for name in BODIES]
        np.testing.assert_allclose(q,x["joint_pos"][:64,at],rtol=0,atol=1e-6)
        np.testing.assert_allclose(qd,x["joint_vel"][:64,at],rtol=0,atol=1e-5)
        fk = float(np.max(abs(xyz.numpy()-x["body_pos_w"][:64,bodies])))
        assert fk < 1e-5, fk
    previous = torch.linspace(-1.,1.,19).expand_as(q)
    aux = {"f":frames}
    obs = mdp.observe(ref,previous,torch.zeros(64,23),aux)
    expected = torch.cat((-rot[:,2,:],torch.einsum("nji,nj->ni",rot,ang),q,qd,previous),1)
    torch.testing.assert_close(obs,expected)
    assert obs.shape==(64,63)
    goals = motion.goal(frames,10).reshape(64,10,53)
    torch.testing.assert_close(goals,torch.from_numpy(np.load(folder/"goals.npy")).reshape_as(goals))
    future = motion.ref_state(frames[:,None]+torch.arange(1,11))
    p,r,v,w,j,dj = future
    yaw = torch.atan2(rot[:,1,0],rot[:,0,0])
    axis = torch.zeros_like(rot)
    axis[:,0,0] = axis[:,1,1] = yaw.cos()
    axis[:,0,1],axis[:,1,0],axis[:,2,2] = yaw.sin(),-yaw.sin(),1.
    local = axis[:,None]
    parts = [(local@(p-pos[:,None]).unsqueeze(-1)).squeeze(-1),
             (local@r)[...,:2].flatten(-2), (r.transpose(-1,-2)@v[...,None]).squeeze(-1),
             (r.transpose(-1,-2)@w[...,None]).squeeze(-1),j,.1*dj]
    torch.testing.assert_close(goals,torch.cat(parts,-1),atol=1e-5,rtol=1e-5)
    base,terms = mdp.reward(ref,aux,previous,previous,terms=True)
    assert torch.isfinite(base).all() and terms["e_body_pos"].max()<1e-9
    assert not mdp.termination(ref,aux).any()
    fallen = (pos-torch.tensor([0.,0.,1.]),*ref[1:])
    assert mdp.termination(fallen,aux).all()
    delta = mdp.reward(ref,aux,previous+1,previous)-base
    torch.testing.assert_close(delta,torch.full_like(delta,19*.02*mdp.cfg.w_action_rate))
    print("UNI RESTORE PASS",state["iteration"],"empty replay, FK",fk,"terms",sorted(terms))
    env.close()


if __name__=="__main__":
    check(Path(sys.argv[1]))
