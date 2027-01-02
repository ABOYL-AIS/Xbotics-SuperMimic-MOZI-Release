"""Train-only interface checks for pinned Uni-SuperMimic on MOZI."""
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = Path(os.environ["LAB_OUT_ROOT"])/"xbotics-supermimic/sci-bench/s7"
U = Path(os.environ["LAB_REPO_ROOT"])/"xbotics-supermimic-upstream"
UNI = U/"uni-s7"
G = UNI/"tasks/src/unisupermimic_g1"
sys.path.insert(0,str(U/"mozi-stage1"))
from rl.core import hd1910m
from rl.tasks.supermimic import robot

P = json.loads((HERE/"s7_uni.json").read_bytes())
A, C = P["policy_joints"], P["tree_joints"]
BODIES = P["tracked"]
SEED = 20261229


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def verify():
    assert __debug__ and digest(HERE/"s7_uni.json") == "d4ab7dc82aec3051d568ecc1c7fee3779815021cf51bda67ce7c7118abf6fd75"
    for file,oid in P["git_blobs"].items():
        b = (UNI/file).read_bytes()
        assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest() == oid,file
    assert tuple(C)==robot.TREE_JOINTS and tuple(A)==robot.JOINTS
    assert digest(HERE/"s7locks/plan.json")==P["plan_sha256"]
    lock = json.loads((HERE/"s7locks/plan.json").read_bytes())
    assert digest(HERE/"s7locks/train.json")==lock["locks"]["train.json"]
    return json.loads((HERE/"s7locks/train.json").read_bytes())


def compact(rows, path):
    assert len(rows)==579
    starts, lengths, names = [],[],[]
    ref = torch.empty((2528373,51),dtype=torch.float32)
    cursor = 0
    for r in rows:
        f = D/"refs-v1"/r["file"]
        assert r["split"]=="train" and f.resolve()==D/"refs-v1/train"/f.name and digest(f)==r["npz"]
        with np.load(f,allow_pickle=False) as x:
            assert x["fps"].item()==50 and x["joint_names"].tolist()==C
            at = [C.index(j) for j in A]
            block = np.column_stack((x["root_pos_w"], x["root_quat_w"], x["joint_pos"][:,at],
                                     x["root_lin_vel_w"],x["root_ang_vel_w"],x["joint_vel"][:,at]))
            assert np.isfinite(block).all() and len(block)==r["steps"]+1
            starts.append(cursor)
            lengths.append(len(block))
            names.append(r["name"])
            ref[cursor:cursor+len(block)].copy_(torch.from_numpy(block))
            cursor += len(block)
    assert cursor == len(ref)
    with path.open("xb") as fp:
        torch.save(dict(ref=ref,starts=starts,lengths=lengths,names=names),fp)
    print("compact",cursor,digest(path))


def scene(folder):
    # Keep the upstream PD law and its 1/4 stall deflection action scale.
    from unisupermimic_g1.robot import _kp, _kd
    tree = ET.parse(robot.XML)
    root = tree.getroot()
    root.find("compiler").set("meshdir",str((robot.XML.parent/"../meshes").resolve()))
    world = root.find("worldbody")
    geoms = [g.attrib["name"] for g in world.iter("geom") if g.get("contype")!="0"]
    ET.SubElement(world,"geom",name="floor",type="plane",size="0 0 0.05")
    effort = float(hd1910m.summary(vin=8.)["stall_Nm"])
    inertia = hd1910m.params()["armature"]
    kp,kd = _kp(inertia),_kd(inertia)
    for a in root.find("actuator"):
        assert a.tag=="general" and a.get("joint")==a.get("name")
        a.tag="position"
        a.attrib.update(kp=str(kp),kv=str(kd),forcerange=f"{-effort} {effort}",forcelimited="true")
    for j in world.iter("joint"):
        if j.get("name") in A:
            j.set("armature",str(inertia))
    qpos = [0,0,robot.home_height(),1,0,0,0]+[robot.HOME[j] for j in C]
    ET.SubElement(ET.SubElement(root,"keyframe"),"key",name="stand",qpos=" ".join(map(str,qpos)))
    file = folder/"scene.xml"
    tree.write(file)
    return file,geoms,effort,inertia


def adapt(folder):
    # Redirect only the downstream task package to a private working copy.
    import unisupermimic_g1 as pkg
    pkg.__path__.insert(0,str(folder))
    import unisupermimic_g1.robot as constants
    file,geoms,effort,inertia = scene(folder)
    constants.NUM_JOINTS = 19
    constants.G1_JOINT_NAMES = A
    constants.TRACKED_BODIES = BODIES
    constants.COLLISION_GEOM_NAMES = tuple(geoms)
    constants.DEFAULT_JOINT_POS = dict(robot.HOME)
    constants.motor_of = lambda name: (effort,hd1910m.params()["max_velocity"],inertia)
    for name,changes in {
        "motion": {"7:36":"7:26","36:39":"26:29","39:42":"29:32","42:71":"32:51",
                   "!= 71":"!= 51","N, 71":"N, 51","!= 36":"!= 26","36 columns":"26 columns"},
        "mdp":{"= 73":"= 53","XI_DIM = 33":"XI_DIM = 23","1:30":"1:20","30:33":"20:23",
               "(3, 6, 9, 11)":"(3, 6, 8, 10)"},
        "manager_terms":{'"pelvis"':'"trunk"','"torso_link"':'"trunk"',"1:30":"1:20",
                         "(3, 6, 9, 11)":"(3, 6, 8, 10)"},
    }.items():
        src=(G/(name+".py")).read_text()
        for old,new in changes.items():
            assert old in src,old
            src=src.replace(old,new)
        (folder/(name+".py")).write_text(src)
    return file, constants.action_scale(A[0])


if __name__=="__main__" and sys.argv[1:]==["pack"]:
    compact(verify(),Path("train.pt"))

def configuration(folder, seed):
    import hydra
    from omegaconf import OmegaConf
    verify()
    scene_file,scale = adapt(folder)
    import unisupermimic_g1.registry
    from unisupermimic_g1.scripts import train_supermimic as app
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(G/"conf/supermimic")):
        cfg=hydra.compose(config_name="joint_attention")
    OmegaConf.set_struct(cfg,False)
    env=cfg.env
    env.seed=cfg.algo.seed=seed
    env.scene.model_file=str(scene_file)
    env.scene.entities.robot.update(root_body_name="trunk",joint_names=A,actuator_names=A,body_names=BODIES)
    motion=env.commands.motion
    motion.mjcf_path=str(scene_file)
    motion.motion_files=[str(D/"external/train.pt")]
    motion.src_fps=50.
    motion.context_dim=23
    motion.speed_bodies=[3,6,8,10]
    spec=app.model_spec_from_config(cfg)
    options=app.build_learner_config(cfg)
    assert (cfg.algo.num_envs,cfg.algo.iterations,options.utd,options.pi_ema)==(4096,4000,.4,.995)
    assert options.compile and options.no_sync and options.amp=="bf16"
    assert options.pi_opt==options.wm_opt=="muon" and options.action_clip==20
    return cfg, app, spec, options, scale


def build(folder, gpu, cfg, app, spec, options, scale, *, counter=None):
    from unisupermimic import SuperMimicLearner
    device="cuda:0" if gpu else "cpu"
    env=cfg.env
    motion=env.commands.motion
    if not gpu:
        from dataclasses import replace
        cfg.training.sim_backend="mujoco"
        env.autoreset_cuda_graph=False
        motion.compile=False
        options=replace(options,compile=False)
    elif counter is None:
        app.configure_backend_process_device("mjwarp",torch.device(device))
    override=app.build_env_override(cfg,learner_device=device)
    if counter is None:
        sim=app.create_env(cfg,num_envs=cfg.algo.num_envs if gpu else 4,env_cfg_override=override)
    else:
        from types import SimpleNamespace
        sim=SimpleNamespace(num_envs=cfg.algo.num_envs, seed=override["seed"])
    factory=counter or SuperMimicLearner
    learner=factory(sim,options,folder,device=device,
                actor_factory=app.actor_factory_for_spec(spec), model_spec=spec,seed=cfg.algo.seed)
    return learner,scale


def make(folder, gpu=False):
    return build(folder, gpu, *configuration(folder, SEED))


def groups(module,opt):
    indices={id(p):name for name,p in module.named_parameters() if p.requires_grad}
    muon=[indices[id(p)] for p in opt.muon_parameters]
    adam=[indices[id(p)] for group in opt.adam.param_groups for p in group["params"]]
    assert sorted(muon+adam)==sorted(indices.values()) and muon and adam
    return dict(muon=muon,adam=adam)


def probe(folder,gpu):
    import copy
    import time
    from unisupermimic import RunConfig
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    assert digest(D/"external/train.pt")=="e6800437a14fdc712e1f0d0c31d830785abb2eab8f7849d674b58d75429d2c7d"
    begin=time.monotonic()
    learner,scale=make(folder,gpu)
    config=learner.config
    mdp=learner.mdp
    assert (mdp.obs_dim,mdp.goal_dim,mdp.context_dim,mdp.codec.action_dim)==(63,530,23,19)
    motion=mdp.motion
    assert tuple(motion._ref.shape)==(2528373,51)
    torch.testing.assert_close(mdp.default_q.cpu(),torch.tensor([robot.HOME[j] for j in A],dtype=torch.float32))
    assert (motion.future_frames(motion.clip_end,10)==motion.clip_end[:,None]).all()
    pi=groups(learner.actor_module,learner.opt_pi)
    wm=groups(learner._wm_train,learner.opt_wm)
    print("GROUPS",len(pi["muon"]),len(pi["adam"]),len(wm["muon"]),len(wm["adam"]),scale)
    print("INIT",time.monotonic()-begin)
    # The probe has only two optimizer iterations. No official endpoint is consumed.
    learner.train(run=RunConfig(iterations=2,log_every=1,checkpoint_every=1))
    if gpu:
        torch.cuda.synchronize()
    elapsed=time.monotonic()-begin
    state=learner.state_dict(optimizers=False)
    assert state["ema_updates"]==2 and state["iteration"]==2
    assert state["sim_steps"]==15*learner.env.num_envs
    models=state["models"]
    first=torch.load(folder/"ckpt_000001.pt",map_location="cpu",weights_only=False)
    changed=0
    for name,v in models["policy"].items():
        if v.is_floating_point():
            live=models["policy_live"][name].cpu()
            exp=first["models"]["policy"][name].lerp(live,1-config.pi_ema)
            torch.testing.assert_close(v.cpu(),exp,rtol=1e-5,atol=1e-6)
            changed+=int(not torch.equal(live,v.cpu()))
    assert changed
    net=copy.deepcopy(learner.actor_module).cpu().eval()
    net.load_state_dict(models["policy"])
    obs=torch.randn(1,10,63)
    goal=motion.goal(torch.tensor([0],device=motion.device),10).cpu()
    np.save(folder/"goals.npy",motion.goal(torch.arange(64,device=motion.device),10).cpu().numpy())
    with torch.no_grad():
        torch.jit.trace(net,(obs,goal),check_trace=True).save(str(folder/"ema.pt"))
        torch.onnx.export(net,(obs,goal),str(folder/"ema.onnx"),opset_version=18,
                          input_names=["obs","goal"],output_names=["action"],dynamo=False)
    report=dict(seed=SEED,backend="mjwarp" if gpu else "mujoco",envs=learner.env.num_envs,
                compile=config.compile,updates=2,pi=pi,wm=wm,ema_changes=changed,scale=scale,
                steps=state["sim_steps"],onnx=digest(folder/"ema.onnx"),ref=digest(folder/"ema.pt"),
                wall=time.monotonic()-begin,train_with_init=elapsed,
                peak_bytes=torch.cuda.max_memory_allocated() if gpu else None)
    (folder/"result-probe.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("UNI PROBE",report["steps"],changed,report["wall"])
    if hasattr(learner.env,"close"):
        learner.env.close()


if __name__=="__main__" and sys.argv[1:] in (["cpu"],["gpu"]):
    probe(Path.cwd(),sys.argv[1]=="gpu")

def resume_probe(folder):
    """A fresh process resumes the two-update fixture, never a scored run."""
    import time
    from unisupermimic import RunConfig
    from unisupermimic.training.sink import SilentSink

    path = folder.parent/"uni-d/last.pt"
    assert digest(path)=="121955644926826d3487a4464f1339d5ebb12e9ed46d1db3e93cc633aa116a46"
    assert digest(D/"external/train.pt")=="e6800437a14fdc712e1f0d0c31d830785abb2eab8f7849d674b58d75429d2c7d"
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    start = time.monotonic()
    learner,_ = make(folder,True)
    learner.load(path)
    assert (learner.iteration,learner.sim_steps,learner.buffer.size)==(2,61440,0)
    print("UNI LOADED",learner.iteration,learner.sim_steps,learner.buffer.size,flush=True)
    timing = []

    class Clock(SilentSink):
        def on_checkpoint(self, path):
            torch.cuda.synchronize()
            timing.append([learner.iteration,learner.sim_steps,time.monotonic()-start])
            print("CHECKPOINT",timing[-1])

    result = learner.train(run=RunConfig(iterations=12,log_every=2,checkpoint_every=6),sink=Clock())
    assert result["completed"] and [p[:2] for p in timing]==[[6,143360],[12,204800]]
    for i,steps,_ in timing:
        checkpoint = torch.load(folder/f"ckpt_{i:06d}.pt",weights_only=True,map_location="cpu")
        assert checkpoint["iteration"]==checkpoint["ema_updates"]==i
        assert checkpoint["sim_steps"]==steps and "replay" not in checkpoint
        print("UNI SAVED",i,steps,checkpoint["ema_updates"],flush=True)
    last = torch.load(folder/"last.pt",weights_only=True,map_location="cpu")
    assert (last["iteration"],last["ema_updates"],last["sim_steps"])==(12,12,204800)
    assert "replay" not in last and last["optimizers"]
    for name,value in last["models"]["policy"].items():
        assert torch.equal(value,checkpoint["models"]["policy"][name])
    delta = timing[1][2]-timing[0][2]
    record = dict(parent=digest(path), warmup=40960, additional=143360, timing=timing,
                  seconds_with_checkpoint=delta,rate=61440/delta,
                  peak_bytes=torch.cuda.max_memory_allocated(),last=digest(folder/"last.pt"))
    (folder/"resume.json").write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
    print("UNI RESUME",record["rate"])
    learner.env.close()


if __name__=="__main__" and sys.argv[1:]==["resume"]:
    resume_probe(Path.cwd())
