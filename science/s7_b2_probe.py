"""Exercise the actual CPU mjwarp scene. Inject states only in this disposable probe."""
import mujoco
import numpy as np
import torch

from s7_b2_env import A, C, ORDER, BODIES, SCALE, KP, KD, EFFORT, INERTIA, robot, require


def assets(env, cmd):
    m = env.sim.mj_model
    require((m.nu, m.nq, m.nv, m.opt.timestep, env.cfg.decimation) == (19, 26, 25, .005, 4), "MJCF")
    home = torch.tensor([robot.HOME[j] for j in A])
    action = env.action_manager.get_term("joint_pos")
    torch.testing.assert_close(action._offset[0], home)
    require(action._target_names == list(A) and action._scale == SCALE, "action order")
    for j in C:
        a = m.actuator("robot/" + j)
        require(a.trnid[0] == m.joint("robot/" + j).id and a.forcelimited[0], "joint transmission")
        np.testing.assert_allclose([a.gainprm[0], *a.biasprm[1:3], *a.forcerange, m.joint("robot/"+j).armature[0]],
                                   [KP, -KP, -KD, -EFFORT, EFFORT, INERTIA])
    for side, body in zip(("right", "left"), ("foot", "foot_2")):
        g = m.geom(f"robot/{side}_foot_collision_1")
        require(g.bodyid[0] == m.body("robot/"+body).id and g.contype[0] != 0, "sole")
    n = env.num_envs
    u = torch.linspace(-1., 1., 19).repeat(n, 1)
    env.action_manager.process_action(u)
    env.action_manager.apply_action()
    torch.testing.assert_close(cmd.robot.data.joint_pos_target[:, ORDER],
                               home + SCALE*u - cmd.robot.data.encoder_bias[:, ORDER])
    env.scene.write_data_to_sim()
    env.sim.forward()
    # The injected qpos lives in actual Warp state; compare all tracked links to scalar MJ.
    d = mujoco.MjData(m)
    fk = []
    for i in range(n):
        d.qpos[:] = env.sim.data.qpos[i].numpy()
        d.qvel[:] = env.sim.data.qvel[i].numpy()
        mujoco.mj_forward(m, d)
        for b, body in enumerate(BODIES):
            x = d.body("robot/" + body)
            fk.append(np.abs(cmd.robot_body_pos_w[i,b].numpy() - x.xpos).max())
            q = cmd.robot_body_quat_w[i,b].numpy()
            require(min(np.linalg.norm(q - x.xquat), np.linalg.norm(q + x.xquat)) < 2e-5, "FK rotation")
        for sensor in ("robot/imu_ang_vel", "robot/imu_lin_vel"):
            require(m.sensor(sensor).objid[0] == m.site("robot/body").id, "IMU site")
            np.testing.assert_allclose(env.scene[sensor].data[i].numpy(), d.sensor(sensor).data, atol=2e-5)
    require(max(fk) < 2e-5, "FK translation")
    return float(max(fk))


def contacts(env):
    # Find a pose with multiple internal contacts on the compiled asset.
    m = env.sim.mj_model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(20261229)
    for i in range(512):
        d.qpos[:7] = [0., 0., 1., 1., 0., 0., 0.]
        d.qpos[7:] = rng.uniform(*m.jnt_range[1:].T)
        mujoco.mj_forward(m, d)
        if d.ncon >= 2 and d.sensor("self_collision_trunk_found").data.item() > 0:
            break
    else:
        raise ValueError("missing multi-contact case")
    require(all(m.geom_bodyid[g] for c in d.contact for g in c.geom), "unexpected floor")
    env.sim.data.qpos[0] = torch.from_numpy(d.qpos)
    env.sim.data.qvel[0] = 0
    env.sim.forward()
    env.scene.update(dt=env.physics_dt)
    history = env.scene["self_collision"].data.force_history
    require(history.shape == (env.num_envs, 1, 4, 3), "one slot")
    expected = (history.norm(dim=-1) > 10.).any(dim=1).sum(dim=1)
    term = env.cfg.rewards["self_collisions"]
    require(torch.equal(term.func(env, **term.params), expected), "returned slot only")
    return dict(mj_contacts=d.ncon, slots=1, returned_hits=int(expected[0]))


def reset_checks(env, cmd):
    ids = torch.arange(env.num_envs)
    lengths = cmd.clock.length
    try:
        cmd.assign(ids, ids, lengths[ids])
    except ValueError as exc:
        require(str(exc) == "cross-clip read", "wrong failure")
    else:
        raise ValueError("read outside clip")
    # Probe every independent end with live joint/root writes. Keep the
    # unaffected half unchanged while lanes ending now are re-sampled.
    cmd.clock.failure.zero_()
    env.termination_manager.terminated.zero_()
    half = env.num_envs // 2
    for first in range(0, len(lengths), half):
        clip = (ids + first) % len(lengths)
        frame = lengths[clip] - 1
        frame[half:] -= 1
        cmd.assign(ids, clip, frame)
        before = env.sim.data.qpos.clone()
        cmd._update_command()
        current = cmd.time_steps - cmd.starts[cmd.clip]
        require(((current >= 0) & (current < lengths[cmd.clip])).all(), "cross clip")
        require(torch.equal(cmd.clip[half:], clip[half:]) and torch.equal(current[half:], frame[half:]+1),
                "continued frame")
        require(torch.equal(before[half:], env.sim.data.qpos[half:]), "non-ending reset")
        require(((before[:half] != env.sim.data.qpos[:half]).any(dim=1)).all(), "no reset")
        require((env.sim.data.qpos[:half, :3] - cmd.body_pos_w[:half, 0]).abs().max() < .051, "new root")


@torch.no_grad()
def masks(vec, alg):
    env = vec.unwrapped
    cmd = env.command_manager.get_term("motion")
    ids = torch.arange(env.num_envs)
    # Synchronized controlled poses: true termination, timeout, both, neither.
    clips = ids
    frame = cmd.clock.length[clips] // 2
    cmd.assign(ids, clips, frame)
    cmd._write_reference_state_to_sim(ids, cmd.body_pos_w[:, 0], cmd.body_quat_w[:, 0],
                                      cmd.body_lin_vel_w[:, 0], cmd.body_ang_vel_w[:, 0],
                                      cmd.joint_pos, cmd.joint_vel)
    env.sim.data.qpos[[0, 2], 2] += .45
    env.episode_length_buf[:] = 0
    env.episode_length_buf[[1, 2]] = 499
    env.sim.forward()
    cmd.update_relative_body_poses()
    cmd.clock.failure.zero_()
    cmd.clock.count.zero_()
    env.sim.sense()
    env.observation_manager.compute(update_history=True)
    obs = vec.get_observations()
    torch.testing.assert_close(obs["critic"][:, :38], cmd.command)
    torch.testing.assert_close(obs["critic"][:, -57:-38],
                               cmd.robot.data.joint_pos[:, ORDER] - cmd.robot.data.default_joint_pos[:, ORDER])
    alg.act(obs)
    val = alg.transition.values.flatten().clone()
    after, reward, done, extras = vec.step(torch.zeros(env.num_envs, 19))
    failures = env.reset_terminated
    timeout = extras["time_outs"]
    require(failures[:4].tolist() == [True, False, True, False], "termination masks")
    require(timeout[:4].tolist() == [False, True, True, False], "timeout masks")
    require(torch.equal(done.bool(), failures | timeout), "done")
    idx = cmd.clock.index(clips[failures], frame[failures])
    hist = torch.bincount(idx, minlength=cmd.bin_count)
    torch.testing.assert_close(cmd.clock.failure, .001 * hist)
    require(not cmd.clock.count.any(), "EMA count clear")
    require(env.reward_manager._step_reward.shape == (env.num_envs, 9), "reward terms")
    torch.testing.assert_close(reward, env.reward_manager._step_reward.sum(1) * .02)
    alg.process_env_step(after, reward, done, extras)
    torch.testing.assert_close(alg.storage.rewards[0].flatten(), reward + alg.gamma * val * timeout)
    return dict(bootstrap=timeout[:4].tolist(), failures=failures[:4].tolist(), bins=len(hist))
