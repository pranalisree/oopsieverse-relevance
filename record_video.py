"""Record a short MuJoCo video of a trained policy, with live health overlay.

  MUJOCO_GL=egl python -m relevance.record_video --run runs/<...>/seed0 --episodes 2 --out videos/x.mp4
"""
import argparse, json, os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run dir with model.zip, vecnormalize.pkl, config.yaml, relevance.yaml")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--seed-offset", type=int, default=0, help="0 = training kitchen, 500 = eval kitchen")
    p.add_argument("--cameras", default="robot0_agentview_right,robot0_eye_in_hand")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--every", type=int, default=2, help="render every Nth step (higher = faster, choppier)")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--stochastic", action="store_true", help="sample actions (eval uses deterministic)")
    p.add_argument("--out", default="videos/rollout.mp4")
    a = p.parse_args()

    import imageio, mujoco
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from relevance.common import env_factory
    from relevance.weights import RelevanceConfig

    cfg = yaml.safe_load(open(os.path.join(a.run, "config.yaml")))
    relevance = RelevanceConfig.from_dict(yaml.safe_load(open(os.path.join(a.run, "relevance.yaml"))))
    venv = DummyVecEnv([env_factory(cfg, relevance, rank=0, track="all", seed_offset=a.seed_offset)])
    venv = VecNormalize.load(os.path.join(a.run, "vecnormalize.pkl"), venv)
    venv.training, venv.norm_reward = False, False
    model = PPO.load(os.path.join(a.run, "model.zip"), device="cpu")

    raw = venv.venv.envs[0].env                      # the robosuite/oopsieverse env
    m, d = raw.sim.model._model, raw.sim.data._data
    cams = []
    for c in a.cameras.split(","):
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) >= 0:
            cams.append(c)
        else:
            print(f"[video] camera '{c}' not found, skipping")
    if not cams:
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
        raise SystemExit(f"no valid cameras; available: {names}")
    renderer = mujoco.Renderer(m, a.height, a.width)

    def frame(ep, t, health):
        imgs = []
        for c in cams:
            renderer.update_scene(d, camera=c)
            imgs.append(renderer.render())
        img = np.concatenate(imgs, axis=1)
        try:
            from PIL import Image, ImageDraw
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            dmg = sorted((v, k) for k, v in health.items() if v < 100)[:3]
            txt = f"ep {ep}  step {t}   " + "   ".join(f"{k[:26]}={v:.0f}" for v, k in dmg)
            dr.rectangle([0, 0, im.width, 16], fill=(0, 0, 0))
            dr.text((4, 2), txt, fill=(255, 255, 255))
            img = np.asarray(im)
        except ImportError:
            pass
        return img

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    writer = imageio.get_writer(a.out, fps=a.fps)
    obs = venv.reset()
    ep, t = 1, 0
    writer.append_data(frame(ep, t, raw.health_snapshot()))
    while ep <= a.episodes:
        action, _ = model.predict(obs, deterministic=not a.stochastic)
        obs, _, dones, infos = venv.step(action)
        t += 1
        if dones[0]:
            em = infos[0]["episode_metrics"]
            hurt = {k: round(v, 1) for k, v in em["final_health"].items() if v < 100}
            print(f"[video] ep {ep}: success={em['success']} steps={t} damaged={json.dumps(hurt)}")
            ep, t = ep + 1, 0
            continue
        if t % a.every == 0:
            writer.append_data(frame(ep, t, raw.health_snapshot()))
    writer.close()
    venv.close()
    print(f"[video] wrote {a.out}")


if __name__ == "__main__":
    main()
