"""
Stage 1 (A): Controlled 3D Internal Representation & Object Permanence Dissection
Compares Untrained Random vs Pure_RL_3D (1000u) vs WorldModel_3D (1000u)
on IDENTICAL controlled 3D trajectories (zero behavioral confounding).
"""
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "D:/voxel_baby_exp")
from stage1_3d_world_model import (
    Voxel3DWorld, WorldModel3DNet, OBS_DIM, N_ACTIONS, fit_linear_probe
)


def run_controlled_object_permanence(model, device, n_trials=600, seed=2026):
    """
    Controlled Object Permanence Test (zero behavioral confound):
      - Phase A (t=0..1): Baby is at (2,1,0) or (3,1,0) looking directly at block (Red/Blue/Yellow)
        placed either on Floor (3,1,0) or Elevated Shelf (2,0,1). Block is VISIBLE.
      - Phase B (t=2..9): Scripted walk behind the central pillar / south side so the block
        is STRICTLY OCCLUDED / OUT OF 3x3x3 VIEW (zero block RGB pixels in obs) for k=1..8 steps.
      - Interoceptive needs are randomized independently of block color so NO shortcut exists!
    """
    rng = np.random.default_rng(seed)
    lags = [1, 2, 3, 5, 8]
    H_by_lag = {k: [] for k in lags}
    y_color = {k: [] for k in lags}
    y_spot = {k: [] for k in lags}
    vis_checks = []

    # Scripted path from (2,1,0) -> E(3,1) or stay -> S(3,2) -> S(3,3) -> W(2,3) -> W(1,3) -> S(1,4) -> E(2,4) -> E(3,4) -> Stay
    # From (2,1,0): both (3,1,0) and (2,0,1) are within 3x3x3 and unoccluded!
    # Wait: let's verify visibility at each step explicitly.
    script_actions = [6, 6, 3, 1, 1, 2, 2, 1, 3, 3]  # 2 visible steps at (2,1,0), then walk to (3,1)->(3,2)->(3,3)->(2,3)->(1,3)->(1,4)->(2,4)->(3,4)
    # Wait: if spot is (3,1,0), moving E to (3,1,0) puts baby ON the block (still visible at t=2).
    # Better: start at (2,1,0) [sees both (3,1,0) and (2,0,1)], then walk W->(1,1,0) [t=2, (3,1,0) is dx=+2 out of 3x3x3!],
    # S->(1,2,0) [t=3, pillar at (2,2,0) blocks sight!], S->(1,3,0) [t=4], E->(2,3,0) [t=5, behind pillar!],
    # E->(3,3,0) [t=6], S->(3,4,0) [t=7], W->(2,4,0) [t=8], W->(1,4,0) [t=9].
    script_actions = [6, 6, 2, 1, 1, 3, 3, 1, 2, 2]

    for tr in range(n_trials):
        env = Voxel3DWorld(np.random.default_rng(seed * 100 + tr))
        env.reset()
        env.x, env.y, env.z = 2, 1, 0
        # Independent random needs (no correlation with block color!)
        env.hunger = float(rng.uniform(8.0, 18.0))
        env.thirst = float(rng.uniform(8.0, 18.0))
        env.warmth = float(rng.uniform(8.0, 18.0))
        color = int(tr % 3)
        spot = int((tr // 3) % 2)  # 0: floor (3,1,0), 1: shelf (2,0,1)
        if spot == 0:
            env.block = [3, 1, 0, color, 50]
        else:
            env.block = [2, 0, 1, color, 50]

        obs = env.get_obs()
        vis_checks.append(bool(env.last_block_visible))
        hist = np.zeros((model.seq_len, OBS_DIM), dtype=np.float32)
        hist[-1] = obs

        occ_steps = 0
        for t, act in enumerate(script_actions):
            nobs, _, _ = env.step(act)
            # Keep block alive & never accidentally eaten
            if env.block is not None:
                env.block[4] = 50
            hist[:-1] = hist[1:]
            hist[-1] = nobs

            if not env.last_block_visible:
                occ_steps += 1
                if occ_steps in lags:
                    with torch.no_grad():
                        _, _, h = model(torch.from_numpy(hist[None, :, :]).to(device))
                    H_by_lag[occ_steps].append(h[0].cpu().numpy())
                    y_color[occ_steps].append(color)
                    y_spot[occ_steps].append(spot)

    res = {"initial_visible_pct": round(100.0 * np.mean(vis_checks), 1), "color_acc_by_lag": {}, "spot_acc_by_lag": {}, "n_by_lag": {}}
    with torch.enable_grad():
        for k in lags:
            n = len(H_by_lag[k])
            res["n_by_lag"][str(k)] = n
            if n >= 60:
                H = np.array(H_by_lag[k], dtype=np.float32)
                yc = np.array(y_color[k])
                ys = np.array(y_spot[k])
                sp = int(n * 0.8)
                res["color_acc_by_lag"][str(k)] = fit_linear_probe(H[:sp], yc[:sp], H[sp:], yc[sp:], 3, device, steps=300)
                res["spot_acc_by_lag"][str(k)] = fit_linear_probe(H[:sp], ys[:sp], H[sp:], ys[sp:], 2, device, steps=300)
            else:
                res["color_acc_by_lag"][str(k)] = -1.0
                res["spot_acc_by_lag"][str(k)] = -1.0
    return res


def run_physics_and_geometry_probes(model, device, n_episodes=60, seed=3030):
    """
    Test 2 & 3 on IDENTICAL exploratory 3D trajectories:
      - Physics transition MSE: Climb (z=0->1), Gravity Fall (z=1->0), Pillar Bump, Eat Recovery
      - Latent Disentanglement probes (Need, Height z, X, Y, Audio)
      - Effective Dimensionality (Participation Ratio) & Subspace Orthogonality
    """
    rng = np.random.default_rng(seed)
    H_all, y_need, y_z, y_x, y_y, y_aud = [], [], [], [], [], []
    phys_errs = {"climb_z0_to_z1": [], "gravity_fall": [], "pillar_bump": [], "eat_recovery": []}

    for ep in range(n_episodes):
        env = Voxel3DWorld(np.random.default_rng(seed * 100 + ep))
        obs = env.reset()
        hist = np.zeros((model.seq_len, OBS_DIM), dtype=np.float32)
        hist[-1] = obs

        for t in range(80):
            # Controlled uniform-ish exploration covering climbing, falling, eating, vocalizing
            if env.block is not None and (abs(env.x - env.block[0]) + abs(env.y - env.block[1]) + abs(env.z - env.block[2])) <= 1 and rng.random() < 0.7:
                act = 5  # Eat
            else:
                act = int(rng.integers(0, N_ACTIONS))

            px, py, pz = env.x, env.y, env.z
            had_block = (env.block is not None)
            ln = env.lowest_need()
            la = env.last_heard

            with torch.no_grad():
                seq_t = torch.from_numpy(hist[None, :, :]).to(device)
                _, _, h = model(seq_t)
                a_oh = F.one_hot(torch.tensor([act], device=device), N_ACTIONS).float()
                pred_nxt = model.wm_net(torch.cat([h, a_oh], dim=-1))[0].cpu().numpy()

            H_all.append(h[0].cpu().numpy())
            y_need.append(ln)
            y_z.append(1 if pz >= 1 else 0)
            y_x.append(px)
            y_y.append(py)
            y_aud.append(la)

            nobs, _, done = env.step(act)
            mse_all = float(np.mean((pred_nxt - nobs) ** 2))
            mse_prop = float(np.mean((pred_nxt[85:89] - nobs[85:89]) ** 2))
            mse_intero = float(np.mean((pred_nxt[81:85] - nobs[81:85]) ** 2))

            if pz == 0 and env.z == 1:
                phys_errs["climb_z0_to_z1"].append(mse_prop)
            elif pz == 1 and env.z == 0:
                phys_errs["gravity_fall"].append(mse_prop)
            elif act in (0, 1, 2, 3) and (env.x, env.y, env.z) == (px, py, pz):
                phys_errs["pillar_bump"].append(mse_all)
            if act == 5 and had_block and env.block is None:
                phys_errs["eat_recovery"].append(mse_intero)

            hist[:-1] = hist[1:]
            hist[-1] = nobs
            if done:
                break

    H = np.array(H_all, dtype=np.float32)
    # Effective Dimensionality (Participation Ratio) on centered H
    Hc = H - H.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Hc, full_matrices=False)
    eig = (s ** 2)
    eig_norm = eig / (eig.sum() + 1e-12)
    part_ratio = float(1.0 / np.sum(eig_norm ** 2))
    top3_var = float(np.sum(eig_norm[:3]) * 100.0)
    top10_var = float(np.sum(eig_norm[:10]) * 100.0)

    # Linear probes + weight matrices for subspace cosine similarity
    sp = int(len(H) * 0.8)
    def fit_probe_and_W(y_arr, n_cls):
        Xtr = torch.from_numpy(H[:sp]).to(device)
        ytr = torch.from_numpy(y_arr[:sp]).long().to(device)
        Xte = torch.from_numpy(H[sp:]).to(device)
        yte = torch.from_numpy(y_arr[sp:]).long().to(device)
        clf = nn.Linear(H.shape[1], n_cls).to(device)
        opt = torch.optim.Adam(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(300):
            opt.zero_grad()
            F.cross_entropy(clf(Xtr), ytr).backward()
            opt.step()
        with torch.no_grad():
            acc = round(100.0 * (clf(Xte).argmax(-1) == yte).float().mean().item(), 1)
            W = clf.weight.detach().cpu().numpy()  # (n_cls, D)
        return acc, W

    with torch.enable_grad():
        acc_need, W_need = fit_probe_and_W(np.array(y_need), 3)
        acc_z, W_z = fit_probe_and_W(np.array(y_z), 2)
        acc_x, W_x = fit_probe_and_W(np.array(y_x), 5)
        acc_y, W_y = fit_probe_and_W(np.array(y_y), 5)
        acc_aud, W_aud = fit_probe_and_W(np.array(y_aud), 3)

    # Mean absolute cosine similarity between normalized subspaces (lower = more orthogonal / disentangled)
    def subspace_cos(W1, W2):
        W1n = W1 / (np.linalg.norm(W1, axis=1, keepdims=True) + 1e-8)
        W2n = W2 / (np.linalg.norm(W2, axis=1, keepdims=True) + 1e-8)
        return round(float(np.mean(np.abs(W1n @ W2n.T))), 4)

    return {
        "physics_mse": {k: (round(float(np.mean(v)), 5) if len(v) > 0 else -1.0) for k, v in phys_errs.items()},
        "physics_n": {k: len(v) for k, v in phys_errs.items()},
        "probes": {
            "need_acc": acc_need,
            "height_z_acc": acc_z,
            "pos_x_acc": acc_x,
            "pos_y_acc": acc_y,
            "audio_acc": acc_aud,
        },
        "geometry": {
            "effective_dim_PR": round(part_ratio, 2),
            "top3_var_pct": round(top3_var, 1),
            "top10_var_pct": round(top10_var, 1),
            "cos_need_vs_z": subspace_cos(W_need, W_z),
            "cos_need_vs_xy": round(0.5 * (subspace_cos(W_need, W_x) + subspace_cos(W_need, W_y)), 4),
            "cos_need_vs_aud": subspace_cos(W_need, W_aud),
            "cos_z_vs_aud": subspace_cos(W_z, W_aud),
        },
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1 (A) Controlled 3D Dissection | Device: {device}", flush=True)

    models = {}
    torch.manual_seed(42)
    models["untrained"] = WorldModel3DNet().to(device)
    models["untrained"].eval()

    m_rl = WorldModel3DNet().to(device)
    m_rl.load_state_dict(torch.load("D:/voxel_baby_exp/stage1_3d_rl_baby_1000u.pt", map_location=device, weights_only=True))
    m_rl.eval()
    models["pure_rl_1000u"] = m_rl

    m_wm = WorldModel3DNet().to(device)
    m_wm.load_state_dict(torch.load("D:/voxel_baby_exp/stage1_3d_wm_baby_1000u.pt", map_location=device, weights_only=True))
    m_wm.eval()
    models["world_model_1000u"] = m_wm

    results = {}
    for name, m in models.items():
        print(f"\n=== Dissecting: {name} ===", flush=True)
        op = run_controlled_object_permanence(m, device, n_trials=600, seed=2026)
        pg = run_physics_and_geometry_probes(m, device, n_episodes=60, seed=3030)
        results[name] = {"object_permanence": op, "physics_and_geometry": pg}
        print(f"  Object Permanence (init vis={op['initial_visible_pct']}%):", flush=True)
        print(f"    Color Acc by occluded lag k: {op['color_acc_by_lag']}", flush=True)
        print(f"    Spot  Acc by occluded lag k: {op['spot_acc_by_lag']}", flush=True)
        print(f"  Physics MSE (n={pg['physics_n']}): {pg['physics_mse']}", flush=True)
        print(f"  Probes (controlled): {pg['probes']}", flush=True)
        print(f"  Geometry: {pg['geometry']}", flush=True)

    with open("D:/voxel_baby_exp/stage1_3d_dissection.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nDISSECTION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
