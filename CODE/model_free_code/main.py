
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_model_free_sarsa_fixed.py

Model-Free RL on the CRISPR 2D MDP using Tabular SARSA (on-policy TD(0)).
Environment definition is imported from crispr2d_mdp.py (do not modify that file).

Outputs (all saved in the SAME directory as this file):
  - IMAGE.png           (reward per episode curve)
  - DELTAQ.png          (max |ΔQ| per episode curve)
  - POLICY.png          (final greedy policy heatmap + arrows)
  - values_policy.txt   (values table & arrows)
  - ANIM.gif            (policy evolution snapshots)
  - VIDEO.mp4           (if imageio-ffmpeg backend available)
"""

import os, sys, math, json, io
import numpy as np
import matplotlib.pyplot as plt

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

try:
    from PIL import Image
except Exception:
    Image = None

# Import environment & helpers
sys.path.append(os.path.dirname(__file__))
from crispr2d_mdp import Crispr2DMDP, arrows_for_policy

# ---------------- Utilities ----------------
def here_path(*names):
    base = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(base, *names)

def greedy_policy(Q, s):
    return int(np.argmax(Q[s]))

def epsilon_greedy(Q, s, eps, A=5):
    if np.random.random() < eps:
        return int(np.random.randint(0, A))
    return greedy_policy(Q, s)

def render_policy_frame(env, values, policy, title):
    """Return an RGB numpy array image for the given values+policy frame."""
    if Image is None:
        return None
    grid = values[:-1].reshape(env.R, env.C)  # exclude terminal
    arrows = arrows_for_policy(env, policy)

    fig, ax = plt.subplots(figsize=(6,4), dpi=150)
    im = ax.imshow(grid)
    fig.colorbar(im, ax=ax)
    for r in range(env.R):
        for c in range(env.C):
            ax.text(c, r, arrows[r][c], ha='center', va='center', fontsize=12, weight='bold')
            ax.text(c-0.35, r+0.25, f"{grid[r,c]:.2f}", ha='left', va='center', fontsize=7)
    tr, tc = env.target_rc
    ax.scatter([tc], [tr], s=130, marker="*", color="black")
    ax.set_title(title)
    ax.set_xlabel("Columns"); ax.set_ylabel("Rows")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    arr = np.array(img)
    buf.close()
    return arr

def save_policy_png(env, values, policy, out_png, title):
    grid = values[:-1].reshape(env.R, env.C)
    arrows = arrows_for_policy(env, policy)
    plt.figure(figsize=(6,4))
    im = plt.imshow(grid)
    plt.colorbar()
    for r in range(env.R):
        for c in range(env.C):
            plt.text(c, r, arrows[r][c], ha='center', va='center', fontsize=12, weight='bold')
            plt.text(c-0.35, r+0.25, f"{grid[r,c]:.2f}", ha='left', va='center', fontsize=7)
    tr, tc = env.target_rc
    plt.scatter([tc], [tr], s=130, marker="*", color="black")
    plt.title(title); plt.xlabel("Columns"); plt.ylabel("Rows")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def dump_values_policy(env, V, pi, out_txt):
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("=== Values (R x C, no terminal) ===\n")
        vals = V[:-1].reshape(env.R, env.C)
        for r in range(env.R):
            row = " ".join(f"{vals[r,c]:8.4f}" for c in range(env.C))
            f.write(row + "\n")
        f.write("\n=== Policy (arrows) ===\n")
        arrows = arrows_for_policy(env, pi)
        for r in range(env.R):
            f.write(" ".join(arrows[r]) + "\n")

def frames_to_gif(arrays, out_gif, duration=0.5):
    if imageio is None or len(arrays) == 0:
        print("imageio not available or no frames; skipping GIF.")
        return None
    imageio.mimsave(out_gif, arrays, duration=duration)
    return out_gif

def frames_to_mp4(arrays, out_mp4, fps=2):
    if imageio is None or len(arrays) == 0:
        print("imageio not available or no frames; skipping MP4.")
        return None
    # Try explicit FFMPEG writer first
    try:
        with imageio.get_writer(out_mp4, fps=fps, codec='libx264', format='FFMPEG') as w:
            for arr in arrays:
                w.append_data(arr)
        return out_mp4
    except Exception as e1:
        # Fallback to mimsave with format
        try:
            imageio.mimsave(out_mp4, arrays, fps=fps, format='FFMPEG')
            return out_mp4
        except Exception as e2:
            print("MP4 creation failed (imageio):", e2)
            return None

# ---------------- SARSA Trainer ----------------
def sample_next(env, s, a):
    """Sample (ns, r) from the env.step distribution."""
    outcomes = env.step(s, a)  # list of (ns, p, r)
    probs = [p for (_, p, _) in outcomes]
    probs = np.array(probs, dtype=float)
    probs = probs / probs.sum()
    idx = int(np.random.choice(len(outcomes), p=probs))
    ns, _, r = outcomes[idx]
    return ns, r

def run_sarsa(env,
              episodes=6000,
              alpha=0.7,
              gamma=0.95,
              eps_start=0.25,
              eps_end=0.001,
              eps_decay_steps=1500,
              snapshot_every=50,
              tol=1e-6,
              patience=50):
    S = env.num_states(); A = 5; T = env.terminal_state()
    Q = np.zeros((S, A), dtype=float)

    def epsilon(ep):
        if ep >= eps_decay_steps: return eps_end
        return eps_start + (eps_end - eps_start) * (ep / max(1, eps_decay_steps))

    rewards = []; deltas = []; frames = []
    nochange = 0

    for ep in range(episodes):
        s = 0  # start from top-left
        eps = epsilon(ep)
        a = epsilon_greedy(Q, s, eps, A=A)
        total_r = 0.0
        max_abs_delta = 0.0

        while True:
            sp, r = sample_next(env, s, a)
            total_r += r
            if sp == T:
                td_target = r
                td_error = td_target - Q[s, a]
                Q[s, a] += alpha * td_error
                max_abs_delta = max(max_abs_delta, abs(alpha * td_error))
                break
            else:
                ap = epsilon_greedy(Q, sp, eps, A=A)
                td_target = r + gamma * Q[sp, ap]
                td_error = td_target - Q[s, a]
                Q[s, a] += alpha * td_error
                max_abs_delta = max(max_abs_delta, abs(alpha * td_error))
                s, a = sp, ap

        rewards.append(total_r)
        deltas.append(max_abs_delta)

        # Early stopping
        if max_abs_delta < tol:
            nochange += 1
        else:
            nochange = 0
        if nochange >= patience:
            print(f"Early stopping: max |ΔQ| < {tol:.2g} for {patience} episodes.")
            break

        # Snapshot
        if (ep % snapshot_every == 0) or (ep == episodes - 1):
            pi_greedy = np.argmax(Q, axis=1)
            V_est = np.max(Q, axis=1)
            arr = render_policy_frame(env, V_est, pi_greedy, f"SARSA — episode {ep}, ε={eps:.2f}")
            if arr is not None:
                frames.append(arr)

    return Q, rewards, deltas, frames

# ---------------- Main ----------------
def main():
    print("=== Model-Free Runner: SARSA (same folder outputs) ===")
    env = Crispr2DMDP(
        R=3, C=4, target_rc=(0,2),
        gamma=0.95,
        step_penalty=-0.1,
        reward_correct=10.0,
        reward_wrong=-5.0,
        slip=0.0,
        p_correct_success=0.9,
        p_wrong_as_success=0.2,
    )

    Q, rewards, deltas, frames = run_sarsa(env)

    # Graphs
    img_reward = here_path("IMAGE.png")
    plt.figure(figsize=(7,4))
    plt.plot(rewards, linewidth=1.2)
    plt.title("SARSA: Reward per Episode")
    plt.xlabel("Episode"); plt.ylabel("Reward")
    plt.tight_layout(); plt.savefig(img_reward, dpi=150); plt.close()

    img_dq = here_path("DELTAQ.png")
    plt.figure(figsize=(7,4))
    plt.plot(deltas, linewidth=1.2)
    plt.title("SARSA: Max |ΔQ| per Episode")
    plt.xlabel("Episode"); plt.ylabel("Max |ΔQ|")
    plt.tight_layout(); plt.savefig(img_dq, dpi=150); plt.close()

    # Final policy/value
    pi_final = np.argmax(Q, axis=1)
    V_final = np.max(Q, axis=1)
    policy_png = here_path("POLICY.png")
    save_policy_png(env, V_final, pi_final, policy_png, "SARSA — Final Greedy Policy")

    txt_path = here_path("values_policy.txt")
    dump_values_policy(env, V_final, pi_final, txt_path)

    # Animations
    gif_path = here_path("ANIM.gif")
    mp4_path = here_path("VIDEO.mp4")
    if len(frames) > 0:
        frames_to_gif(frames, gif_path, duration=0.5)
        frames_to_mp4(frames, mp4_path, fps=2)

    print("Artifacts saved next to this file:")
    for p in [img_reward, img_dq, policy_png, txt_path, gif_path, mp4_path]:
        print(" ", p)

if __name__ == "__main__":
    main()
