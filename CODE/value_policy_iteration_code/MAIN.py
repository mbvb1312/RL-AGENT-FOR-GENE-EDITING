
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_combined_dp_fixed.py

Runs BOTH Dynamic Programming methods on the CRISPR 2D MDP:
  1) Value Iteration
  2) Policy Iteration

Outputs (all saved in the SAME directory as this file):
  - VALUE_ITERATION_IMAGE.png        (convergence graph: max |ΔV| per iteration)
  - VALUE_ITERATION_POLICY.png       (final policy heatmap + arrows)
  - VALUE_ITERATION_values_policy.txt
  - VALUE_ITERATION_ANIM.gif         (policy/value evolution)
  - VALUE_ITERATION_VIDEO.mp4        (if ffmpeg backend available)

  - POLICY_ITERATION_IMAGE.png       (convergence graph: max |ΔV| during evaluation)
  - POLICY_ITERATION_POLICY.png      (final policy heatmap + arrows)
  - POLICY_ITERATION_values_policy.txt
  - POLICY_ITERATION_ANIM.gif        (policy improvement evolution)
  - POLICY_ITERATION_VIDEO.mp4       (if available)
"""

import os, sys, io
import numpy as np
import matplotlib.pyplot as plt

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

from PIL import Image

sys.path.append(os.path.dirname(__file__))
from crispr2d_mdp import Crispr2DMDP, arrows_for_policy

def here_path(*names):
    base = os.path.abspath(os.path.dirname(__file__))
    return os.path.join(base, *names)

def greedy_policy_from_V(env, V):
    S = env.num_states()
    T = env.terminal_state()
    pi = np.zeros(S, dtype=int)
    for s in range(S):
        if s == T:
            pi[s] = 4
            continue
        best_q, best_a = -1e18, 0
        for a in env.actions():
            q = 0.0
            for ns, p, r in env.step(s, a):
                q += p * (r + env.gamma * V[ns])
            if q > best_q:
                best_q, best_a = q, a
        pi[s] = best_a
    return pi

def render_policy_frame(env, values, policy, title):
    grid = values[:-1].reshape(env.R, env.C)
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
    ax.set_title(title); ax.set_xlabel("Columns"); ax.set_ylabel("Rows")
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    arr = np.array(Image.open(buf).convert("RGB")); buf.close()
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
    plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()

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
    try:
        with imageio.get_writer(out_mp4, fps=fps, codec='libx264', format='FFMPEG') as w:
            for arr in arrays:
                w.append_data(arr)
        return out_mp4
    except Exception as e1:
        try:
            imageio.mimsave(out_mp4, arrays, fps=fps, format='FFMPEG')
            return out_mp4
        except Exception as e2:
            print("MP4 creation failed (imageio):", e2)
            return None

def run_value_iteration(env, tol=1e-9, max_iter=2000):
    S = env.num_states(); T = env.terminal_state()
    V = np.zeros(S); deltas = []; frames = []
    for it in range(1, max_iter+1):
        V_old = V.copy()
        for s in range(S):
            if s == T: V[s] = 0.0; continue
            best = -1e18
            for a in env.actions():
                q = 0.0
                for ns, p, r in env.step(s, a):
                    q += p * (r + env.gamma * V_old[ns])
                if q > best: best = q
            V[s] = best
        delta = float(np.max(np.abs(V - V_old)))
        deltas.append(delta)
        if it <= 15 or it % 5 == 0:
            pi = greedy_policy_from_V(env, V)
            frames.append(render_policy_frame(env, V, pi, f"Value Iteration — iter {it} (Δ={delta:.2e})"))
        if delta < tol: break
    pi_final = greedy_policy_from_V(env, V)
    return V, pi_final, deltas, frames

def run_policy_iteration(env, tol=1e-9, max_improve=1000):
    S = env.num_states(); T = env.terminal_state()
    rng = np.random.default_rng(0)
    pi = rng.integers(low=0, high=5, size=S); pi[T] = 4
    eval_deltas = []; frames = []; it = 0
    while True:
        it += 1
        V = np.zeros(S)
        while True:
            V_old = V.copy()
            for s in range(S):
                if s == T: V[s] = 0.0; continue
                a = pi[s]
                q = 0.0
                for ns, p, r in env.step(s, a):
                    q += p * (r + env.gamma * V_old[ns])
                V[s] = q
            d = float(np.max(np.abs(V - V_old)))
            if d < tol: break
        eval_deltas.append(d)

        stable = True
        for s in range(S):
            if s == T: continue
            old_a = pi[s]
            best_a, best_q = old_a, -1e18
            for a in env.actions():
                q = 0.0
                for ns, p, r in env.step(s, a):
                    q += p * (r + env.gamma * V[ns])
                if q > best_q: best_q, best_a = q, a
            if best_a != old_a:
                pi[s] = best_a; stable = False

        frames.append(render_policy_frame(env, V, pi, f"Policy Iteration — improvement {it}"))
        if stable or it >= max_improve: break
    return V, pi, eval_deltas, frames

def main():
    print("=== Combined DP Runner (same folder outputs) — fixed MP4 ===")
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

    # VI
    V_vi, pi_vi, vi_deltas, vi_frames = run_value_iteration(env)
    vi_graph = here_path("VALUE_ITERATION_IMAGE.png")
    plt.figure(figsize=(7,4)); plt.plot(vi_deltas, linewidth=1.2); plt.yscale("log")
    plt.title("Value Iteration: max |ΔV| per iteration"); plt.xlabel("Iteration"); plt.ylabel("max |ΔV|")
    plt.tight_layout(); plt.savefig(vi_graph, dpi=150); plt.close()

    vi_policy_img = here_path("VALUE_ITERATION_POLICY.png")
    save_policy_png(env, V_vi, pi_vi, vi_policy_img, "Value Iteration — Final Policy")
    vi_txt = here_path("VALUE_ITERATION_values_policy.txt")
    dump_values_policy(env, V_vi, pi_vi, vi_txt)

    vi_gif = here_path("VALUE_ITERATION_ANIM.gif")
    vi_mp4 = here_path("VALUE_ITERATION_VIDEO.mp4")
    frames_to_gif(vi_frames, vi_gif, duration=0.5)
    frames_to_mp4(vi_frames, vi_mp4, fps=2)
    print("[VI] Saved graphs, policy, text, GIF, MP4.")

    # PI
    V_pi, pi_pi, pi_eval_deltas, pi_frames = run_policy_iteration(env)
    pi_graph = here_path("POLICY_ITERATION_IMAGE.png")
    plt.figure(figsize=(7,4)); plt.plot(pi_eval_deltas, linewidth=1.2); plt.yscale("log")
    plt.title("Policy Iteration: max |ΔV| during evaluation"); plt.xlabel("Policy improvement step"); plt.ylabel("max |ΔV|")
    plt.tight_layout(); plt.savefig(pi_graph, dpi=150); plt.close()

    pi_policy_img = here_path("POLICY_ITERATION_POLICY.png")
    save_policy_png(env, V_pi, pi_pi, pi_policy_img, "Policy Iteration — Final Policy")
    pi_txt = here_path("POLICY_ITERATION_values_policy.txt")
    dump_values_policy(env, V_pi, pi_pi, pi_txt)

    pi_gif = here_path("POLICY_ITERATION_ANIM.gif")
    pi_mp4 = here_path("POLICY_ITERATION_VIDEO.mp4")
    frames_to_gif(pi_frames, pi_gif, duration=0.5)
    frames_to_mp4(pi_frames, pi_mp4, fps=2)
    print("[PI] Saved graphs, policy, text, GIF, MP4.")

    print("All artifacts saved next to this file.")

if __name__ == "__main__":
    main()
