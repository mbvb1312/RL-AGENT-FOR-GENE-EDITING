# --- crispr2d_mdp.py ---
from dataclasses import dataclass
from typing import List, Tuple, Dict
import numpy as np

LEFT, RIGHT, UP, DOWN, CUT = 0, 1, 2, 3, 4
ACTION_NAMES = {LEFT: "L", RIGHT: "R", UP: "U", DOWN: "D", CUT: "✂"}

@dataclass
class Crispr2DMDP:
    R: int
    C: int
    target_rc: Tuple[int, int]
    gamma: float = 0.95
    step_penalty: float = -0.1
    reward_correct: float = 10.0
    reward_wrong: float = -5.0
    slip: float = 0.0
    p_correct_success: float = 0.9
    p_wrong_as_success: float = 0.2

    def num_states(self) -> int:
        return self.R * self.C + 1
    def terminal_state(self) -> int:
        return self.R * self.C
    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.R and 0 <= c < self.C
    def rc_to_s(self, r: int, c: int) -> int:
        return r * self.C + c
    def s_to_rc(self, s: int) -> Tuple[int, int]:
        if s == self.terminal_state():
            return (-1, -1)
        return (s // self.C, s % self.C)
    def actions(self) -> List[int]:
        return [LEFT, RIGHT, UP, DOWN, CUT]
    def neighbors(self, r: int, c: int):
        cand = [(r, c-1), (r, c+1), (r-1, c), (r+1, c)]
        return [(rr, cc) for rr, cc in cand if self.in_bounds(rr, cc)]
    def move_dest(self, r: int, c: int, a: int):
        dest = {LEFT:(r,c-1), RIGHT:(r,c+1), UP:(r-1,c), DOWN:(r+1,c)}.get(a, (r,c))
        rr, cc = dest
        if not self.in_bounds(rr, cc):
            rr, cc = r, c
        return rr, cc
    def step(self, s: int, a: int):
        T = self.terminal_state()
        if s == T:
            return [(T, 1.0, 0.0)]
        r, c = self.s_to_rc(s)
        if a in (LEFT, RIGHT, UP, DOWN):
            base_r = self.step_penalty
            rr, cc = self.move_dest(r, c, a)
            return [(self.rc_to_s(rr, cc), 1.0, base_r)]
        elif a == CUT:
            at_target = (r, c) == self.target_rc
            if at_target:
                return [(T, 0.9, self.reward_correct), (T, 0.1, self.reward_wrong)]
            else:
                return [(T, 0.2, self.reward_wrong), (T, 0.8, self.reward_wrong)]
        else:
            raise ValueError("Unknown action")

def value_iteration(env: Crispr2DMDP, tol: float = 1e-9, max_iter: int = 10000):
    S = env.num_states(); V = np.zeros(S); T = env.terminal_state()
    for _ in range(max_iter):
        delta = 0.0; V_new = V.copy()
        for s in range(S):
            if s == T: V_new[s] = 0.0; continue
            q_vals = []
            for a in env.actions():
                q = 0.0
                for ns, p, r in env.step(s, a): q += p * (r + env.gamma * V[ns])
                q_vals.append(q)
            V_new[s] = max(q_vals)
            delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        if delta < tol: break
    pi = np.zeros(S, dtype=int)
    for s in range(S):
        if s == T: pi[s] = CUT; continue
        q_vals = []
        for a in env.actions():
            q = 0.0
            for ns, p, r in env.step(s, a): q += p * (r + env.gamma * V[ns])
            q_vals.append(q)
        pi[s] = int(np.argmax(q_vals))
    return V, pi

def policy_evaluation(env: Crispr2DMDP, pi: np.ndarray, tol: float = 1e-9, max_iter: int = 10000):
    S = env.num_states(); V = np.zeros(S); T = env.terminal_state()
    for _ in range(max_iter):
        delta = 0.0; V_new = V.copy()
        for s in range(S):
            if s == T: V_new[s] = 0.0; continue
            a = pi[s]; q = 0.0
            for ns, p, r in env.step(s, a): q += p * (r + env.gamma * V[ns])
            V_new[s] = q; delta = max(delta, abs(V_new[s] - V[s]))
        V = V_new
        if delta < tol: break
    return V

def policy_improvement(env: Crispr2DMDP, V: np.ndarray):
    S = env.num_states(); T = env.terminal_state(); pi_new = np.zeros(S, dtype=int)
    for s in range(S):
        if s == T: pi_new[s] = CUT; continue
        q_vals = []
        for a in env.actions():
            q = 0.0
            for ns, p, r in env.step(s, a): q += p * (r + env.gamma * V[ns])
            q_vals.append(q)
        pi_new[s] = int(np.argmax(q_vals))
    return pi_new

def policy_iteration(env: Crispr2DMDP, tol: float = 1e-9, max_iter: int = 1000):
    S = env.num_states(); pi = np.random.choice(env.actions(), size=S); pi[env.terminal_state()] = CUT
    for _ in range(max_iter):
        V = policy_evaluation(env, pi, tol=tol)
        pi_new = policy_improvement(env, V)
        if np.array_equal(pi_new, pi): break
        pi = pi_new
    return V, pi

def arrows_for_policy(env: Crispr2DMDP, pi: np.ndarray):
    R, C = env.R, env.C
    grid = [["" for _ in range(C)] for _ in range(R)]
    for r in range(R):
        for c in range(C):
            s = env.rc_to_s(r, c); a = pi[s]
            grid[r][c] = {0:"←",1:"→",2:"↑",3:"↓",4:"✂"}.get(a, "?")
    return grid
