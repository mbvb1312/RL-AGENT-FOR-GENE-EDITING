import random
from typing import List, Tuple, Optional
import numpy as np

class Crispr2DMDP:
    def __init__(self,R: int = 3,C: int = 4,target_rc: Tuple[int,int] = (0,2),step_penalty: float = -0.1,reward_correct: float = 10.0,reward_wrong: float = -5.0,p_correct_success: float = 0.9,p_wrong_as_success: float = 0.2):
        self.R = int(R); self.C = int(C)
        self.target_rc = tuple(target_rc)
        self.step_penalty = float(step_penalty)
        self.reward_correct = float(reward_correct)
        self.reward_wrong = float(reward_wrong)
        self.p_correct_success = float(p_correct_success)
        self.p_wrong_as_success = float(p_wrong_as_success)
        self.S = self.R * self.C
        self.T = self.S
    def rc_to_s(self, r:int, c:int) -> int:
        return int(r * self.C + c)
    def s_to_rc(self, s:int) -> Tuple[int,int]:
        if s >= self.S:
            return (-1, -1)
        r = int(s // self.C)
        c = int(s % self.C)
        return (r, c)
    def num_states(self) -> int:
        return self.S + 1
    def terminal_state(self) -> int:
        return self.T
    def neighbors(self, r:int, c:int) -> List[Tuple[int,int]]:
        n = []
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            rr, cc = r+dr, c+dc
            if 0 <= rr < self.R and 0 <= cc < self.C:
                n.append((rr, cc))
        return n
    def step(self, s:int, a:int):
        if s >= self.S:
            return [(self.T, 1.0, 0.0)]
        r, c = self.s_to_rc(s)
        outcomes = []
        if a == 0:
            rr, cc = max(0, r-1), c
            ns = self.rc_to_s(rr, cc)
            outcomes.append((ns, 1.0, self.step_penalty)); return outcomes
        if a == 1:
            rr, cc = min(self.R-1, r+1), c
            ns = self.rc_to_s(rr, cc)
            outcomes.append((ns, 1.0, self.step_penalty)); return outcomes
        if a == 2:
            rr, cc = r, max(0, c-1)
            ns = self.rc_to_s(rr, cc)
            outcomes.append((ns, 1.0, self.step_penalty)); return outcomes
        if a == 3:
            rr, cc = r, min(self.C-1, c+1)
            ns = self.rc_to_s(rr, cc)
            outcomes.append((ns, 1.0, self.step_penalty)); return outcomes
        if a == 4:
            target_r, target_c = self.target_rc
            if (r, c) == (target_r, target_c):
                p_succ = self.p_correct_success
                outcomes.append((self.T, p_succ, self.reward_correct))
                outcomes.append((self.T, 1.0 - p_succ, self.reward_wrong))
                return outcomes
            else:
                outcomes.append((self.T, 1.0, self.reward_wrong))
                return outcomes
        outcomes.append((s, 1.0, self.step_penalty))
        return outcomes

class NewCrisprEnv:
    def __init__(self,R: int = 3,C: int = 4,target_rc: Tuple[int,int] = (0,2),p_drift_per_step: float = 0.0,max_drifts: int = 2,seed: Optional[int] = None,**crispr_kwargs):
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self.inner = Crispr2DMDP(R=R, C=C, target_rc=target_rc, **crispr_kwargs)
        self.R = R; self.C = C
        self.p_drift = float(p_drift_per_step)
        self.max_drifts = int(max_drifts)
        self._drifts_done = 0
        self._step_count = 0
        self.last_drift = None
    def step(self, s:int, a:int):
        return self.inner.step(s, a)
    def num_states(self):
        return self.inner.num_states()
    def terminal_state(self):
        return self.inner.terminal_state()
    def rc_to_s(self, r:int, c:int):
        return self.inner.rc_to_s(r, c)
    def s_to_rc(self, s:int):
        return self.inner.s_to_rc(s)
    def actions(self):
        return 5
    def get_target_idx(self) -> int:
        tr, tc = self.inner.target_rc
        return self.rc_to_s(tr, tc)
    def set_target_idx(self, idx: int):
        r, c = self.s_to_rc(idx)
        self.inner.target_rc = (r, c)
    def index_to_pos(self, idx:int) -> Tuple[int,int]:
        return self.s_to_rc(idx)
    def pos_to_index(self, rc:Tuple[int,int]) -> int:
        r,c = rc
        return self.rc_to_s(r, c)
    def neighbors_of_index(self, idx:int) -> List[int]:
        r, c = self.s_to_rc(idx)
        nrc = self.inner.neighbors(r, c)
        return [self.pos_to_index(x) for x in nrc]
    def maybe_drift_target(self, ep=None, step=None) -> Optional[Tuple[int,int]]:
        self._step_count += 1
        if self._drifts_done >= self.max_drifts:
            return None
        if np.random.rand() >= self.p_drift:
            return None
        old_idx = self.get_target_idx()
        neighbors = self.neighbors_of_index(old_idx)
        if not neighbors:
            return None
        new_idx = random.choice(neighbors)
        self.set_target_idx(new_idx)
        self._drifts_done += 1
        if ep is not None:
            self.last_drift = (ep, step, old_idx, new_idx)
        else:
            self.last_drift = (None, None, old_idx, new_idx)
        return (old_idx, new_idx)
    def force_drift(self, ep=None, step=None) -> Optional[Tuple[int,int]]:
        if self._drifts_done >= self.max_drifts:
            return None
        old_idx = self.get_target_idx()
        neighbors = self.neighbors_of_index(old_idx)
        if not neighbors:
            return None
        new_idx = random.choice(neighbors)
        self.set_target_idx(new_idx)
        self._drifts_done += 1
        if ep is not None:
            self.last_drift = (ep, step, old_idx, new_idx)
        else:
            self.last_drift = (None, None, old_idx, new_idx)
        return (old_idx, new_idx)
    def drifts_done(self) -> int:
        return self._drifts_done
    @property
    def target_rc(self):
        return self.inner.target_rc
    @target_rc.setter
    def target_rc(self, rc):
        self.inner.target_rc = rc
