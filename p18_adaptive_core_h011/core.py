"""P18 H011 Adaptive Concept Core (Direction B: Learnable Continuous Concept Slots).

STRICT INFORMATION BOUNDARY:
- NEVER imports world.py or evaluator.py.
- NEVER accepts or inspects `family`, true dependency masks, shift times, or hidden labels.
- Deterministic single-threaded PyTorch (`torch.set_num_threads(1)`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from itertools import product
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
try:
    torch.use_deterministic_algorithms(True)
except Exception:
    pass


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def encode_xa(x: np.ndarray, a: np.ndarray | List[int]) -> torch.Tensor:
    x_arr = np.asarray(x, dtype=np.float32)
    if x_arr.ndim == 1:
        x_arr = x_arr[None, :]
    a_arr = np.asarray(a, dtype=int).reshape(-1)
    a_oh = np.eye(3, dtype=np.float32)[a_arr]
    return torch.from_numpy(np.column_stack([a_oh, x_arr]))


def rows_to_tensors(rows: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    xs = np.asarray([r["x"] for r in rows], dtype=np.float32)
    as_ = np.asarray([int(r["a"]) for r in rows], dtype=int)
    ys = np.asarray([r["y"] for r in rows], dtype=np.float32)
    X = encode_xa(xs, as_)
    Y = torch.from_numpy(ys)
    XN = None
    if rows and "x_next" in rows[0]:
        XN = torch.from_numpy(np.asarray([r["x_next"] for r in rows], dtype=np.float32))
    return X, Y, XN


def _split_train_val(n: int, val_frac: float = 0.22) -> Tuple[np.ndarray, np.ndarray]:
    val_n = max(4, int(round(n * val_frac)))
    idx = np.arange(n)
    step = max(1, n // val_n)
    val_mask = np.zeros(n, dtype=bool)
    val_idx = idx[::step][:val_n]
    val_mask[val_idx] = True
    return idx[~val_mask], idx[val_mask]


# =============================================================================
# CORE BUILDING BLOCKS: LEARNABLE CONCEPT SLOTS & SPARSE COMPOSITIONAL HEAD
# =============================================================================


class ConceptSlot(nn.Module):
    """Compact independent learnable continuous concept slot (dev-v2: 2-layer bottleneck to prevent
    over-parameterization on small 48-row stages while keeping zero drift when frozen).
    """

    def __init__(self, in_dim: int = 7, hidden: int = 12, z_dim: int = 2, parent_slots: Optional[List[int]] = None):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.z_dim = int(z_dim)
        self.parent_slots = list(parent_slots or [])
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.z_dim),
            nn.Tanh(),
        )

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.net(inp)


class SparseGatedHead(nn.Module):
    """Compact sparse-gated nonlinear compositional readout over concept slots + raw skip."""

    def __init__(self, n_slots: int, z_dim: int = 2, raw_dim: int = 7, hidden: int = 16, out_dim: int = 2, use_skip: bool = True):
        super().__init__()
        self.n_slots = int(n_slots)
        self.z_dim = int(z_dim)
        self.raw_dim = int(raw_dim)
        self.use_skip = bool(use_skip)
        self.gate_logits = nn.Parameter(torch.full((max(1, self.n_slots),), 0.35))
        pair_dim = (self.n_slots * (self.n_slots - 1)) // 2 if self.n_slots >= 2 else 0
        in_d = self.n_slots * self.z_dim + pair_dim + (self.raw_dim if self.use_skip else 0)
        self.mlp = nn.Sequential(
            nn.Linear(in_d, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logits[: self.n_slots])

    def forward(self, slot_outputs: List[torch.Tensor], raw_xa: torch.Tensor) -> torch.Tensor:
        g = self.gates()
        gated = [slot_outputs[i] * g[i] for i in range(self.n_slots)]
        parts = list(gated)
        if self.n_slots >= 2:
            for i in range(self.n_slots):
                for j in range(i + 1, self.n_slots):
                    parts.append((gated[i][:, 0] * gated[j][:, 0]).unsqueeze(1))
        if self.use_skip:
            parts.append(raw_xa)
        return self.mlp(torch.cat(parts, dim=-1))


# =============================================================================
# PHASE 1 & PHASE 2: ADAPTIVE CONCEPT CORE (FIXED SLOTS & DYNAMIC GROWTH)
# =============================================================================


class AdaptiveConceptCore:
    """Adaptive Concept Core supporting:
    - Phase 1: LEARNABLE_FIXED_SLOTS (learnable concept slots + sparse readout + learned transition)
    - Phase 2: GROWTH_FULL, FIXED_MODULES, ADAPTIVE_ROUTING, GROWTH_BLOCK, RANDOM_GROWTH
    - Full-state sealing, deterministic restoration, and pure pre-/post-discovery causal interventions.
    """

    def __init__(
        self,
        seed: int = 0,
        mode: str = "GROWTH_FULL",
        out_dim: int = 2,
        slot_hidden: int = 12,
        z_dim: int = 2,
        steps: int = 110,
    ):
        self.seed = int(seed)
        self.mode = str(mode)
        self.out_dim = int(out_dim)
        self.slot_hidden = int(slot_hidden)
        self.z_dim = int(z_dim)
        self.steps = int(steps)

        torch.manual_seed(self.seed * 31 + 7)
        self.slots: List[ConceptSlot] = []
        self.slot_frozen: List[bool] = []
        self.slot_meta: List[Dict[str, Any]] = []
        self.heads: Dict[str, SparseGatedHead] = {}
        self.trans_net = nn.Sequential(
            nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 4)
        )

        # Causal intervention state
        self.blocked_slots: set[int] = set()
        self.replaced_slots: Dict[int, ConceptSlot] = {}

        # Experience & growth trace
        self.rows: Dict[str, List[Dict[str, Any]]] = {}
        self.growth_trace: List[Dict[str, Any]] = []
        self.total_opt_steps = 0

        # Pre-allocate fixed slots for non-growing slot modes
        if self.mode in ("LEARNABLE_FIXED_SLOTS", "FIXED_MODULES", "ADAPTIVE_ROUTING", "GROWTH_BLOCK"):
            n_init = 3 if self.mode != "LEARNABLE_FIXED_SLOTS" else 4
            for k in range(n_init):
                torch.manual_seed(self.seed * 97 + k * 13 + 3)
                sl = ConceptSlot(7, self.slot_hidden, self.z_dim)
                if self.mode == "FIXED_MODULES":
                    # Random frozen concept features (tests whether learnable slots beat random fixed modules)
                    for p in sl.parameters():
                        p.requires_grad_(False)
                self.slots.append(sl)
                self.slot_frozen.append(self.mode == "FIXED_MODULES")
                self.slot_meta.append({"slot_id": k, "origin": "PREALLOC", "parents": []})

    def _eval_slots(self, X: torch.Tensor) -> List[torch.Tensor]:
        outs: List[torch.Tensor] = []
        for idx, sl in enumerate(self.slots):
            if idx in self.blocked_slots:
                outs.append(torch.zeros((X.shape[0], sl.z_dim), dtype=X.dtype))
                continue
            mod = self.replaced_slots.get(idx, sl)
            if mod.parent_slots:
                p_cat = torch.cat([outs[p] for p in mod.parent_slots], dim=-1)
                inp = torch.cat([X, p_cat], dim=-1)
            else:
                inp = X
            if self.slot_frozen[idx] and idx not in self.replaced_slots:
                with torch.no_grad():
                    z = mod(inp)
            else:
                z = mod(inp)
            outs.append(z)
        return outs

    def _fit_transition(self) -> None:
        all_rows = [r for rs in self.rows.values() for r in rs if "x_next" in r]
        if not all_rows:
            return
        X, _, XN = rows_to_tensors(all_rows)
        assert XN is not None
        torch.manual_seed(self.seed * 53 + len(all_rows))
        opt = torch.optim.AdamW(self.trans_net.parameters(), lr=0.012, weight_decay=2e-3)
        self.trans_net.train()
        for _ in range(90):
            opt.zero_grad()
            F.mse_loss(self.trans_net(X), XN).backward()
            opt.step()
        self.total_opt_steps += 90

    def _train_head_and_slots(
        self,
        X_tr: torch.Tensor,
        Y_tr: torch.Tensor,
        head: SparseGatedHead,
        trainable_slot_ids: List[int],
        steps: int,
        l1_gate: float = 0.015,
        lr: float = 0.014,
    ) -> None:
        params = list(head.parameters())
        for sid in trainable_slot_ids:
            params.extend(self.slots[sid].parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-3)
        head.train()
        for sid in trainable_slot_ids:
            self.slots[sid].train()
        for _ in range(steps):
            opt.zero_grad()
            zs = self._eval_slots(X_tr)
            pred = head(zs, X_tr)
            mse = F.mse_loss(pred, Y_tr)
            reg_gate = l1_gate * head.gates().mean() if self.mode not in ("FIXED_MODULES",) else 0.0
            (mse + reg_gate).backward()
            opt.step()
        self.total_opt_steps += steps

    def _val_mse(self, X_va: torch.Tensor, Y_va: torch.Tensor, head: SparseGatedHead) -> float:
        head.eval()
        with torch.no_grad():
            zs = self._eval_slots(X_va)
            return float(F.mse_loss(head(zs, X_va), Y_va).item())

    def learn_stage(self, stage: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.rows[stage] = copy.deepcopy(rows)
        X, Y, _ = rows_to_tensors(rows)
        tr_idx, va_idx = _split_train_val(len(rows), 0.22)
        X_tr, Y_tr = X[tr_idx], Y[tr_idx]
        X_va, Y_va = X[va_idx], Y[va_idx]
        torch.manual_seed(self.seed * 71 + ord(stage))

        # --- Non-growing slot modes (Phase 1 LEARNABLE_FIXED_SLOTS / Phase 2 FIXED_MODULES / ADAPTIVE_ROUTING / GROWTH_BLOCK) ---
        if self.mode in ("LEARNABLE_FIXED_SLOTS", "FIXED_MODULES", "ADAPTIVE_ROUTING", "GROWTH_BLOCK"):
            n_sl = len(self.slots)
            head = SparseGatedHead(n_sl, self.z_dim, 7, hidden=16, out_dim=self.out_dim, use_skip=True)
            self.heads[stage] = head
            if self.mode == "LEARNABLE_FIXED_SLOTS":
                # dev-v2: Joint multi-stage training from Step 1 (prevents Stage-C-only slot overwrite & overfitting!)
                params = [p for sl in self.slots for p in sl.parameters()] + [p for h in self.heads.values() for p in h.parameters()]
                opt = torch.optim.AdamW(params, lr=0.012, weight_decay=4e-3)
                ds = {k: rows_to_tensors(rs)[:2] for k, rs in self.rows.items()}
                for _ in range(self.steps):
                    opt.zero_grad()
                    tot = 0.0
                    for k, (Xk, Yk) in ds.items():
                        w_k = 1.0 if k == stage else 0.30
                        tot = tot + w_k * F.mse_loss(self.heads[k](self._eval_slots(Xk), Xk), Yk)
                    tot = tot + 0.008 * head.gates().mean()
                    tot.backward()
                    opt.step()
                self.total_opt_steps += self.steps
            else:
                trainable = [] if self.mode == "FIXED_MODULES" else [i for i in range(n_sl) if not self.slot_frozen[i]]
                self._train_head_and_slots(X, Y, head, trainable, steps=self.steps, l1_gate=0.010, lr=0.012)
                if self.mode in ("ADAPTIVE_ROUTING", "GROWTH_BLOCK") and stage in ("A", "B"):
                    idx_f = 0 if stage == "A" else 1
                    if idx_f < len(self.slot_frozen):
                        self.slot_frozen[idx_f] = True
            self._fit_transition()
            gates = head.gates().detach().tolist()
            ev = {"stage": stage, "mode": self.mode, "action": "FIT_EXISTING", "n_slots": len(self.slots), "gates": gates}
            self.growth_trace.append(ev)
            return ev

        # --- RANDOM_GROWTH: spawns a random frozen slot per stage (equal capacity, non-learned growth) ---
        if self.mode == "RANDOM_GROWTH":
            sid = len(self.slots)
            torch.manual_seed(self.seed * 199 + sid * 17)
            sl = ConceptSlot(7, self.slot_hidden, self.z_dim)
            for p in sl.parameters():
                p.requires_grad_(False)
            self.slots.append(sl)
            self.slot_frozen.append(True)
            self.slot_meta.append({"slot_id": sid, "origin": f"RANDOM_SPAWN_{stage}", "parents": []})
            head = SparseGatedHead(len(self.slots), self.z_dim, 7, hidden=16, out_dim=self.out_dim, use_skip=True)
            self._train_head_and_slots(X, Y, head, [], steps=self.steps, l1_gate=0.01)
            self.heads[stage] = head
            self._fit_transition()
            ev = {"stage": stage, "mode": self.mode, "action": "RANDOM_SPAWN", "n_slots": len(self.slots)}
            self.growth_trace.append(ev)
            return ev

        # --- GROWTH_FULL: Experience-driven reuse -> residual check -> conditional slot spawn (with composition!) ---
        # Step 1: Evaluate reusing ONLY existing frozen slots (if any exist)
        reuse_val_mse = float("inf")
        reuse_head: Optional[SparseGatedHead] = None
        if len(self.slots) > 0:
            reuse_head = SparseGatedHead(len(self.slots), self.z_dim, 7, hidden=16, out_dim=self.out_dim, use_skip=True)
            self._train_head_and_slots(X_tr, Y_tr, reuse_head, [], steps=int(self.steps * 0.75), l1_gate=0.018)
            reuse_val_mse = self._val_mse(X_va, Y_va, reuse_head)

        # Step 2: Try spawning a new learnable ConceptSlot!
        # If >= 2 active unblocked frozen slots exist (e.g. stage C/D), the candidate slot can compose their outputs!
        active_parents = [i for i in range(len(self.slots)) if i not in self.blocked_slots][:3]
        if stage in ("A", "B") or len(active_parents) < 2:
            cand_parents: List[int] = []
            cand_in = 7
        else:
            cand_parents = active_parents[-2:]
            cand_in = 7 + len(cand_parents) * self.z_dim

        cand_slot = ConceptSlot(cand_in, self.slot_hidden, self.z_dim, parent_slots=cand_parents)
        self.slots.append(cand_slot)
        self.slot_frozen.append(False)
        cand_sid = len(self.slots) - 1

        spawn_head = SparseGatedHead(len(self.slots), self.z_dim, 7, hidden=16, out_dim=self.out_dim, use_skip=True)
        self._train_head_and_slots(X_tr, Y_tr, spawn_head, [cand_sid], steps=self.steps, l1_gate=0.015)
        spawn_val_mse = self._val_mse(X_va, Y_va, spawn_head)

        # Check redundancy (cosine similarity with existing slots on validation set)
        max_cos = 0.0
        if cand_sid > 0:
            with torch.no_grad():
                zs_va = self._eval_slots(X_va)
                z_new = zs_va[cand_sid].reshape(-1)
                for prev_i in range(cand_sid):
                    if prev_i in self.blocked_slots:
                        continue
                    z_old = zs_va[prev_i].reshape(-1)
                    denom = (z_new.norm() * z_old.norm()).item() + 1e-8
                    max_cos = max(max_cos, abs(float(torch.dot(z_new, z_old).item()) / denom))

        # Approve spawn if no slots existed OR spawn reduces OOS val MSE by >= 8% and isn't redundant!
        approve_spawn = (cand_sid == 0) or (spawn_val_mse < reuse_val_mse * 0.92 and max_cos < 0.94)
        if approve_spawn:
            # Refit approved slot + head on ALL stage rows, then freeze the discovered slot!
            self._train_head_and_slots(X, Y, spawn_head, [cand_sid], steps=int(self.steps * 0.8), l1_gate=0.015)
            self.slot_frozen[cand_sid] = True
            for p in self.slots[cand_sid].parameters():
                p.requires_grad_(False)
            self.slot_meta.append(
                {
                    "slot_id": cand_sid,
                    "origin": f"SPAWNED_{stage}",
                    "parents": cand_parents,
                    "val_mse_reuse": None if math.isinf(reuse_val_mse) else reuse_val_mse,
                    "val_mse_spawn": spawn_val_mse,
                    "max_cos": max_cos,
                }
            )
            self.heads[stage] = spawn_head
            action = "SPAWN_COMPOSED_SLOT" if cand_parents else "SPAWN_ATOMIC_SLOT"
        else:
            # Reject spawn: pop candidate slot and refit reuse_head on ALL stage rows!
            self.slots.pop()
            self.slot_frozen.pop()
            assert reuse_head is not None
            self._train_head_and_slots(X, Y, reuse_head, [], steps=int(self.steps * 0.7), l1_gate=0.018)
            self.heads[stage] = reuse_head
            action = "REUSE_EXISTING_ONLY"

        self._fit_transition()
        gates = self.heads[stage].gates().detach().tolist()
        ev = {
            "stage": stage,
            "mode": self.mode,
            "action": action,
            "n_slots": len(self.slots),
            "reuse_val_mse": None if math.isinf(reuse_val_mse) else round(reuse_val_mse, 5),
            "spawn_val_mse": round(spawn_val_mse, 5),
            "max_cos_redundancy": round(max_cos, 4),
            "gates": [round(g, 4) for g in gates],
            "last_slot_parents": self.slot_meta[-1]["parents"] if self.slot_meta else [],
        }
        self.growth_trace.append(ev)
        return ev

    def estimate_slot_dependencies(self, stage: str, rows: List[Dict[str, Any]]) -> List[float]:
        """Measure actual functional contribution of each slot via mean-ablation on rows (NOT just gate weights)."""
        X, _, _ = rows_to_tensors(rows)
        head = self.heads[stage]
        head.eval()
        with torch.no_grad():
            zs = self._eval_slots(X)
            base_pred = head(zs, X)
            deps = []
            for k in range(head.n_slots):
                zs_mod = [z.clone() for z in zs]
                zs_mod[k] = zs[k].mean(dim=0, keepdim=True).expand_as(zs[k])
                alt_pred = head(zs_mod, X)
                deps.append(float(F.mse_loss(alt_pred, base_pred).item()))
        return deps

    def predict(self, stage: str, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        head = self.heads[stage]
        head.eval()
        with torch.no_grad():
            zs = self._eval_slots(X)
            return head(zs[: head.n_slots], X).numpy().astype(float)

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.trans_net.eval()
        with torch.no_grad():
            return np.clip(self.trans_net(X).numpy().astype(float), -1.6, 1.6)

    def param_count(self) -> int:
        tot = sum(p.numel() for sl in self.slots for p in sl.parameters())
        tot += sum(p.numel() for h in self.heads.values() for p in h.parameters())
        tot += sum(p.numel() for p in self.trans_net.parameters())
        return int(tot)

    # --- Full-state sealing & deterministic restoration ---

    def seal(self) -> Dict[str, Any]:
        st = {
            "seed": self.seed,
            "mode": self.mode,
            "out_dim": self.out_dim,
            "slot_hidden": self.slot_hidden,
            "z_dim": self.z_dim,
            "steps": self.steps,
            "slots": [
                {
                    "in_dim": sl.in_dim,
                    "hidden": sl.hidden,
                    "z_dim": sl.z_dim,
                    "parent_slots": sl.parent_slots,
                    "state": {k: v.tolist() for k, v in sl.state_dict().items()},
                }
                for sl in self.slots
            ],
            "slot_frozen": list(self.slot_frozen),
            "slot_meta": copy.deepcopy(self.slot_meta),
            "heads": {
                st_k: {
                    "n_slots": h.n_slots,
                    "z_dim": h.z_dim,
                    "raw_dim": h.raw_dim,
                    "hidden": h.mlp[0].out_features,
                    "out_dim": h.mlp[-1].out_features,
                    "use_skip": h.use_skip,
                    "state": {k: v.tolist() for k, v in h.state_dict().items()},
                }
                for st_k, h in self.heads.items()
            },
            "trans_state": {k: v.tolist() for k, v in self.trans_net.state_dict().items()},
            "blocked_slots": sorted(list(self.blocked_slots)),
            "replaced_slots": {
                str(idx): {
                    "in_dim": sl.in_dim,
                    "hidden": sl.hidden,
                    "z_dim": sl.z_dim,
                    "parent_slots": sl.parent_slots,
                    "state": {k: v.tolist() for k, v in sl.state_dict().items()},
                }
                for idx, sl in self.replaced_slots.items()
            },
            "rows": copy.deepcopy(self.rows),
            "growth_trace": copy.deepcopy(self.growth_trace),
            "total_opt_steps": self.total_opt_steps,
        }
        return {"state": st, "sha256": digest(st)}

    @classmethod
    def restore(cls, sealed: Dict[str, Any]) -> "AdaptiveConceptCore":
        st = sealed["state"]
        if digest(st) != sealed["sha256"]:
            raise ValueError("AdaptiveConceptCore state hash mismatch")
        obj = cls(st["seed"], st["mode"], st["out_dim"], st["slot_hidden"], st["z_dim"], st["steps"])
        obj.slots = []
        for s_d in st["slots"]:
            sl = ConceptSlot(s_d["in_dim"], s_d["hidden"], s_d["z_dim"], s_d["parent_slots"])
            sl.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in s_d["state"].items()})
            obj.slots.append(sl)
        obj.slot_frozen = list(st["slot_frozen"])
        for idx, fr in enumerate(obj.slot_frozen):
            if fr:
                for p in obj.slots[idx].parameters():
                    p.requires_grad_(False)
        obj.slot_meta = copy.deepcopy(st["slot_meta"])
        obj.heads = {}
        for st_k, h_d in st["heads"].items():
            h = SparseGatedHead(h_d["n_slots"], h_d["z_dim"], h_d["raw_dim"], h_d["hidden"], h_d["out_dim"], h_d["use_skip"])
            h.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in h_d["state"].items()})
            obj.heads[st_k] = h
        obj.trans_net.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in st["trans_state"].items()})
        obj.blocked_slots = set(st["blocked_slots"])
        obj.replaced_slots = {}
        for idx_s, s_d in st["replaced_slots"].items():
            sl = ConceptSlot(s_d["in_dim"], s_d["hidden"], s_d["z_dim"], s_d["parent_slots"])
            sl.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in s_d["state"].items()})
            obj.replaced_slots[int(idx_s)] = sl
        obj.rows = copy.deepcopy(st["rows"])
        obj.growth_trace = copy.deepcopy(st["growth_trace"])
        obj.total_opt_steps = int(st["total_opt_steps"])
        return obj


# =============================================================================
# PHASE 3: SELECTIVE REVISION & VERSIONED RETENTION CORE (H11-C)
# =============================================================================


class SelectiveRevisionConceptCore:
    """General multi-output concept core with NO hardwired independent channels.
    Learns shared ConceptSlots + per-output SparseGatedHeads, estimates functional dependency
    via OOS slot ablation, detects shifts via outlier-robust median residual surprise,
    selectively revises ONLY affected outputs/slots, and archives executable versions for rollback.
    """

    def __init__(self, seed: int, n_outputs: int = 3, n_slots: int = 3, arm: str = "LEARNED_DEP_REVISION"):
        self.seed = int(seed)
        self.n_outputs = int(n_outputs)
        self.n_slots = int(n_slots)
        self.arm = str(arm)
        torch.manual_seed(self.seed * 61 + 5)

        # Independent concept slots (guaranteeing zero functional drift on frozen slots!)
        self.slots = nn.ModuleList([ConceptSlot(7, 16, 2) for _ in range(self.n_slots)])
        # Per-output sparse-gated scalar heads (all outputs share the exact same slot bank!)
        self.out_heads = nn.ModuleList(
            [SparseGatedHead(self.n_slots, z_dim=2, raw_dim=7, hidden=16, out_dim=1, use_skip=True) for _ in range(self.n_outputs)]
        )
        self.trans_net = nn.Sequential(nn.Linear(7, 20), nn.SiLU(), nn.Linear(20, 4))

        self.init_val_med_err = np.full(self.n_outputs, 0.02, dtype=float)
        self.dep_matrix = np.zeros((self.n_outputs, self.n_slots), dtype=float)
        self.version_archive: List[Dict[str, Any]] = []
        self.revision_events: List[Dict[str, Any]] = []
        self.init_rows: List[Dict[str, Any]] = []

    def _slot_outs(self, X: torch.Tensor) -> List[torch.Tensor]:
        return [sl(X) for sl in self.slots]

    def _predict_t(self, X: torch.Tensor) -> torch.Tensor:
        zs = self._slot_outs(X)
        return torch.cat([h(zs, X) for h in self.out_heads], dim=-1)

    def _snapshot_weights(self) -> Dict[str, Any]:
        return {
            "slots": [copy.deepcopy(sl.state_dict()) for sl in self.slots],
            "heads": [copy.deepcopy(h.state_dict()) for h in self.out_heads],
        }

    def _load_weights(self, snap: Dict[str, Any]) -> None:
        for sl, sd in zip(self.slots, snap["slots"]):
            sl.load_state_dict(copy.deepcopy(sd))
        for h, sd in zip(self.out_heads, snap["heads"]):
            h.load_state_dict(copy.deepcopy(sd))

    def fit_init(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.init_rows = copy.deepcopy(rows)
        X, Y, XN = rows_to_tensors(rows)
        tr_idx, va_idx = _split_train_val(len(rows), 0.22)

        # Fit on train split first to calibrate OOS median residual per output
        torch.manual_seed(self.seed * 61 + 11)
        params = list(self.slots.parameters()) + list(self.out_heads.parameters())
        opt = torch.optim.AdamW(params, lr=0.015, weight_decay=2e-3)
        for _ in range(150):
            opt.zero_grad()
            pred = self._predict_t(X[tr_idx])
            l1_g = sum(h.gates().mean() for h in self.out_heads) * 0.02
            (F.mse_loss(pred, Y[tr_idx]) + l1_g).backward()
            opt.step()

        with torch.no_grad():
            va_sq = ((self._predict_t(X[va_idx]) - Y[va_idx]) ** 2).numpy()
            self.init_val_med_err = np.median(va_sq, axis=0)

            # Estimate functional dependency matrix D[out, slot] on OOS validation rows!
            zs_va = self._slot_outs(X[va_idx])
            for j in range(self.n_outputs):
                base_j = self.out_heads[j](zs_va, X[va_idx])
                for k in range(self.n_slots):
                    zs_m = [z.clone() for z in zs_va]
                    zs_m[k] = zs_va[k].mean(dim=0, keepdim=True).expand_as(zs_va[k])
                    alt_j = self.out_heads[j](zs_m, X[va_idx])
                    self.dep_matrix[j, k] = float(F.mse_loss(alt_j, base_j).item())

        # Final polish on full init rows
        opt2 = torch.optim.AdamW(params, lr=0.008, weight_decay=2e-3)
        for _ in range(60):
            opt2.zero_grad()
            pred = self._predict_t(X)
            l1_g = sum(h.gates().mean() for h in self.out_heads) * 0.015
            (F.mse_loss(pred, Y) + l1_g).backward()
            opt2.step()

        if XN is not None:
            opt_t = torch.optim.AdamW(self.trans_net.parameters(), lr=0.015, weight_decay=2e-3)
            for _ in range(80):
                opt_t.zero_grad()
                F.mse_loss(self.trans_net(X), XN).backward()
                opt_t.step()

        # Archive initial executable version!
        self.version_archive.append({"version_id": 0, "stage": "init", "weights": self._snapshot_weights()})
        return {
            "init_val_med_err": self.init_val_med_err.tolist(),
            "dep_matrix": np.round(self.dep_matrix, 4).tolist(),
        }

    def adapt(self, adapt_rows: List[Dict[str, Any]], oracle_invariant_mask: Optional[List[bool]] = None) -> Dict[str, Any]:
        """Adapt to new observations using robust median surprise + dependency-based selective revision."""
        X, Y, _ = rows_to_tensors(adapt_rows)
        with torch.no_grad():
            pre_pred = self._predict_t(X)
            sq_err = ((pre_pred - Y) ** 2).numpy()
            med_err = np.median(sq_err, axis=0)
            # Outlier-robust calibrated detection threshold (absolute floor + 3.5x OOS median baseline)
            thresh = np.maximum(0.08, 3.5 * self.init_val_med_err)
            broken = [j for j in range(self.n_outputs) if med_err[j] > thresh[j]]

        if self.arm == "ORACLE_DEP_DIAGNOSTIC" and oracle_invariant_mask is not None:
            broken = [j for j, inv in enumerate(oracle_invariant_mask) if not inv]

        if not broken:
            ev = {"event": "NO_SHIFT_DETECTED", "broken_outputs": [], "med_err": med_err.tolist(), "revised_slots": []}
            self.revision_events.append(ev)
            return ev

        preserved = [j for j in range(self.n_outputs) if j not in broken]

        # Decide which slots & heads to update strictly according to arm policy
        if self.arm == "FREEZABLE_SLOTS":
            # Freeze ALL slots, revise ONLY broken output heads!
            rev_slots: List[int] = []
            rev_heads = list(broken)
        elif self.arm == "SPARSE_REVISION":
            # L1-regularized update on broken heads + all slots with strong L2 anchor to old weights
            rev_slots = list(range(self.n_slots))
            rev_heads = list(broken)
        elif self.arm == "RANDOM_DEP_REVISION":
            rng = np.random.default_rng(self.seed * 137 + 9)
            rev_slots = [int(rng.integers(0, self.n_slots))]
            rev_heads = sorted(list(set(broken) | {int(rng.integers(0, self.n_outputs))}))
        else:  # LEARNED_DEP_REVISION or ORACLE_DEP_DIAGNOSTIC
            # Strict functional-preservation rule (Section 6.3):
            # Only mutate a slot in-place if it has strong dependence on broken outputs AND ZERO
            # measurable functional dependence (< 1e-5) on any preserved output; otherwise keep
            # shared slots frozen and revise broken output heads cleanly!
            rev_slots = []
            for k in range(self.n_slots):
                dep_b = max(self.dep_matrix[j, k] for j in broken) if broken else 0.0
                dep_p = max(self.dep_matrix[j, k] for j in preserved) if preserved else 0.0
                if dep_b > 0.03 and dep_p < 1e-5:
                    rev_slots.append(k)
            rev_heads = list(broken)

        # Archive executable pre-revision version with locked pre-revision predictions!
        self.version_archive.append(
            {
                "version_id": len(self.version_archive),
                "stage": "pre_adapt",
                "locked_pred_sha256": digest(np.round(pre_pred.numpy(), 5).tolist()),
                "broken_outputs": broken,
                "weights": self._snapshot_weights(),
            }
        )

        # Perform Huber-loss selective update (robust to transient outliers) on ONLY rev_heads + rev_slots!
        params = []
        for j in rev_heads:
            params.extend(self.out_heads[j].parameters())
        for k in rev_slots:
            params.extend(self.slots[k].parameters())

        old_slot_params = {k: [p.detach().clone() for p in self.slots[k].parameters()] for k in rev_slots}
        torch.manual_seed(self.seed * 61 + 29)
        opt = torch.optim.AdamW(params, lr=0.018, weight_decay=2e-3)
        for _ in range(140):
            opt.zero_grad()
            zs = self._slot_outs(X)
            loss = 0.0
            for j in rev_heads:
                pj = self.out_heads[j](zs, X).squeeze(-1)
                loss = loss + F.smooth_l1_loss(pj, Y[:, j], beta=0.5)
            if self.arm == "SPARSE_REVISION":
                anchor = sum((p - p0).square().mean() for k in rev_slots for p, p0 in zip(self.slots[k].parameters(), old_slot_params[k]))
                loss = loss + 0.5 * anchor
            loss.backward()
            opt.step()

        ev = {
            "event": "SELECTIVE_REVISION",
            "broken_outputs": broken,
            "preserved_outputs": preserved,
            "revised_slots": rev_slots,
            "revised_heads": rev_heads,
            "med_err": med_err.tolist(),
        }
        self.revision_events.append(ev)
        return ev

    def check_law_return_and_restore(self, return_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Test archived executable versions on return_rows; restore if archived version clearly wins."""
        X, Y, _ = rows_to_tensors(return_rows)
        with torch.no_grad():
            cur_med = float(np.median(((self._predict_t(X) - Y) ** 2).numpy()))
        cur_snap = self._snapshot_weights()
        best_med = cur_med
        restored_vid = None
        for arch in self.version_archive:
            self._load_weights(arch["weights"])
            with torch.no_grad():
                arch_med = float(np.median(((self._predict_t(X) - Y) ** 2).numpy()))
            if arch_med < best_med * 0.75:
                best_med = arch_med
                restored_vid = arch["version_id"]
        if restored_vid is None:
            self._load_weights(cur_snap)
            return {"restored": False, "cur_med": cur_med, "best_med": cur_med}
        # Keep the winning archived weights loaded!
        return {"restored": True, "restored_version_id": restored_vid, "cur_med": cur_med, "restored_med": best_med}

    def predict(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.eval_mode()
        with torch.no_grad():
            return self._predict_t(X).numpy().astype(float)

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        self.trans_net.eval()
        with torch.no_grad():
            return np.clip(self.trans_net(X).numpy().astype(float), -1.6, 1.6)

    def eval_mode(self) -> None:
        self.slots.eval()
        self.out_heads.eval()

    def param_count(self) -> int:
        return int(
            sum(p.numel() for p in self.slots.parameters())
            + sum(p.numel() for p in self.out_heads.parameters())
            + sum(p.numel() for p in self.trans_net.parameters())
        )


# =============================================================================
# PHASE 4: HETEROSCEDASTIC + ENSEMBLE UNCERTAINTY CORE (H11-D)
# =============================================================================


class _HeteroMember(nn.Module):
    def __init__(self, in_dim: int = 7, hidden: int = 28, out_dim: int = 2):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.Tanh())
        self.mu_head = nn.Linear(hidden, out_dim)
        self.lv_head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        mu = self.mu_head(h)
        lv = torch.clamp(self.lv_head(h), -6.5, 2.2)
        return mu, lv


class UncertaintyConceptCore:
    """Separates aleatoric uncertainty (OOS cross-fitted heteroscedastic NLL variance network)
    from epistemic uncertainty (3-member bootstrap ensemble disagreement), supporting calibrated HOLD
    and active epistemic inquiry.
    """

    def __init__(self, seed: int, arm: str = "ACC_UNCERTAINTY_FULL", n_members: int = 3):
        self.seed = int(seed)
        self.arm = str(arm)
        self.n_members = 1 if self.arm == "HETERO_ONLY" else int(n_members)
        self.members: List[_HeteroMember] = []
        for m in range(self.n_members):
            torch.manual_seed(self.seed * 89 + m * 31 + 3)
            self.members.append(_HeteroMember(7, 28, 2))
        # Compact rotation-invariant quadratic log-std model (15 params -> prevents overfitting on 72-80 rows!)
        torch.manual_seed(self.seed * 131 + 17)
        self.var_net = nn.Linear(14, 1)
        self.rows: List[Dict[str, Any]] = []
        self.ale_hold_thresh = 0.55
        self.dist_radius = 0.50
        self.rng = np.random.default_rng(self.seed * 103 + 7)

    @staticmethod
    def _var_features(inputs: List[Dict[str, Any]]) -> torch.Tensor:
        xs = np.asarray([r["x"] for r in inputs], dtype=np.float32)
        quad = [xs[:, i] * xs[:, j] for i in range(xs.shape[1]) for j in range(i, xs.shape[1])]
        return torch.from_numpy(np.column_stack([xs] + quad))

    def _fit_var_ridge(self, Xv_np: np.ndarray, target_lstd: np.ndarray, reg: float = 1.8) -> None:
        """Closed-form L2-regularized regression on rotation-invariant quadratic features [1, x, x_i*x_j]."""
        Phi = np.column_stack([np.ones(len(Xv_np), dtype=float), Xv_np.astype(float)])
        R = np.eye(Phi.shape[1]) * reg
        R[0, 0] = 1e-4  # Don't penalize intercept
        w = np.linalg.solve(Phi.T @ Phi + R, Phi.T @ target_lstd.astype(float))
        with torch.no_grad():
            self.var_net.bias.copy_(torch.tensor([w[0]], dtype=torch.float32))
            self.var_net.weight.copy_(torch.tensor(w[1:][None, :], dtype=torch.float32))

    def fit(self, rows: List[Dict[str, Any]], steps: int = 150) -> None:
        self.rows = copy.deepcopy(rows)
        X, Y, _ = rows_to_tensors(rows)
        n = len(rows)

        # Compute H010-style distance radius for DISTANCE_HOLD_H010 baseline
        xs_np = np.asarray([r["x"] for r in rows], dtype=float)
        dists = np.linalg.norm(xs_np[:, None] - xs_np[None, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        self.dist_radius = max(0.35, float(np.quantile(dists.min(axis=1), 0.90) * 1.65))

        # 1. Two-pass 4-fold OOS IRLS: Pass 1 identifies high-variance regions, Pass 2 reweights mean fit!
        Xv = self._var_features(rows)
        Xv_np = Xv.numpy()
        sample_w = torch.ones(n, dtype=torch.float32)
        if self.arm not in ("ENSEMBLE_ONLY", "DISTANCE_HOLD_H010"):
            folds = np.arange(n) % 4
            for irls_pass in range(2):
                oos_sq = np.zeros(n, dtype=np.float32)
                for f in range(4):
                    tr = folds != f
                    te = folds == f
                    torch.manual_seed(self.seed * 197 + f * 13 + n + irls_pass * 7)
                    tmp = _HeteroMember(7, 28, 2)
                    opt_f = torch.optim.AdamW(tmp.parameters(), lr=0.015, weight_decay=4e-3)
                    wf = sample_w[tr]
                    for _ in range(130):
                        opt_f.zero_grad()
                        mu_f, _ = tmp(X[tr])
                        per_r = F.smooth_l1_loss(mu_f, Y[tr], beta=0.35, reduction="none").mean(dim=1)
                        (per_r * wf).mean().backward()
                        opt_f.step()
                    tmp.eval()
                    with torch.no_grad():
                        mu_te, _ = tmp(X[te])
                        oos_sq[te] = ((Y[te] - mu_te) ** 2).mean(dim=1).numpy()

                target_lstd = np.clip(0.5 * np.log(np.maximum(oos_sq, 1e-4)), -3.0, 1.0)
                self._fit_var_ridge(Xv_np, target_lstd, reg=0.45)
                with torch.no_grad():
                    tr_ale = np.exp(torch.clamp(self.var_net(Xv).squeeze(-1), -3.0, 1.0).numpy())
                    # Inverse-variance weights strongly downweight noisy points for Pass 2 & ensemble!
                    inv_w = 1.0 / np.maximum(tr_ale ** 2, 0.03)
                    sample_w = torch.from_numpy((inv_w / np.mean(inv_w)).astype(np.float32))

            # Calibrate aleatoric HOLD threshold purely from predicted aleatoric std distribution (zero leakage!)
            with torch.no_grad():
                tr_ale = np.exp(torch.clamp(self.var_net(Xv).squeeze(-1), -3.0, 1.0).numpy())
            p25, p85 = float(np.quantile(tr_ale, 0.25)), float(np.quantile(tr_ale, 0.85))
            if p85 > 0.55 and p85 > 1.75 * max(p25, 0.08):
                self.ale_hold_thresh = float(max(0.45, 0.45 * p25 + 0.55 * p85))
            else:
                self.ale_hold_thresh = 0.85

        # 2. Train ensemble mean predictors (inverse-variance weighted when aleatoric var_net is active!)
        for m_idx, mem in enumerate(self.members):
            torch.manual_seed(self.seed * 89 + m_idx * 31 + len(rows))
            if self.n_members > 1:
                b_rng = np.random.default_rng(self.seed * 41 + m_idx * 17 + len(rows))
                b_idx = b_rng.choice(n, size=n, replace=True)
                Xm, Ym, Wm = X[b_idx], Y[b_idx], sample_w[b_idx]
            else:
                Xm, Ym, Wm = X, Y, sample_w
            opt = torch.optim.AdamW(mem.parameters(), lr=0.015, weight_decay=3e-3)
            mem.train()
            for _ in range(steps):
                opt.zero_grad()
                mu, _ = mem(Xm)
                per_row = ((mu - Ym) ** 2).mean(dim=1)
                (per_row * Wm).mean().backward()
                opt.step()

    def predict_with_uncertainty(self, inputs: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = encode_xa([r["x"] for r in inputs], [int(r["a"]) for r in inputs])
        mus = []
        for mem in self.members:
            mem.eval()
            with torch.no_grad():
                mu, _ = mem(X)
                mus.append(mu.numpy().astype(float))
        mus_arr = np.stack(mus, axis=0)
        mean_pred = np.mean(mus_arr, axis=0)
        epi_var = np.mean(np.var(mus_arr, axis=0), axis=1)
        if self.arm in ("ENSEMBLE_ONLY", "DISTANCE_HOLD_H010"):
            ale_std = np.full(len(inputs), 0.04, dtype=float)
        else:
            Xv = self._var_features(inputs)
            self.var_net.eval()
            with torch.no_grad():
                ale_std = np.exp(torch.clamp(self.var_net(Xv).squeeze(-1), -3.2, 1.1).numpy().astype(float))
        return mean_pred, np.maximum(ale_std, 1e-4), np.sqrt(np.maximum(epi_var, 1e-8))

    def should_hold(self, inputs: List[Dict[str, Any]], ale_std: np.ndarray, epi_std: np.ndarray) -> np.ndarray:
        if self.arm == "DISTANCE_HOLD_H010":
            xs_tr = np.asarray([r["x"] for r in self.rows], dtype=float)
            xs_in = np.asarray([r["x"] for r in inputs], dtype=float)
            min_d = np.linalg.norm(xs_in[:, None] - xs_tr[None, :], axis=2).min(axis=1)
            return min_d > self.dist_radius
        if self.arm == "ENSEMBLE_ONLY":
            return epi_std > 0.45
        return ale_std > self.ale_hold_thresh

    def select_query(self, menu: List[Dict[str, Any]], queried: set[int]) -> int:
        avail = [m for m in menu if int(m["menu_id"]) not in queried]
        if not avail:
            return int(menu[0]["menu_id"])
        if self.arm in ("RANDOM_INQUIRY", "DISTANCE_HOLD_H010"):
            return int(avail[int(self.rng.integers(0, len(avail)))]["menu_id"])
        _, ale_s, epi_s = self.predict_with_uncertainty(avail)
        if self.arm == "HETERO_ONLY":
            idx = int(np.argmax(ale_s))
        else:
            # Target reducible epistemic disagreement while discounting irreducible aleatoric noise!
            score = epi_s - 0.30 * np.maximum(0.0, ale_s - 0.45)
            idx = int(np.argmax(score))
        return int(avail[idx]["menu_id"])

    def param_count(self) -> int:
        tot = sum(p.numel() for mem in self.members for p in mem.parameters())
        if self.arm not in ("ENSEMBLE_ONLY", "DISTANCE_HOLD_H010"):
            tot += sum(p.numel() for p in self.var_net.parameters())
        return int(tot)


# =============================================================================
# PHASE 5: PREDICTION-TRANSITION SHARED REPRESENTATION & CLOSED-LOOP PLANNER
# =============================================================================


class PlanningConceptCore:
    """Tests Phase 5 (H11-E): independent vs shared vs partial-module-shared prediction & transition models."""

    def __init__(self, seed: int, arm: str = "PARTIAL_MODULE_SHARE"):
        self.seed = int(seed)
        self.arm = str(arm)
        torch.manual_seed(self.seed * 107 + 13)

        if self.arm == "INDEPENDENT_PRED_TRANS":
            self.pred_net = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 2))
            self.trans_net = nn.Sequential(nn.Linear(7, 24), nn.SiLU(), nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 4))
        elif self.arm in ("SHARED_PRED_TRANS", "SHARED_PATH_BLOCKED"):
            self.shared = nn.Sequential(nn.Linear(7, 28), nn.SiLU(), nn.Linear(28, 12), nn.Tanh())
            self.pred_head = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 2))
            self.trans_head = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 4))
        elif self.arm == "FIXED_CAP_BASELINE":
            # Single joint multi-task dense MLP of matched capacity
            self.joint = nn.Sequential(nn.Linear(7, 28), nn.SiLU(), nn.Linear(28, 28), nn.Tanh(), nn.Linear(28, 6))
        else:  # PARTIAL_MODULE_SHARE: 3 learnable concept slots with independent sparse gates for pred vs trans!
            self.slots = nn.ModuleList([ConceptSlot(7, 16, 2) for _ in range(3)])
            self.pred_head = SparseGatedHead(3, z_dim=2, raw_dim=7, hidden=18, out_dim=2, use_skip=True)
            self.trans_head = SparseGatedHead(3, z_dim=2, raw_dim=7, hidden=18, out_dim=4, use_skip=True)

        self.share_blocked = (self.arm == "SHARED_PATH_BLOCKED")

    def fit(self, rows: List[Dict[str, Any]], steps: int = 170) -> None:
        X, Y, XN = rows_to_tensors(rows)
        assert XN is not None
        torch.manual_seed(self.seed * 107 + 29)

        if self.arm == "INDEPENDENT_PRED_TRANS":
            opt1 = torch.optim.AdamW(self.pred_net.parameters(), lr=0.014, weight_decay=2e-3)
            opt2 = torch.optim.AdamW(self.trans_net.parameters(), lr=0.014, weight_decay=2e-3)
            for _ in range(steps):
                opt1.zero_grad(); F.mse_loss(self.pred_net(X), Y).backward(); opt1.step()
                opt2.zero_grad(); F.mse_loss(self.trans_net(X), XN).backward(); opt2.step()
        elif self.arm in ("SHARED_PRED_TRANS", "SHARED_PATH_BLOCKED"):
            params = list(self.shared.parameters()) + list(self.pred_head.parameters()) + list(self.trans_head.parameters())
            opt = torch.optim.AdamW(params, lr=0.014, weight_decay=2e-3)
            for _ in range(steps):
                opt.zero_grad()
                z = self.shared(X)
                loss = F.mse_loss(self.pred_head(z), Y) + F.mse_loss(self.trans_head(z), XN)
                loss.backward()
                opt.step()
        elif self.arm == "FIXED_CAP_BASELINE":
            opt = torch.optim.AdamW(self.joint.parameters(), lr=0.014, weight_decay=2e-3)
            target = torch.cat([Y, XN], dim=-1)
            for _ in range(steps):
                opt.zero_grad()
                F.mse_loss(self.joint(X), target).backward()
                opt.step()
        else:  # PARTIAL_MODULE_SHARE
            params = list(self.slots.parameters()) + list(self.pred_head.parameters()) + list(self.trans_head.parameters())
            opt = torch.optim.AdamW(params, lr=0.014, weight_decay=2e-3)
            for _ in range(steps):
                opt.zero_grad()
                zs = [sl(X) for sl in self.slots]
                lp = F.mse_loss(self.pred_head(zs, X), Y)
                lt = F.mse_loss(self.trans_head(zs, X), XN)
                reg = 0.015 * (self.pred_head.gates().mean() + self.trans_head.gates().mean())
                (lp + lt + reg).backward()
                opt.step()

    def predict_y(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        with torch.no_grad():
            if self.arm == "INDEPENDENT_PRED_TRANS":
                return self.pred_net(X).numpy().astype(float)
            if self.arm in ("SHARED_PRED_TRANS", "SHARED_PATH_BLOCKED"):
                z = self.shared(X)
                if self.share_blocked:
                    z = torch.zeros_like(z)
                return self.pred_head(z).numpy().astype(float)
            if self.arm == "FIXED_CAP_BASELINE":
                return self.joint(X)[:, :2].numpy().astype(float)
            zs = [sl(X) for sl in self.slots]
            return self.pred_head(zs, X).numpy().astype(float)

    def predict_next(self, x: np.ndarray, a: np.ndarray | List[int]) -> np.ndarray:
        X = encode_xa(x, a)
        with torch.no_grad():
            if self.arm == "INDEPENDENT_PRED_TRANS":
                out = self.trans_net(X).numpy().astype(float)
            elif self.arm in ("SHARED_PRED_TRANS", "SHARED_PATH_BLOCKED"):
                z = self.shared(X)
                if self.share_blocked:
                    z = torch.zeros_like(z)
                out = self.trans_head(z).numpy().astype(float)
            elif self.arm == "FIXED_CAP_BASELINE":
                out = self.joint(X)[:, 2:].numpy().astype(float)
            else:
                zs = [sl(X) for sl in self.slots]
                out = self.trans_head(zs, X).numpy().astype(float)
            return np.clip(out, -1.6, 1.6)

    def param_count(self) -> int:
        if self.arm == "INDEPENDENT_PRED_TRANS":
            return int(sum(p.numel() for p in self.pred_net.parameters()) + sum(p.numel() for p in self.trans_net.parameters()))
        if self.arm in ("SHARED_PRED_TRANS", "SHARED_PATH_BLOCKED"):
            return int(sum(p.numel() for m in (self.shared, self.pred_head, self.trans_head) for p in m.parameters()))
        if self.arm == "FIXED_CAP_BASELINE":
            return int(sum(p.numel() for p in self.joint.parameters()))
        return int(sum(p.numel() for m in (self.slots, self.pred_head, self.trans_head) for p in m.parameters()))


def closed_loop_replan_action(
    x: np.ndarray,
    target: float,
    rem_horizon: int,
    action_cost: float,
    pred_fn,
    trans_fn,
    channel: int = 0,
) -> Tuple[int, List[int], float]:
    """2-step receding-horizon closed-loop planner using public numeric target & action_cost."""
    h = min(int(rem_horizon), 2)
    seqs = np.asarray(list(product(range(3), repeat=h)), dtype=int)
    px = np.repeat(np.asarray(x, dtype=float)[None, :], len(seqs), axis=0)
    tot_loss = np.zeros(len(seqs), dtype=float)
    for step_acts in seqs.T:
        y_hat = pred_fn(px, step_acts)[:, channel]
        tot_loss += (y_hat - float(target)) ** 2 + float(action_cost) * (step_acts != 1)
        px = trans_fn(px, step_acts)
    best = int(np.argmin(tot_loss))
    return int(seqs[best, 0]), seqs[best].tolist(), float(tot_loss[best])
