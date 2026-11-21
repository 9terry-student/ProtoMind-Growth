"""Subprocess-Separated Core IPC Worker & Strict Wire Client for P18-v6 Audit.

Runs SelfInquiryCoreV6 inside an isolated child Python process that NEVER imports any
world or evaluator module. All communication crosses stdin/stdout as strict JSON lines
with an explicit allowlist of numeric/protocol fields; any unexpected or oracle-like
key on the wire triggers an immediate hard ValueError rejection.
"""

from __future__ import annotations

import json
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

ALLOWED_CMD_FIELDS: Dict[str, set] = {
    "init": {"cmd", "core_version", "width", "actions", "alpha_world"},
    "prepare": {"cmd", "obs", "step", "generate", "allow_knowledge_in_qgen"},
    "act": {"cmd", "policy", "draw", "effective"},
    "observe": {"cmd", "next_obs"},
    "predict": {"cmd", "obs", "use_knowledge", "knowledge_override"},
    "plan_goal": {"cmd", "obs", "target_sensor", "desired_sign", "remaining_steps", "use_knowledge", "knowledge_override"},
    "checkpoint": {"cmd"},
    "restore": {"cmd", "ckpt"},
    "audit_modules": {"cmd"},
    "quit": {"cmd"},
}

FORBIDDEN_WIRE_KEYS = {
    "hidden_laws",
    "active_laws",
    "oracle_truth",
    "ground_truth",
    "evaluator_spec",
    "shift_kind",
    "shifted_law_name",
    "post_shift_law",
    "true_law",
    "world_seed",
}


def _assert_clean_wire_payload(msg: Dict[str, Any]) -> None:
    if not isinstance(msg, dict) or "cmd" not in msg:
        raise ValueError("malformed IPC payload")
    cmd = msg["cmd"]
    if cmd not in ALLOWED_CMD_FIELDS:
        raise ValueError(f"unsupported IPC cmd: {cmd}")
    unknown = set(msg.keys()) - ALLOWED_CMD_FIELDS[cmd]
    if unknown:
        raise ValueError(f"forbidden/unknown IPC wire fields for {cmd}: {sorted(unknown)}")
    for k in msg:
        if k.lower() in FORBIDDEN_WIRE_KEYS:
            raise ValueError(f"oracle key rejected on IPC wire: {k}")
    for obs_key in ("obs", "next_obs"):
        if obs_key in msg:
            vec = msg[obs_key]
            if not isinstance(vec, list) or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) for v in vec):
                raise ValueError(f"non-numeric or non-finite {obs_key} rejected on IPC wire")


def _worker_main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    core: Any = None
    CoreCls: Any = None

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            _assert_clean_wire_payload(msg)
            cmd = msg["cmd"]
            if cmd == "quit":
                sys.stdout.write(json.dumps({"ok": True, "result": "BYE"}) + "\n")
                sys.stdout.flush()
                return
            if cmd == "init":
                ver = msg.get("core_version", "v6_2")
                if ver == "v6_1":
                    from p18_v6.core_v6_1 import SelfInquiryCoreV6 as CoreCls
                elif ver == "v6_2":
                    from p18_v6.core_v6_2 import SelfInquiryCoreV6 as CoreCls
                elif ver == "v6_3":
                    from p18_v6.core_v6_3 import SelfInquiryCoreV6 as CoreCls
                else:
                    raise ValueError(f"unknown core_version: {ver}")
                core = CoreCls(
                    width=int(msg["width"]),
                    actions=int(msg["actions"]),
                    alpha_world=float(msg.get("alpha_world", 0.01)),
                )
                res: Any = {"initialized": True, "core_version": ver}
            elif cmd == "audit_modules":
                loaded = sorted(m for m in sys.modules if "worlds" in m.lower() or "evaluator" in m.lower())
                res = {"forbidden_modules_loaded": loaded, "isolated": len(loaded) == 0}
            elif core is None:
                raise ValueError("core not initialized")
            elif cmd == "prepare":
                res = core.prepare(
                    msg["obs"],
                    step=int(msg["step"]),
                    generate=bool(msg.get("generate", True)),
                    allow_knowledge_in_qgen=bool(msg.get("allow_knowledge_in_qgen", True)),
                )
            elif cmd == "act":
                res = core.act(
                    policy=str(msg["policy"]),
                    draw=int(msg["draw"]),
                    effective=msg.get("effective"),
                )
            elif cmd == "observe":
                res = core.observe(msg["next_obs"])
            elif cmd == "predict":
                res = core.predict(
                    msg["obs"],
                    use_knowledge=bool(msg.get("use_knowledge", True)),
                    knowledge_override=msg.get("knowledge_override"),
                )
            elif cmd == "plan_goal":
                res = core.plan_goal_action(
                    msg["obs"],
                    target_sensor=int(msg["target_sensor"]),
                    desired_sign=int(msg["desired_sign"]),
                    remaining_steps=int(msg["remaining_steps"]),
                    use_knowledge=bool(msg.get("use_knowledge", True)),
                    knowledge_override=msg.get("knowledge_override"),
                )
            elif cmd == "checkpoint":
                res = core.checkpoint()
            elif cmd == "restore":
                core = CoreCls.restore(msg["ckpt"])
                res = {"restored": True}
            else:
                raise ValueError(f"unhandled cmd: {cmd}")
            sys.stdout.write(json.dumps({"ok": True, "result": res}, allow_nan=False) + "\n")
            sys.stdout.flush()
        except Exception as exc:  # noqa: BLE001
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            sys.stdout.flush()


class SubprocessCoreClient:
    """Host-side IPC client communicating with isolated core_worker_ipc subprocess."""

    def __init__(self, width: int, actions: int, *, core_version: str = "v6_2", alpha_world: float = 0.01) -> None:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self.wire_messages_sent = 0
        self.call({
            "cmd": "init",
            "core_version": core_version,
            "width": int(width),
            "actions": int(actions),
            "alpha_world": float(alpha_world),
        })

    def call(self, payload: Dict[str, Any]) -> Any:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.wire_messages_sent += 1
        self.proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"core worker terminated unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise ValueError(resp.get("error", "unknown IPC error"))
        return resp["result"]

    def audit_modules(self) -> Dict[str, Any]:
        return self.call({"cmd": "audit_modules"})

    def prepare(self, obs: Sequence[float], step: int, generate: bool = True, *, allow_knowledge_in_qgen: bool = True) -> Dict[str, Any]:
        return self.call({
            "cmd": "prepare",
            "obs": [float(v) for v in obs],
            "step": int(step),
            "generate": bool(generate),
            "allow_knowledge_in_qgen": bool(allow_knowledge_in_qgen),
        })

    def act(self, policy: str, draw: int, effective: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.call({"cmd": "act", "policy": policy, "draw": int(draw), "effective": effective})

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        return self.call({"cmd": "observe", "next_obs": [float(v) for v in next_obs]})

    def checkpoint(self) -> Dict[str, Any]:
        return self.call({"cmd": "checkpoint"})

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.call({"cmd": "quit"})
            except Exception:  # noqa: BLE001
                pass
            self.proc.wait(timeout=5)

    def __enter__(self) -> "SubprocessCoreClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


if __name__ == "__main__":
    _worker_main()
