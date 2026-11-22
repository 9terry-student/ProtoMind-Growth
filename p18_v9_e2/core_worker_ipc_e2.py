"""Strict Subprocess-Isolated IPC Worker & Client for P18-v9 / E2 Core.

Enforces hard process-boundary information isolation:
  - Child process loads ONLY p18_v9_e2.core_e2 (NEVER e2_world, evaluator_spec, etc.)
  - Strict wire-field allowlist rejects any forbidden/oracle keys immediately!
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ALLOWED_FIELDS = {
    "init": {"cmd", "width", "actions", "arm"},
    "prepare": {"cmd", "obs", "step", "generate"},
    "act": {"cmd", "draw", "effective_question"},
    "observe": {"cmd", "next_obs"},
    "predict_delta": {"cmd", "obs", "action", "target"},
    "plan_goal": {"cmd", "obs", "target_sensor", "desired_sign", "min_delta", "remaining_steps", "reuse_mode", "draw"},
    "checkpoint": {"cmd"},
    "audit_modules": {"cmd"},
    "shutdown": {"cmd"},
}

FORBIDDEN_MODULE_SUBSTRINGS = (
    "e2_world",
    "e2_contract",
    "worlds",
    "runner",
    "confirmation",
    "adversarial_nulls",
)


def _validate_msg(msg: Dict[str, Any]) -> str:
    cmd = msg.get("cmd")
    if cmd not in ALLOWED_FIELDS:
        raise ValueError(f"forbidden IPC cmd: {cmd}")
    extra = set(msg.keys()) - ALLOWED_FIELDS[cmd]
    if extra:
        raise ValueError(f"forbidden wire fields for {cmd}: {sorted(extra)}")
    return str(cmd)


def _worker_main() -> None:
    from p18_v9_e2.core_e2 import E2SynthesisCore

    core: Optional[E2SynthesisCore] = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            cmd = _validate_msg(msg)
            if cmd == "init":
                core = E2SynthesisCore(int(msg["width"]), int(msg["actions"]), arm=str(msg["arm"]))
                resp: Dict[str, Any] = {"ok": True}
            elif cmd == "audit_modules":
                loaded = sorted(
                    m for m in sys.modules
                    if any(sub in m.lower() for sub in FORBIDDEN_MODULE_SUBSTRINGS)
                )
                resp = {"ok": True, "isolated": len(loaded) == 0, "forbidden_modules_loaded": loaded}
            elif cmd == "shutdown":
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                return
            else:
                assert core is not None
                if cmd == "prepare":
                    res = core.prepare(msg["obs"], step=int(msg["step"]), generate=msg.get("generate"))
                    resp = {"ok": True, "result": res}
                elif cmd == "act":
                    res = core.act(draw=int(msg["draw"]), effective_question=msg.get("effective_question"))
                    resp = {"ok": True, "result": res}
                elif cmd == "observe":
                    res = core.observe(msg["next_obs"])
                    resp = {"ok": True, "result": res}
                elif cmd == "predict_delta":
                    val = core.predict_delta(msg["obs"], int(msg["action"]), int(msg["target"]))
                    resp = {"ok": True, "result": val}
                elif cmd == "plan_goal":
                    act = core.plan_goal_action(
                        msg["obs"],
                        target_sensor=int(msg["target_sensor"]),
                        desired_sign=int(msg["desired_sign"]),
                        min_delta=float(msg["min_delta"]),
                        remaining_steps=int(msg["remaining_steps"]),
                        reuse_mode=str(msg.get("reuse_mode", "ALLOW")),
                        draw=int(msg.get("draw", 0)),
                    )
                    resp = {"ok": True, "result": act}
                elif cmd == "checkpoint":
                    resp = {"ok": True, "result": core.checkpoint()}
                else:
                    raise ValueError(f"unhandled cmd: {cmd}")
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


class SubprocessCoreClientE2:
    """Host-side IPC client communicating with E2SynthesisCore over strict stdin/stdout JSON lines."""

    def __init__(self, width: int, actions: int, *, arm: str = "E2_A2_CORE_SYNTHESIS") -> None:
        self.width = int(width)
        self.actions = int(actions)
        self.arm = str(arm)
        self.wire_messages_sent = 0
        self._proc: Optional[subprocess.Popen[str]] = None

    def __enter__(self) -> "SubprocessCoreClientE2":
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
        )
        self.call({"cmd": "init", "width": self.width, "actions": self.actions, "arm": self.arm})
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._proc is not None:
            try:
                self.call({"cmd": "shutdown"})
            except Exception:  # noqa: BLE001
                pass
            self._proc.wait(timeout=5)
            self._proc = None

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self.wire_messages_sent += 1
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"E2 IPC worker terminated unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise ValueError(resp.get("error", "unknown IPC error"))
        return resp

    def audit_modules(self) -> Dict[str, Any]:
        return self.call({"cmd": "audit_modules"})

    def prepare(self, obs: Sequence[float], *, step: int, generate: Optional[bool] = None) -> Dict[str, Any]:
        return self.call({"cmd": "prepare", "obs": list(obs), "step": int(step), "generate": generate})["result"]

    def act(self, *, draw: int, effective_question: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.call({"cmd": "act", "draw": int(draw), "effective_question": effective_question})["result"]

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        return self.call({"cmd": "observe", "next_obs": list(next_obs)})["result"]

    def checkpoint(self) -> Dict[str, Any]:
        return self.call({"cmd": "checkpoint"})["result"]


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
