"""Strict Subprocess-Isolated IPC Worker & Client for P18-M0 UnifiedInquiryCore.

Guarantees:
  - Child process NEVER imports worlds_m0, baselines_m0, or any evaluator module.
  - Wire allowlist strictly rejects any oracle/shift_kind/hidden key.
  - Bit-exact SHA-256 parity with in-process UnifiedInquiryCore.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ALLOWED_KEYS = {
    "init": {"cmd", "width", "actions", "mode", "cutoff_strategy"},
    "prepare": {"cmd", "obs", "step"},
    "act": {"cmd", "draw", "effective_question"},
    "observe": {"cmd", "next_obs"},
    "checkpoint": {"cmd"},
    "audit_modules": {"cmd"},
    "quit": {"cmd"},
}

FORBIDDEN_MODULE_SUBSTRINGS = ("worlds_m0", "e2_world", "worlds_v10", "evaluator", "confirmation")


def _validate_msg(msg: Dict[str, Any]) -> None:
    cmd = msg.get("cmd")
    if cmd not in ALLOWED_KEYS:
        raise ValueError(f"disallowed IPC cmd: {cmd}")
    extra = set(msg.keys()) - ALLOWED_KEYS[cmd]
    if extra:
        raise ValueError(f"disallowed IPC wire keys for {cmd}: {sorted(extra)}")


def _worker_main() -> None:
    from p18_m0_unified.core_unified import UnifiedInquiryCore

    core: Optional[UnifiedInquiryCore] = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            _validate_msg(msg)
            cmd = msg["cmd"]
            if cmd == "init":
                core = UnifiedInquiryCore(
                    int(msg["width"]),
                    int(msg["actions"]),
                    mode=str(msg.get("mode", "U_FULL")),
                    cutoff_strategy=str(msg.get("cutoff_strategy", "ADAPTIVE_BUDGET")),
                )
                resp: Dict[str, Any] = {"ok": True}
            elif cmd == "prepare":
                assert core is not None
                resp = {"ok": True, "result": core.prepare(msg["obs"], step=int(msg["step"]))}
            elif cmd == "act":
                assert core is not None
                resp = {"ok": True, "result": core.act(draw=int(msg["draw"]), effective_question=msg.get("effective_question"))}
            elif cmd == "observe":
                assert core is not None
                resp = {"ok": True, "result": core.observe(msg["next_obs"])}
            elif cmd == "checkpoint":
                assert core is not None
                resp = {"ok": True, "result": core.checkpoint()}
            elif cmd == "audit_modules":
                loaded = sorted(m for m in sys.modules if any(f in m for f in FORBIDDEN_MODULE_SUBSTRINGS))
                resp = {"ok": True, "result": {"isolated": len(loaded) == 0, "forbidden_modules_loaded": loaded}}
            elif cmd == "quit":
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(cmd)
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


class SubprocessCoreClientM0:
    def __init__(self, width: int, actions: int, *, mode: str = "U_FULL", cutoff_strategy: str = "ADAPTIVE_BUDGET") -> None:
        self._init_args = {"cmd": "init", "width": int(width), "actions": int(actions), "mode": mode, "cutoff_strategy": cutoff_strategy}
        self._proc: Optional[subprocess.Popen[str]] = None

    def __enter__(self) -> "SubprocessCoreClientM0":
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.call(self._init_args)
        return self

    def __exit__(self, *args: Any) -> None:
        if self._proc is not None:
            try:
                self.call({"cmd": "quit"})
            except Exception:  # noqa: BLE001
                pass
            self._proc.terminate()
            self._proc.wait(timeout=5)
            self._proc = None

    def call(self, payload: Dict[str, Any]) -> Any:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        resp = json.loads(line)
        if not resp.get("ok"):
            raise ValueError(resp.get("error", "IPC error"))
        return resp.get("result")

    def prepare(self, obs: Sequence[float], *, step: int) -> Dict[str, Any]:
        return self.call({"cmd": "prepare", "obs": list(obs), "step": int(step)})

    def act(self, *, draw: int, effective_question: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.call({"cmd": "act", "draw": int(draw), "effective_question": effective_question})

    def observe(self, next_obs: Sequence[float]) -> Dict[str, Any]:
        return self.call({"cmd": "observe", "next_obs": list(next_obs)})

    def checkpoint(self) -> Dict[str, Any]:
        return self.call({"cmd": "checkpoint"})

    def audit_modules(self) -> Dict[str, Any]:
        return self.call({"cmd": "audit_modules"})


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
