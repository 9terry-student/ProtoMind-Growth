import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

start = time.time()
out = Path("/kaggle/working")
src = out / "source"
os.environ.update(HF_HOME="/tmp/exp3-hf", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
model_id = "Qwen/Qwen3-1.7B"
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
stage = "components"
info = dict(stage=stage, started=start, model=model_id, revision=revision, tokenizer_revision=revision,
            python=sys.version, status="started")


def save(name, data):
    (out / name).write_text(json.dumps(data, indent=1, allow_nan=False))


def setup():
    # Earlier runs' outputs may be mounted too; take source only from the dataset.
    inp, = [p for p in Path("/kaggle/input").rglob("exp3-kv-source") if p.is_dir()]
    for package, marker in (("exp3", "instances.py"), ("tests", "test_data.py"), ("scripts", "make_dataset.py")):
        target = src / package
        target.mkdir(parents=True)
        folder, = [p.parent for p in inp.rglob(marker)]
        for p in folder.glob("*.py"):
            shutil.copyfile(p, target / p.name)
        assert (target / marker).exists(), package
    sys.path.insert(0, str(src))
    from exp3.data import generate
    generate(src)
    test = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=src,
                          capture_output=True, text=True)
    (out / "pytest.log").write_text(test.stdout + test.stderr)
    print(test.stdout[-1800:], flush=True)
    test.check_returncode()
    info["tests"] = test.stdout.splitlines()[-1]


def load():
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    info.update(torch=torch.__version__, transformers=transformers.__version__, precision=str(dtype),
                devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    save("state.json", info)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                attn_implementation="sdpa").to(device).eval().requires_grad_(False)
    assert not torch.is_grad_enabled() and not any(p.requires_grad for p in model.parameters())
    info.update(tokenizer=type(tok).__name__, config=model.config.to_dict(), frozen=True)
    return model, tok


try:
    setup()
    if stage == "analysis":
        from exp3.run import analyze
        analyze(Path("/kaggle/input"), out)
    else:
        model, tok = load()
        from exp3.run import run
        run(model, tok, out, stage, info)
    info["status"] = "complete"
except Exception:
    info["status"] = "failed"
    (out / "error.txt").write_text(traceback.format_exc())
    print(traceback.format_exc()[-2000:])
finally:
    info["finished"] = time.time()
    info["wall_s"] = info["finished"] - start
    save("state.json", info)
    (out / "SHA256SUMS").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " +
        str(p.relative_to(out)) + "\n" for p in sorted(out.rglob("*")) if p.is_file() and
        not any(part.startswith(".") or part == "__pycache__" for part in p.parts)))
    print("EXP3", info["status"], info["wall_s"], flush=True)
