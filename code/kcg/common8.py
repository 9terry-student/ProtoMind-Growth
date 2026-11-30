"""R008 run utilities: runs root, RUN_META with a code hash covering every package the jobs import."""
import hashlib, os
from kcloom import common as C

CODE_ROOT = C.CODE_ROOT
RUNS_ROOT = os.environ.get("R008_RUNS", os.path.abspath(os.path.join(CODE_ROOT, "..", "runs_r008")))
PKGS = ("kcg", "kcd", "hcd", "kcloom", "loom0", "nous_h", "scripts_r008")


def code_hash():
    h = hashlib.sha256()
    for sub in PKGS:
        d = os.path.join(CODE_ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py"):
                h.update((sub + "/" + fn).encode()); h.update(open(os.path.join(d, fn), "rb").read())
    return h.hexdigest()


HASH_AT_IMPORT = code_hash()


def run_meta(extra=None):
    m = C.run_meta(extra)
    m["code_sha256_r008"] = code_hash(); m["code_sha256_r008_at_import"] = HASH_AT_IMPORT
    return m


jdump, jload, utc, paired_log_ratio, gmean = C.jdump, C.jload, C.utc, C.paired_log_ratio, C.gmean
