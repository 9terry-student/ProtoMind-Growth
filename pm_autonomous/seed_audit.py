
"""Pre-seed commitments and finite-population inference for prospective V1 replay."""

from fractions import Fraction
from math import comb
from pathlib import Path

from .core import digest, load_json, sha_bytes_lf, sha_file

INFERENCE = "FINITE_SEED_POPULATION_SIGN_BOUND_V1"
ISSUANCE = "PM_SUPERVISOR_RANDBITS63_ORDERED_V1"
MIN_SEED = 10**12
MAX_SEED = 2**63 - 1
MAX_EXCLUSIONS = 2**32
MIN_POPULATION = MAX_SEED - MIN_SEED + 1 - MAX_EXCLUSIONS

# Raw bytes for the historical role files. The other files are normalized to
# LF because Git's Windows checkout can translate their line endings.
SOURCES = (
    "pm_autonomous/blind_env.py", "pm_autonomous/seed_protocol.py",
    "pm_autonomous/engine.py", "pm_autonomous/partition_runtime.py",
    "pm_autonomous/partition_contract.py", "pm_autonomous/preregistration.py",
    "pm_autonomous/program_supervisor.py", "pm_autonomous/succession.py",
    "pm_autonomous/codex_orchestrator.py", "pm_autonomous/slots.py", "pm_autonomous/quota.py",
    "pm_autonomous/run_codex_windows.ps1", "pm_autonomous/drive_sync.py",
    "pm_autonomous/core.py", "pm_autonomous/roles.py",
    "pm_autonomous/seed_audit.py", "pm_autonomous/seed_audit_job.py",
    "pm_autonomous/partition_executor.py", "pm_autonomous/partition_reviewer.py",
    "tools/verify_seed_replay.mjs", "pm_autonomous/tests/test_seed_audit.py",
)
RAW_SOURCES = {"pm_autonomous/partition_executor.py", "pm_autonomous/partition_reviewer.py"}
VECTORS = "pm_autonomous/docs/SEED_REPLAY_V1_VECTORS.json"


def binomial_tail(n: int, threshold: int, p: Fraction) -> Fraction:
    return sum((comb(n, k) * p**k * (1 - p)**(n - k) for k in range(threshold, n + 1)), Fraction())


def collision_bound(n: int, population: int = MIN_POPULATION) -> Fraction:
    return Fraction(comb(n, 2), population)


def inference_bounds(n: int, threshold: int, alternative: Fraction) -> tuple[Fraction, Fraction]:
    delta = collision_bound(n)
    return (min(Fraction(1), binomial_tail(n, threshold, Fraction(1, 2)) + delta),
            max(Fraction(), binomial_tail(n, threshold, alternative) - delta))


def protocol_receipt() -> dict:
    repo = Path(__file__).resolve().parents[1]
    return {
        "schema": "pm_seed_protocol_audit_receipt_v1",
        "issuance_algorithm": ISSUANCE,
        "replay_algorithm": "PM_SHA256_DRAW_V1",
        "runtime": "CPython secrets.randbits(63), backed by SystemRandom and OS entropy (BCryptGenRandom on Windows).",
        "integer_seed_range": [MIN_SEED, MAX_SEED],
        "acceptance": (
            "Take the first distinct candidates in draw order after discarding values below 10^12, "
            "registered confirmation seeds, the five code-frozen confirmation seeds, all prior "
            "development seeds and duplicates from this batch. No sorting, world-dependent filtering, "
            "outcome-based replacement or optional stopping. Abort if the bounded raw draw loop exhausts."
        ),
        "custody": (
            "The Experiment Supervisor alone issues a batch under the controller lock after independent "
            "preregistration approval. Persist one ordered batch atomically in DEV_SEED_REGISTRY before "
            "publishing INPUT; on recovery verify the batch and reuse the exact sequence. Completed execution "
            "units are reused; interrupted work never receives replacement seeds. Incomplete fixed-n batches "
            "cannot be scored. The role CLI does not receive the registry or Executor results during review; "
            "accepted role event streams are tool-free. The Windows user and the controller remain trusted."
        ),
        "serialization": {
            "input": "ASCII PM_SHA256_DRAW_V1:<canonical unsigned decimal seed>:<label>",
            "decimal": "No sign, padding or leading zero. No whitespace, newline, BOM or NUL.",
            "label_pattern": "[a-z][a-z0-9_]{0,31}",
            "draw_table": "A JSON object of 1–32 distinct labels with integer moduli 2–65536. "
                          "The three partition streams use distinct labels. Reordering JSON keys changes no draw.",
            "output": "SHA-256 of the input bytes, interpreted as an unsigned big-endian integer, modulo the label modulus.",
            "world": "Truth is the candidate ID. Physical action=(logical action+action_shift) mod actions. "
                     "Reply=(raw bucket index+symbol_shift) mod observation_modulus. Buckets assign contiguous "
                     "candidate IDs in registration order. Reset uses the registered sentinel.",
        },
        "paired_unit": "One seed gives one primary strict-win indicator. Both arms and the agreement control "
                       "share the same truth, action shift and symbol shift; the control contributes no trials. "
                       "The two implementations receive the same input and are cross-checks of the same trial.",
        "statistical_model": {
            "id": INFERENCE,
            "estimand": "Fraction of strict wins in the frozen eligible seed population under the frozen deterministic mapping.",
            "assumptions": "Fresh uniform raw candidates conditional on prior history, content-blind exclusions, "
                           "uniform ordered sampling without replacement, a frozen deterministic per-seed outcome, "
                           "fixed n and complete paired results. Null population win fraction <= 1/2. "
                           "An incomplete run has no rejection; never condition a null claim on successful completion.",
            "calibration": "Count has a hypergeometric distribution at a specified population win count. Use "
                           "min(1, binomial tail at 1/2 + C(n,2)/N_min) for an upper p-value bound and "
                           "max(0, binomial tail at the alternative - C(n,2)/N_min) as a lower power bound "
                           "if the actual eligible-population win fraction is at least the stated alternative.",
            "proof": "Couple IID uniform draws with an ordered distinct sample by retaining the first IID draw "
                     "sequence when distinct, and resampling a distinct tuple on collision. The chance of "
                     "a difference is at most C(n,2)/N; monotonic binomial tails handle the composite null "
                     "and the one-sided alternative.",
            "population_lower_bound_decimal": str(MIN_POPULATION),
            "excluded_seed_limit": MAX_EXCLUSIONS,
            "limitations": "Distinct inputs and deterministic SHA-256 do not prove independent or uniform outputs. "
                           "Power-of-two moduli preserve uniformity of ideal digest outputs. Enumerating ideal "
                           "fixture draws is a model-based planning check only and does not certify the actual "
                           "population's win fraction or achieved power. The lower power bound assumes the full batch "
                           "is observed and does not include budget or infrastructure failures. Report claims for this "
                           "synthetic finite population only.",
        },
        "freeze_before_review": [
            "proposal and estimand", "sample size and strict-win decision rule", "population/exclusion commitment",
            "mapping and each stream modulus", "cost ceiling", "source hashes", "independent replay and test vectors",
        ],
        "reproduction": {
            "vectors": load_json(repo / VECTORS),
            "command": "python -m pytest -q pm_autonomous/tests/test_seed_audit.py",
            "checks": "Independent Node byte-fold and interval-based world implementation compared "
                      "with both Python roles, plus isolated registry and exact finite-population checks.",
        },
        "source_sha256": {
            name: (sha_file if name in RAW_SOURCES else sha_bytes_lf)(repo / name) for name in SOURCES
        },
        "hash_bytes": "Raw historical role files; UTF-8 source bytes with CRLF normalized to LF otherwise.",
    }


def freeze_population(root: Path, purpose: str, *, allow_issued: bool = False) -> dict:
    from .blind_env import FROZEN_V101_CONFIRMATION_SEEDS

    confirmation = root / "authority/SEED_REGISTRY.json"
    registry = root / "authority/DEV_SEED_REGISTRY.json"
    registered = load_json(confirmation)["seeds"] if confirmation.is_file() else []
    batches = load_json(registry)["batches"] if registry.is_file() else []
    other_batches = [batch for batch in batches if batch["purpose"] != purpose]
    current = len(batches) - len(other_batches)
    if current and (not allow_issued or current != 1 or batches[-1]["purpose"] != purpose):
        raise RuntimeError("INTEGRITY_FAILURE:unexpected development batch at population freeze")
    seeds = [*registered, *FROZEN_V101_CONFIRMATION_SEEDS,
             *(seed for batch in other_batches for seed in batch["seeds"])]
    if any(type(seed) is not int or not 0 <= seed <= MAX_SEED for seed in seeds):
        raise RuntimeError("INTEGRITY_FAILURE:invalid excluded development or confirmation seed")
    excluded = {seed for seed in seeds if seed >= MIN_SEED}
    if len(excluded) > MAX_EXCLUSIONS:
        raise RuntimeError("WAIT_PROTOCOL:eligible seed population below audited bound")
    return {
        "confirmation_sha256": sha_file(confirmation) if confirmation.is_file() else None,
        "prior_batches_sha256": digest(other_batches),
        "excluded_in_range": len(excluded),
        "eligible_population_decimal": str(MAX_SEED - MIN_SEED + 1 - len(excluded)),
    }
