"""Active read/write KnowledgeStore for continual concept accumulation, scope memory, and failure reuse."""
from copy import deepcopy
import json

if __package__:
    from inquiry_010.core import dag_value, encode_dag
else:
    import prior
    dag_value, encode_dag = prior.dag_value, prior.encode_dag

MASK64 = (1 << 64) - 1


def signature_of(vec):
    return sum((int(b) & 1) << i for i, b in enumerate(vec))


def canonical_signature(sig):
    return min(sig, sig ^ MASK64)


def json_bytes(obj):
    return len(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


class KnowledgeStore:
    """Persistent, checkpoint-serializable store actively queried and updated across phases."""

    def __init__(self, enable_failure_memory=True, enable_scope_memory=True, enable_composition=True):
        self.enable_failure_memory = enable_failure_memory
        self.enable_scope_memory = enable_scope_memory
        self.enable_composition = enable_composition
        self.concepts = {}          # cid -> dict(cid, version, kind, dag, sig, origin_phase, origin_action, parents, status, reused_in)
        self.active_by_source = {}  # source_action (0 or 1) -> cid
        self.derived_cids = []      # ordered list of derived concept cids promoted from validated targets
        self.relations = {}         # rid -> dict(rid, phase, action, grid, scope_predicate, status, deps, evidence, reuse_count)
        self.scopes = []            # list of discovered scope predicates (predicate_name, phase, action, valid_base, exc_rescue, hits)
        self.failures = []          # list of active FailureEntry dicts queried at runtime
        self.query_log = []         # runtime trace of actual store reads (NOT post-hoc!)
        self.duplicate_rejections = 0
        self.next_cid = 1
        self.next_rid = 1

    def to_dict(self):
        return {
            "enable_failure_memory": self.enable_failure_memory,
            "enable_scope_memory": self.enable_scope_memory,
            "enable_composition": self.enable_composition,
            "concepts": deepcopy(self.concepts),
            "active_by_source": dict(self.active_by_source),
            "derived_cids": list(self.derived_cids),
            "relations": deepcopy(self.relations),
            "scopes": deepcopy(self.scopes),
            "failures": deepcopy(self.failures),
            "query_log": deepcopy(self.query_log),
            "duplicate_rejections": self.duplicate_rejections,
            "next_cid": self.next_cid,
            "next_rid": self.next_rid,
        }

    @classmethod
    def from_dict(cls, d):
        st = cls(d["enable_failure_memory"], d["enable_scope_memory"], d["enable_composition"])
        st.concepts = deepcopy(d["concepts"])
        st.active_by_source = {int(k): v for k, v in d["active_by_source"].items()}
        st.derived_cids = list(d["derived_cids"])
        st.relations = deepcopy(d["relations"])
        st.scopes = deepcopy(d["scopes"])
        st.failures = deepcopy(d["failures"])
        st.query_log = deepcopy(d["query_log"])
        st.duplicate_rejections = d["duplicate_rejections"]
        st.next_cid = d["next_cid"]
        st.next_rid = d["next_rid"]
        return st

    def concept_vector(self, cid):
        dag = self.concepts[cid]["dag"]
        return [dag_value(dag, x) for x in range(64)]

    def register_concept(self, vec, kind, phase, origin_action, parents=()):
        """Register a validated source or derived concept; detect functional equivalence up to complement."""
        sig = signature_of(vec)
        canon = canonical_signature(sig)
        # Check for functional duplicate across ALL existing concepts (even different syntax/origin!)
        for existing_cid, item in self.concepts.items():
            if canonical_signature(item["sig"]) == canon:
                if kind == "source":
                    # Re-activate / bind existing functionally identical concept rather than duplicating
                    old_cid = self.active_by_source.get(origin_action)
                    if old_cid and old_cid != existing_cid and old_cid in self.concepts:
                        self.concepts[old_cid]["status"] = "ARCHIVED"
                    item["status"] = "ACTIVE"
                    self.active_by_source[origin_action] = existing_cid
                if item["origin_phase"] != phase or item["origin_action"] != origin_action:
                    self.duplicate_rejections += 1
                return existing_cid, True

        cid = f"C{self.next_cid:03d}"
        self.next_cid += 1
        version = 1
        if kind == "source":
            old_cid = self.active_by_source.get(origin_action)
            if old_cid and old_cid in self.concepts:
                self.concepts[old_cid]["status"] = "ARCHIVED"
                version = self.concepts[old_cid]["version"] + 1
            self.active_by_source[origin_action] = cid
        elif kind == "derived":
            if not self.enable_composition:
                return None, False
            self.derived_cids.append(cid)
            # Keep bounded active derived concepts (at most 2 most recent distinct derived concepts)
            if len(self.derived_cids) > 2:
                evicted = self.derived_cids.pop(0)
                self.concepts[evicted]["status"] = "ARCHIVED"

        dag = encode_dag(vec)
        dag = {"root": dag["root"], "nodes": [list(n) for n in dag["nodes"]]}
        self.concepts[cid] = {
            "cid": cid,
            "version": version,
            "kind": kind,
            "dag": dag,
            "sig": sig,
            "origin_phase": phase,
            "origin_action": origin_action,
            "parents": list(parents),
            "status": "ACTIVE",
            "reused_in": [],
        }
        return cid, False

    def active_concept_cids(self):
        cids = [self.active_by_source[a] for a in sorted(self.active_by_source)]
        if self.enable_composition:
            for dcid in self.derived_cids:
                if dcid not in cids and self.concepts[dcid]["status"] == "ACTIVE":
                    cids.append(dcid)
        return cids

    def archived_source_cids(self):
        active = set(self.active_concept_cids())
        return [cid for cid, item in sorted(self.concepts.items()) if item["kind"] == "source" and cid not in active]

    def register_relation(self, phase, action, grid, mechanism, scope_predicate="FULL", deps=(), evidence=0.0, status="ACTIVE"):
        rid = f"R{self.next_rid:03d}"
        self.next_rid += 1
        self.relations[rid] = {
            "rid": rid,
            "phase": phase,
            "action": action,
            "grid": [round(float(p), 6) for p in grid],
            "mechanism": mechanism,
            "scope_predicate": scope_predicate,
            "deps": list(deps),
            "evidence": round(float(evidence), 4),
            "status": status,
            "reuse_count": 0,
        }
        for cid in deps:
            if cid in self.concepts and rid not in self.concepts[cid]["reused_in"]:
                self.concepts[cid]["reused_in"].append(rid)
        return rid

    def record_scope(self, predicate, phase, action, valid_base, exc_rescue):
        if not self.enable_scope_memory or not predicate or predicate == "FULL":
            return
        for s in self.scopes:
            if s["predicate"] == predicate:
                s["hits"] += 1
                s["last_phase"] = phase
                return
        self.scopes.append({
            "predicate": predicate,
            "first_phase": phase,
            "last_phase": phase,
            "action": action,
            "valid_base": valid_base,
            "exc_rescue": exc_rescue,
            "hits": 1,
        })

    def record_failure(self, rid, phase, action, failed_contexts, mean_ll, exc_predicate_hint=None, subconcepts=()):
        if not self.enable_failure_memory:
            return
        if rid in self.relations and self.relations[rid]["status"] == "ACTIVE":
            self.relations[rid]["status"] = "FAILED_ARCHIVED"
        self.failures.append({
            "rid": rid,
            "failed_phase": phase,
            "action": action,
            "n_failed": len(failed_contexts),
            "failed_contexts": list(failed_contexts[:12]),
            "mean_ll": round(float(mean_ll), 4),
            "exc_predicate_hint": exc_predicate_hint,
            "reusable_subconcepts": list(subconcepts),
        })

    def query_reusable_relations(self, current_phase, current_action):
        """Actively retrieve past relations (both same-action and cross-action) for competing reuse."""
        cands = {}
        for rid, rel in sorted(self.relations.items()):
            if rel["phase"] >= current_phase:
                continue
            if rel["mechanism"] in ("NULL", "UNIFORM_0.5"):
                continue
            cands[rid] = rel
        self.query_log.append({
            "phase": current_phase,
            "action": current_action,
            "op": "query_reusable_relations",
            "returned": len(cands),
        })
        return cands

    def query_failure_hints(self, current_phase, current_action):
        """Runtime query to active failure memory: returns prioritized exception predicates and repeatedly-failed rids."""
        if not self.enable_failure_memory:
            return [], {}
        hint_preds = []
        fail_counts = {}
        for f in self.failures:
            if f["failed_phase"] < current_phase:
                p = f.get("exc_predicate_hint")
                if p and p not in hint_preds:
                    hint_preds.append(p)
                rid = f["rid"]
                fail_counts[rid] = fail_counts.get(rid, 0) + 1
        self.query_log.append({
            "phase": current_phase,
            "action": current_action,
            "op": "query_failure_hints",
            "hint_preds": list(hint_preds),
            "failed_rids": len(fail_counts),
        })
        return hint_preds, fail_counts

    def query_saved_scopes(self, current_phase, current_action):
        """Runtime query to persistent scope memory."""
        if not self.enable_scope_memory:
            return []
        preds = [s["predicate"] for s in self.scopes if s["first_phase"] < current_phase]
        self.query_log.append({
            "phase": current_phase,
            "action": current_action,
            "op": "query_saved_scopes",
            "returned": list(preds),
        })
        return preds

    def mark_relation_reused(self, rid, phase, action):
        if rid in self.relations:
            self.relations[rid]["reuse_count"] += 1
            self.relations[rid]["status"] = "RECALLED"
            self.query_log.append({"phase": phase, "action": action, "op": "mark_reused", "rid": rid})

    def active_duplicate_ratio(self):
        active = [item for item in self.concepts.values() if item["status"] == "ACTIVE"]
        if len(active) <= 1:
            return 0.0
        canons = [canonical_signature(item["sig"]) for item in active]
        dups = len(canons) - len(set(canons))
        return dups / len(canons)

    def storage_bytes(self):
        return {
            "concepts_bytes": json_bytes(self.concepts),
            "relations_bytes": json_bytes(self.relations),
            "scopes_bytes": json_bytes(self.scopes),
            "failures_bytes": json_bytes(self.failures),
            "total_store_bytes": json_bytes({
                "concepts": self.concepts,
                "relations": self.relations,
                "scopes": self.scopes,
                "failures": self.failures,
            }),
        }
