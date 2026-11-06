"""v0.3 proposal ordering with the complete eligible search recorded."""

import numpy as np

from track_b_origin.environment import ACTIONS
from track_b_origin.representation import key
from track_b_v02.evidence import Lifecycle, Proposal


class TracedDiscovery(Lifecycle):
    def _propose(self, model, bank, fit, cycle, choose_validation):
        self.search = []
        if self.structure in ("noncell", "no_generation", "capacity"):
            return None
        self.reviews += 1
        x, a, y = fit.arrays()
        keys = key(x)
        base = model.predict(x, a)[0]
        old = None
        if self.structure.startswith("fixed"):
            # Six slots; the sixth is a second region for action 0.
            slot = (cycle-1) % self.gate.max_live + 1
            action = (slot-1) % ACTIONS
            eligible = np.flatnonzero(a == action)
            if len(eligible) < 8:
                return None
            if slot not in self.fixed_geometry:
                center = keys[eligible].mean(axis=0) if self.structure == "fixed_slots" else np.zeros(keys.shape[1])
                if slot == 6 and self.structure == "fixed_geometry":
                    center[0] = 0.8
                radius = (max(0.4, 1.5*float(np.quantile(np.linalg.norm(keys[eligible]-center, axis=1), .8)))
                          if self.structure == "fixed_slots" else 2.0)
                self.fixed_geometry[slot] = (center, radius)
            center, radius = self.fixed_geometry[slot]
            take = eligible[np.argsort(np.linalg.norm(keys[eligible]-center, axis=1), kind="stable")[:self.gate.neighbors]]
            self.search_rows += len(eligible)
            old = bank.live.get(slot)
            revision = max((r for i, r in bank.snapshots if i == slot), default=0)+1
            identity, anchor, priority, trigger = slot, take[0], 0., self.structure
            self.search = [dict(anchor=fit.ids[anchor], score=0., rank=1, selected=True,
                                action=int(action), fit_ids=[fit.ids[i] for i in take])]
        else:
            corrected = bank.route(x, a, base)[0]
            residual = y-corrected
            proposals = []
            revisiting = bank.live and (cycle % 3 == 0 or len(bank.live) >= self.gate.max_live)
            if revisiting:
                for incumbent in bank.live.values():
                    take = np.flatnonzero(incumbent.score(keys, a) > 0.)[-self.gate.neighbors:]
                    self.search_rows += len(a)
                    if len(take) >= 8 and sum(fit.ids[i] not in incumbent.evidence for i in take) >= 4:
                        priority = float((residual[take]**2).mean())
                        proposals.append((priority, take[-1], take, incumbent.center, incumbent.radius, incumbent))
            if len(bank.live) < self.gate.max_live:
                for anchor in range(max(0, len(a)-128), len(a), 4):
                    eligible = np.flatnonzero(a == a[anchor])
                    if len(eligible) < 8:
                        continue
                    distance = np.linalg.norm(keys[eligible]-keys[anchor], axis=1)
                    self.search_rows += len(eligible)
                    nearest = np.argsort(distance, kind="stable")[:self.gate.neighbors]
                    take = eligible[nearest]
                    signal = float((residual[take].mean(axis=0)**2).mean())
                    if signal < self.gate.min_signal:
                        continue
                    radius = max(0.25, 1.35*float(distance[nearest[-1]]))
                    priority = signal
                    if choose_validation:
                        # Prefer a falsifiable hypothesis with broader support on self observations.
                        coverage = np.mean(np.linalg.norm(keys-keys[anchor], axis=1) < radius)
                        priority *= float(coverage)**.5
                    proposals.append((priority, anchor, take, keys[anchor], radius, None))
            if not proposals:
                return None
            ranked = sorted(proposals, key=lambda row: (row[-1] is None, -row[0]))
            self.search = [dict(anchor=fit.ids[row[1]], score=row[0], rank=i+1, selected=i==0,
                                action=int(a[row[1]]), parent=(row[-1].identity, row[-1].revision)
                                if row[-1] is not None else None,
                                fit_ids=[fit.ids[j] for j in row[2]]) for i, row in enumerate(ranked)]
            priority, anchor, take, center, radius, old = ranked[0]
            action = a[anchor] if old is None else old.action
            identity = bank.next_id if old is None else old.identity
            revision = 1 if old is None else max(r for i, r in bank.snapshots if i == identity)+1
            if old is None:
                bank.next_id += 1
            trigger = "revision" if old is not None else "residual"
        retained = [cell for cell in bank.live.values() if cell is not old]
        residual = y-bank.route(x, a, base, cells=retained)[0]
        candidate = self._fit(identity, revision, action, center, radius, keys[take], residual[take],
                              [fit.ids[i] for i in take])
        return Proposal(candidate, old, trigger, fit.ids[anchor], priority)

