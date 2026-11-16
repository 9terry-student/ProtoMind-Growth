"""One-time, reviewable repairs to the recovered source; not an experiment entrypoint."""
from pathlib import Path
root = Path(__file__).resolve().parents[1]
p = root / 'track_b_v101/learner.py'
s = p.read_text(encoding='utf-8')
assert 'from .fitting import fit_hinge' not in s, 'already applied; restore recovery source before migration'
s = s.replace("HINGE_CONDITIONS = ('growth', 'no_preserve', 'no_learned_hinge', 'no_chain_rollout', 'no_plan_use')", "HINGE_CONDITIONS = ('growth', 'all_pairs', 'no_gate', 'no_preserve', 'no_learned_hinge', 'no_chain_rollout', 'no_plan_use', 'no_relations')")
s = s.replace("if condition == 'no_relations':", "if condition in V101_CONDITIONS:")
s = s.replace("        self.plan_delta = np.zeros(6, dtype=np.float32)\n\n    def prepare", "        self.node_fit_rows = 0\n        self.relation_fit_rows = 0\n        self.plan_delta = np.zeros(6, dtype=np.float32)\n\n    def prepare", 1)
s = s.replace("        target_action = np.asarray([self.map.get(int(t), int(v)) for t, v in zip(target, a)])\n        prior = np.asarray([self.map.get(int(s), -1) for s in source])", "        target_action = np.asarray(a) if self.v101_mode else np.asarray([self.map.get(int(t), int(v)) for t, v in zip(target, a)])\n        if self.v101_mode:\n            prior = np.where(np.sum(x[:, 18:23], axis=1) > 0, np.argmax(x[:, 18:23], axis=1), -1)\n        else:\n            prior = np.asarray([self.map.get(int(s), -1) for s in source])")
start=s.index('    @staticmethod\n    def _fit_hinge_1d')
end=s.index('    def _compile_node_lut', start)
s=s[:start]+'''    @staticmethod
    def _fit_hinge_1d(u, y_tilde, noise_sd, allow_shift=True):
        from .fitting import fit_hinge
        return fit_hinge(u, y_tilde, noise_sd, allow_shift)

    def _fit_slot_sparse_v101(self, ep_list, s, bank_x, bank_r, noise_std):
        from .fitting import fit_relation
        if not ep_list:
            return None, 0., 0., None
        x = np.concatenate([e[0][e[3][:, s] > 0] for e in ep_list])
        y = np.concatenate([self._clean_ep_residual(e, bank_x, bank_r)[e[3][:, s] > 0] for e in ep_list])
        self.relation_fit_rows += len(x)
        if self.condition == 'no_cond_fit':
            # Same observations and gate, but an unconditional pair-wise mean.
            if len(x) < 12:
                return None, 0., 0., None
            w = np.zeros((19, 6), np.float32)
            w[0] = y.mean(axis=0)
            return w, float(np.mean(y*y)), float(np.mean((y-w[0])**2)), None
        spec = fit_relation(x[:, :6], y, noise_std, self.condition != 'no_learned_hinge')
        if spec is None:
            return None, 0., 0., None
        w = self._make_hinge_block(spec['k'], spec['d'], spec['s_dir'], spec['th'], spec['c'])
        return w, float(np.mean(y*y)), float(np.mean((y-self._eval_block(x, w))**2)), spec

    def grow_v101(self):
        # Fit-only nuisance estimation. Held episodes never select axes, thresholds,
        # slopes or node coefficients. Validation tests exactly one fitted candidate.
        if len(self.fit) < 6 or len(self.hold) < 3:
            return
        began = perf_counter()
        fit = self.fit[-12:] if self.condition == 'no_preserve' else self.fit
        hold = self.hold[-4:] if self.condition == 'no_preserve' else self.hold
        bx, br = self._build_node_bank(fit, set(self.discovered))
        self.node_fit_rows += sum(len(e[1]) for e in fit)
        base_gamma, base_driver = self.gamma.copy(), self.driver_axis.copy()
        base_outcome = self.use_outcome_node
        if not base_outcome:
            return
        if self.condition != 'no_relations':
            for slot in range(5, 30):
                src, tgt = divmod(slot-5, 5)
                if src == tgt:
                    continue
                fe = [e for e in fit if np.any(e[3][:, slot])]
                he = [e for e in hold if np.any(e[3][:, slot])]
                nf = sum(int((e[3][:, slot] > 0).sum()) for e in fe)
                nh = sum(int((e[3][:, slot] > 0).sum()) for e in he)
                if nf < 12 or nh < 8 or len(fe) < 3 or len(he) < 3:
                    continue
                # Candidate exclusion prevents its own residual entering its node bank.
                cbx, cbr = self._build_node_bank(fit, set(self.discovered) | {slot})
                self.node_fit_rows += sum(len(e[1]) for e in fit)
                noise = np.full(6, .04)
                w, before, after, spec = self._fit_slot_sparse_v101(fe, slot, cbx, cbr, noise)
                event = dict(at=len(self.curves), slot=slot, fit_ids=[e[4] for e in fe],
                             hold_ids=[e[4] for e in he], fit_rows=nf, hold_rows=nh,
                             approved=False, before=before, after=after, spec=spec)
                if w is not None:
                    hx = np.concatenate([e[0][e[3][:, slot] > 0] for e in he])
                    hy = np.concatenate([self._clean_ep_residual(e, cbx, cbr)[e[3][:, slot] > 0] for e in he])
                    hp = self._eval_block(hx, w)
                    hb, ha = float(np.mean(hy**2)), float(np.mean((hy-hp)**2))
                    # A fit/hold gate plus identifiable active and inactive branches.
                    support = True
                    if spec is not None:
                        u = spec['s_dir'] * hx[:, spec['k']]
                        active = u > spec['th'] + .05
                        inactive = u < spec['th'] - .03
                        support = bool(active.sum() >= 3 and inactive.sum() >= 2 and np.ptp(u[active]) >= .15)
                    per_ep_gain = []
                    for e in he:
                        m = e[3][:, slot] > 0
                        ey = self._clean_ep_residual(e, cbx, cbr)[m]
                        ep = self._eval_block(e[0][m], w)
                        per_ep_gain.append(float(np.sum(ey**2)-np.sum((ey-ep)**2)))
                    approved = support and hb-ha > max(.001, .70*hb) and sum(g > 0 for g in per_ep_gain) >= 3
                    if self.condition == 'no_gate':
                        approved = True
                    event.update(hold_before=hb, hold_after=ha, hold_support=support, approved=bool(approved))
                    self.gate_rows += nh
                    if approved:
                        if slot not in self.discovered:
                            self.discovered[slot] = len(self.curves)
                            if str(slot) not in self.net.blocks:
                                self.net.add(slot)
                                self.sgd_head.add(slot)
                                self.optimizer.add_param_group({'params':[self.sgd_head.blocks[str(slot)]]})
                        if spec is not None:
                            self.discovered_specs[slot] = dict(spec)
                        with torch.no_grad():
                            self.net.blocks[str(slot)].copy_(torch.as_tensor(w))
                        self.slot_gate[slot] = 1.
                self.events.append(event)
                self.gamma, self.driver_axis = base_gamma.copy(), base_driver.copy()
                self.use_outcome_node = base_outcome
        self.node_bank_x, self.node_bank_r = self._build_node_bank(fit, set(self.discovered))
        self.node_lut = self._compile_node_lut(self.node_bank_x, self.node_bank_r)
        # Memory ablation physically discards observations and prediction caches.
        if self.condition == 'no_preserve':
            self.fit, self.hold = self.fit[-12:], self.hold[-4:]
            kept = {e[4] for e in self.fit + self.hold}
            self.ep_base = {k:v for k,v in self.ep_base.items() if k in kept}
            for slot in list(self.discovered):
                if not any(e.get('slot') == slot and e.get('approved') for e in self.events[-20:]):
                    with torch.no_grad():
                        self.net.blocks[str(slot)].zero_()
        self.train_seconds += perf_counter()-began

''' + s[end:]
# All-pairs is the identical estimator and approval gate, only capacity is allocated early.
# no_chain explicitly freezes the state used by relational terms during planning.
s=s.replace("        f_t = torch.as_tensor(features(x), dtype=torch.float32)", "        relation_x = x.copy()\n        if planning and self.condition == 'no_chain_rollout':\n            relation_x[:, :6] = getattr(self, 'planning_anchor', x[0, :6])\n        f_t = torch.as_tensor(features(relation_x), dtype=torch.float32)", 1)
s=s.replace("            gate_rows=self.gate_rows,", "            gate_rows=self.gate_rows,\n            node_fit_rows=self.node_fit_rows, relation_fit_rows=self.relation_fit_rows,\n            auxiliary_parameters=0 if self.sgd_head is None else sum(p.numel() for p in self.sgd_head.parameters()),\n            node_lut_scalars=int(self.node_lut.size), node_bank_scalars=sum(v.size for v in self.node_bank_x.values())+sum(v.size for v in self.node_bank_r.values()),")
p.write_text(s, encoding='utf-8')
p=root/'track_b_v101/planner.py'
s=p.read_text().replace("    seq = np.asarray", "    learner.planning_anchor = history[:6].copy()\n    seq = np.asarray", 1)
p.write_text(s, encoding='utf-8')
