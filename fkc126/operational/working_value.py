"""A one-episode address for the last correctly anticipated new answer.

A/C assemble a callable from stock recipes; U recalls directly at step zero.
The caller owns the physical stack, the charge and subsequent choices.
"""
from hashlib import sha256

from . import forward, intent, retrieval
from .formation import canonical, checksum, exact


LIMIT = 8192
LOTS = ("A", "C", "N", "U")


class Carry:
    def __init__(self, c, book, bounded, digest):
        page = book.active
        exact("carry" not in page, "duplicate carry index")
        page["carry"] = []
        self.period = page["period"]
        self.bounded = bounded
        self.digest = digest
        self.pending = None
        self._opening = None
        self.through = len(c.app_cache)
        self.bank = len(c.id_key)
        self.paths, effort = retrieval.witnesses(c.actions, c.app_cache)
        cost = page["cost"]
        cost.update({"carry_" + k: v for k, v in effort.items()})
        cost["carry_paths"] += len(self.paths)
        # Index only static eligibility. The exclusions for the source head,
        # argument and measured roots come AFTER the deterministic head cap.
        heads = []
        for f, case in book.current.items():
            cost["carry_models"] += 1
            if f < 2:
                cost["carry_primitive"] += 1
            elif not forward.built(case.get("learner")):
                cost["carry_unbuilt"] += 1
            elif f not in self.paths:
                cost["carry_unreachable"] += 1
            else:
                exact(f < self.bank and len(self.paths[f]) in (1, 3, 5, 7),
                      "invalid carry head")
                heads.append(f)
        self.heads = sorted(heads)[:LIMIT]
        cost["carry_heads"] += len(heads)
        cost["carry_over_limit"] += len(heads) - len(self.heads)
        for key in ("offered", "examined", "valid", "unseen", "matched", "reads",
                    "calls", "weight", "steps"):
            cost["carry_" + key] += 0

    def _source(self, c, book):
        page = book.active
        prev = book.episode - 1
        if prev < 1:
            return None
        for event in reversed(page["decisions"]):
            page["cost"]["carry_source_visits"] += 1
            pre = event["pre"]
            if pre["ep"] < prev:
                break
            exact(pre["ep"] == prev, "carry request after episode start")
            if event["status"] != "ANSWER" or event["kind"] != "DIRECT":
                continue
            f, x = pre["pair"]
            y = event["answer"]
            a = pre["assembly"]
            if (y != pre["bank"] or f < 2 or f == x or not a or len(a) != 4
                    or a[0] != "available" or a[1] != event["returned"]
                    or a[2] is not True or type(a[3]) is not bool):
                continue
            row = event["row"]
            exact(type(y) is int and self.bank <= y < len(c.id_key)
                  and self.through <= row < len(c.app_cache)
                  and book.rows[f, x] == row and c.app_cache[f, x] == y
                  and checksum(pre) == event["seal"], "bad carry receipt")
            value = book.form(c, y)
            exact(value in book.known and self.digest(value) == event["returned"],
                  "unindexed carry result")
            return [prev, pre["step"], row, event["seal"], f, y], value
        return None

    def _option(self, book, value, entry):
        f, _, forecast, novel, _ = entry
        case = book.current[f]
        compare = {}
        for name in ("single", "early", "rival"):
            state, result = forward.project(case.get(name), value, self.bounded,
                                            book.active["cost"], "carry_" + name)
            compare[name] = [state, self.digest(result)]
        return dict(f=f, route=[edge[:] for edge in self.paths[f]],
                    forecast=forecast, candidate=novel,
                    program=forward.identity(case["learner"]), compare=compare)

    def compete(self, c, book, legal, ordinary):
        page = book.active
        ep = book.episode
        exact(self.pending is None and page["period"] == self.period
              and (not page["carry"] or page["carry"][-1]["pre"]["episode"] < ep)
              and ordinary > 0 and ordinary in legal, "invalid carry start")
        source = self._source(c, book)
        if source is None:
            return None
        receipt, value = source
        first, y = receipt[-2:]
        cost = page["cost"]
        cost["carry_offered"] += 1
        stream = sha256()
        groups = {1: [], 3: [], 5: [], 7: []}
        valid = []
        unseen = 0
        for f in self.heads:
            if f == first:
                cost["carry_original"] += 1
                continue
            if f == y:
                cost["carry_self"] += 1
                continue
            if (f, y) in c.app_cache:
                cost["carry_observed"] += 1
                continue
            program = book.current[f]["learner"]
            state, result = forward.project(program, value, self.bounded, cost, "carry")
            if state != "available":
                cost["carry_" + state] += 1
                continue
            width = len(self.paths[f])
            forecast = self.digest(result)
            novel = result not in book.known
            unseen += int(novel)
            stream.update(canonical([f, width, forecast, novel]) + b"\n")
            group = groups[width]
            entry = (f, width, forecast, novel, len(group))
            valid.append(entry)
            group.append(entry)

        # Preserve global f order across widths. A peer need not be novel.
        pool = [r for r in valid if r[3] and len(groups[r[1]]) > 1]
        cost["carry_examined"] += len(self.heads)
        cost["carry_valid"] += len(valid)
        cost["carry_unseen"] += unseen
        cost["carry_pool"] += len(pool)
        pre = dict(episode=ep, source=receipt, before=len(c.app_cache),
                   bank=len(c.id_key), paid=intent.paid(c), ordinary=ordinary,
                   examined=len(self.heads), valid=len(valid), unseen=unseen,
                   pool=len(pool), stream=stream.hexdigest(), lot=None)
        if pool:
            coords = (c.cfg.seed, self.period, ep)
            rank = intent.code("carry_focal", *coords) % len(pool)
            focal = pool[rank]
            width = focal[1]
            group = groups[width]
            peer_rank = intent.code("carry_peer", *coords) % (len(group) - 1)
            peer = group[peer_rank + int(peer_rank >= focal[4])]
            lot = LOTS[intent.code("carry_assignment", *coords) % len(LOTS)]
            pre.update(lot=lot, width=width, focal_rank=rank, peer_size=len(group),
                       peer_rank=peer_rank, A=self._option(book, value, focal),
                       C=self._option(book, value, peer))
            cost["carry_matched"] += 1
            cost["carry_selected_" + lot] += 1
        ticket = dict(pre=pre, seal=checksum(pre))
        if pre["lot"] in ("U", "N"):
            ticket["bottom"] = None
        page["carry"].append(ticket)
        if pre["lot"] in (None, "N"):
            return None
        if pre["lot"] == "U":
            # Bind this one read to the original issue without another
            # search of the previous episode or an extra ledger field.
            self._opening = (ticket, ticket["seal"], tuple(receipt))
            self.pending = (ticket, [], None, 0)
            return -1
        # Ticket, expected stack, next decision (None while awaiting read), hits.
        self.pending = (ticket, [], 0, 0)
        return self.step(c, book, 0, legal, [])

    def _check(self, c, book):
        exact(self.pending is not None, "no pending carry")
        ticket = self.pending[0]
        pre = ticket["pre"]
        exact(book.active["period"] == self.period and pre["episode"] == book.episode
              and book.active["carry"][-1] is ticket and checksum(pre) == ticket["seal"]
              and len(c.id_key) == pre["bank"] and len(c.app_cache) == pre["before"],
              "changed carry evidence")
        return pre

    def step(self, c, book, t, legal, stack):
        pre = self._check(c, book)
        ticket, expected, due, hits = self.pending
        option = pre[pre["lot"]]
        f, y = option["f"], pre["source"][-1]
        route, width = option["route"], pre["width"]
        e, th, h, s = pre["paid"]
        paid = intent.paid(c)
        exact(t == due and stack == expected and len(route) == width
              and route == self.paths[f] and paid == [e, th, h + hits, s + t],
              "carry prefix or cost drift")
        if t == width + 1:
            exact(stack == [f, y] and 0 in legal and (f, y) not in c.app_cache
                  and hits == (width - 1) // 2, "wrong carry arrival")
            ticket["arrival"] = dict(root=[f, y], step=t, legal=len(legal), paid=paid)
            self.pending = None
            return None
        if t == width:
            exact(stack == [f] and hits == (width - 1) // 2 and legal[-1] > 0,
                  "illegal working-value push")
            self.pending = (ticket, expected, None, hits)
            return -1

        op, v, row = route[t]
        exact(op >= 0 and op in legal and 0 <= v < self.bank,
              "illegal carry instruction")
        if op:
            exact(row is None and c.actions[op - 1] == v, "changed stock action")
            after = expected + [v]
        else:
            exact(len(expected) >= 2 and type(row) is int and 0 <= row < self.through,
                  "unwitnessed carry application")
            pair = tuple(expected[-2:])
            exact(book.rows[pair] == row and c.app_cache[pair] == v,
                  "changed carry witness")
            after = expected[:-2] + [v]
            hits += 1
        self.pending = (ticket, after, t + 1, hits)
        book.active["cost"]["carry_steps"] += 1
        return op

    def read(self, c, book, t):
        pre = self._check(c, book)
        ticket, expected, due, hits = self.pending
        y = pre["source"][-1]
        if pre["lot"] == "U":
            e, th, h, s = pre["paid"]
            exact(self._opening is not None and self._opening[0] is ticket
                  and self._opening[1] == ticket["seal"] and self._opening[2] == tuple(pre["source"])
                  and ticket["bottom"] is None and due is None and expected == []
                  and type(hits) is int and hits == 0 and type(t) is int and t == 0
                  and type(y) is int and self.bank <= y < pre["bank"]
                  and intent.paid(c) == [e, th, h, s + 1], "invalid opening carry read")
            self.pending = self._opening = None
        else:
            exact(self._opening is None and pre["lot"] in ("A", "C")
                  and due is None and t == pre["width"] and type(y) is int
                  and expected == [pre[pre["lot"]]["f"]], "misplaced carry read")
            self.pending = (ticket, expected + [y], t + 1, hits)
        book.active["cost"]["carry_reads"] += 1
        book.active["cost"]["carry_steps"] += 1
        return y
