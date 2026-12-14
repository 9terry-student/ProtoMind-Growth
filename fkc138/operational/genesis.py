"""Cold history with pre-action slates and pre-observation measurements."""
from hashlib import sha256
from itertools import islice
from time import process_time

import json
from . import domain, head_read, route_offer, reentry
from .construction import ConstructionBook
from .formation import canonical, checksum, exact


LIMIT=1206

def digest(tree):
    # Prefix-free pre-order bytes: one marker per constructor, decimal leaf
    # terminated by a semicolon. No call to a normalizer or interpreter.
    if tree is None:return None
    stream=bytearray();stack=[tree]
    while stack:
        z=stack.pop()
        if type(z)is int:stream.extend((str(z)+";").encode("ascii"))
        else:
            stream.append(76 if len(z)==1 else 65)
            stack.extend(reversed(z))
    return sha256(stream).hexdigest()

def bounded(tree):
    if tree is None:return False
    n=0;items=[(tree,0)]
    while items:
        u,depth=items.pop();n+=1
        if n>LIMIT:return False
        if type(u)is int:
            if u<0 or u>=depth:return False
        elif len(u)==1:items.append((u[0],depth+1))
        elif len(u)==2:items.extend(((u[1],depth),(u[0],depth)))
        else:return False
    return True


class Genesis(ConstructionBook):
    def __init__(self, seed, anchor):
        exact(type(seed) is int and type(anchor) is str, "invalid cold origin")
        self.mode = "D"
        self.start = 0
        self.prior = canonical(None)
        self.header = dict(mode="D", start=0, seed=seed, anchor=anchor,
                           scheme="cold-sk/1", prior_seal=None)
        self.pages = []
        self.tip = checksum(self.header)
        self.active = self.open_event = None
        self.current, self.previous = {}, {}
        self.review = 0
        self.forms = {}
        self.predict_cpu = self.fit_cpu = 0.
        self.known = set()
        self.through = 0
        self.domain_bytes = self.head_bytes = self.choice_bytes = 0
        self.domain_block = None
        self.pending_pair = None

    def decide(self, c, t, ssig, legal, stk):
        return None

    def begin(self, c, t):
        super().begin(c, t)
        exact(c.cfg.seed == self.header["seed"] and c.cfg.periods == 32
              and c.cfg.horizon == 9 and 1 <= t <= 32
              and self.review == 4 * ((t - 1) // 4), "invalid cold opening")
        self.active.update(turns=[], probes=[], seconds=[], returns=[], debits=[], cut=self.review, actions=list(c.actions))
        if t in (17, 21, 25, 29):
            mark = process_time()
            self.domain_block = domain.fit(c.cfg.seed, self.review, c.app_cache,
                                           lambda i: self.form(c, i), bounded, digest)
            self.domain_bytes += len(canonical(self.domain_block))
            exact(self.domain_bytes <= 4000000, "excess domain evidence")
            self.active["domain"] = self.domain_block
            self.fit_cpu += process_time() - mark

        if t == 25:
            mark = process_time()
            # No route label or future syntax test. This is a per-head
            # learner's own positive support and its observed track record.
            sources = set()
            for packet in self.pages[16:24]:
                for m in json.loads(packet)["decisions"]:
                    z = m["pre"]
                    if ("head" not in z or m["status"] != "ANSWER" or m["kind"] != "DIRECT"
                            or m["answer"] != z["bank"]
                            or z["head"]["readings"]["L"] != ["available",m["returned"],True]):
                        continue
                    case = self.current.get(z["pair"][0]) or {}
                    item = case.get("learner")
                    if item and case.get("status") == "MAINTAIN" and m["row"] in item["support"]:
                        sources.add(m["answer"])
            self.paths = reentry.build(list(c.actions), c.app_cache, sources, self.active["cost"])
            self.fit_cpu += process_time() - mark
        if 26 <= t <= 28:
            exact(list(c.actions) == self.path_menu, "roster action drift")
        if t == 25:
            self.path_menu = list(c.actions)

    def start_episode(self, c, number):
        self.route = None
        # Censor any unanswered prefix; never carry across episodes.
        self.pending_pair = None
        super().start_episode(c, number)
        turns = self.active["turns"]
        turns.append([])
        exact(self.episode == len(turns), "nonconsecutive episode")

    def _charge_ticket(self, ticket):
        self.choice_bytes += len(canonical(ticket))
        exact(self.choice_bytes <= 4000000 and ticket["seal"] == checksum(ticket["data"]),
              "unbounded or unsigned slate")

    def attend(self, c, t, legal, stk, ordinary):
        q = self.active
        period, a = q["period"], q["actions"]
        if 25 <= period <= 28:
            return self.pick(c, t, legal, stk, ordinary)
        if not 17 <= period <= 24:
            return ordinary
        if t == 6 and self.pending_pair is None:
            return ordinary
        exact(self.step == t-1 and len(q["turns"][-1]) == t and self.open_event is None
              and a == list(c.actions) and ordinary in legal, "invalid route phase")
        before, bank = len(c.app_cache), len(c.id_key)
        if t == 6:
            ticket, expected = self.pending_pair
            d = ticket["data"]
            self.pending_pair = None
            u = a[d["chosen"]-1]
            exact(d["ep"] == self.episode and d["period"] == period and d["lot"] in ("W","B")
                  and expected == ticket["seal"] == checksum(d) and q["probes"][-1] is ticket
                  and d["before"] == before and d["bank"] == bank and q["turns"][-1][5] == d["chosen"]
                  and list(stk) == [d["f"], u] and list(legal) == list(range(len(a)+1))
                  and type(d["next"]) is int and d["next"] > 0 and d["next"] in legal,
                  "second route PUSH interrupted")
            target = d[d["lot"]]
            exact(target not in a and c.app_cache.get((u,a[d["next"]-1])) == target
                  and (d["f"],target) not in c.app_cache and target != d["f"], "route drift")
            k = dict(ticket=expected,period=period,ep=self.episode,step=6,f=d["f"],u=u,
                     ordinary=ordinary,chosen=d["next"],before=before,bank=bank)
            bill = dict(data=k,seal=checksum(k))
            self._charge_ticket(bill)
            q["seconds"].append(bill)
            return k["chosen"]
        exact(t == 5 and len(stk) == 1 and self.pending_pair is None
              and list(legal) == list(range(1,len(a)+1)), "invalid first route slot")
        f = stk[0]
        if len(q["probes"]) >= 64 or f < 2 or not (self.current.get(f) or {}).get("learner"):
            return ordinary
        mark = process_time()
        while self.through < bank:
            self.known.add(self.form(c, self.through))
            self.through += 1
        exact(self.through == bank and before == len(self.rows), "stale choice")
        ticket = route_offer.offer(c.cfg.seed, period, self.episode, f, before, bank, self.review,
                                   a, ordinary, c.app_cache, self.current, lambda x:self.form(c,x),
                                   bounded, digest, self.known, q["cost"])
        self.predict_cpu += process_time() - mark
        if ticket is None:
            return ordinary
        self._charge_ticket(ticket)
        q["probes"].append(ticket)
        d = ticket["data"]
        if d["lot"] is not None:
            self.pending_pair = (ticket,ticket["seal"])
        chosen = d["chosen"]
        exact(type(chosen) is int and chosen in legal, "action outside menu")
        return chosen

    def pick(self, c, t, legal, stk, ordinary):
        q = self.active
        period, a = q["period"], q["actions"]
        exact(self.open_event is None and self.step == t - 1 and ordinary in legal and
              len(q["turns"][-1]) == t and a == self.path_menu and self.review == 24,
              "invalid return phase")
        if t == 1:
            exact(self.route is None and len(stk) == 1 and
                  a[q["turns"][-1][0]-1] == stk[0], "prospective stock head")
            h = stk[0]
            if (len(q["returns"]) == 64 or h < 2
                    or not (self.current.get(h) or {}).get("learner")):
                return ordinary
            mark = process_time()
            bank = len(c.id_key)
            while self.through < bank:
                self.known.add(self.form(c, self.through))
                self.through += 1
            exact(self.through == bank and len(c.app_cache) == len(self.rows),"return stale")
            bill = reentry.offer(c.cfg.seed, period, self.episode, h, len(c.app_cache),
                                 bank, ordinary, self.paths, c.app_cache, self.current,
                                 lambda i:self.form(c,i), bounded, digest, self.known, q["cost"])
            self.predict_cpu += process_time() - mark
            if bill is None:
                return ordinary
            self._charge_ticket(bill)
            q["returns"].append(bill)
            if bill["data"]["lot"] in ("R","B"):
                self.route = (bill, bill["seal"])
        if self.route is None:
            return ordinary
        ticket, seal = self.route
        d = ticket["data"]
        route = d["word"]+[0]
        exact(ticket is q["returns"][-1] and seal == ticket["seal"] == checksum(d)
              and d["ep"] == self.episode and d["period"] == period
              and d["lot"] in ("R","B") and q["turns"][-1][1:] == route[:t-1]
              and d["bank"] == len(c.id_key) and d["before"] == len(c.app_cache)
              and t <= len(route) and route[t-1] in legal, "invalid or illegal return path")
        chosen = route[t-1]
        if t == len(route):
            exact(list(stk) == [d["h"], d["target"]] and tuple(stk) not in c.app_cache,
                  "planned call no longer eligible")
            self.route = None
        elif chosen == 0:
            exact(len(stk) >= 3 and c.app_cache.get((stk[-2],stk[-1])) is not None,
                  "unconfirmed intermediate")
        z = dict(ticket=seal, ep=self.episode, step=t, ordinary=ordinary, chosen=chosen)
        debit = dict(data=z,seal=checksum(z))
        self._charge_ticket(debit)
        q["debits"].append(debit)
        return chosen

    def observed_choice(self, t, act):
        super().observed_choice(t, act)
        exact(type(act) is int and 0 <= act <= len(self.active["actions"]),
              "invalid stock action")
        self.active["turns"][-1].append(act)

    def open(self, c, t, rem, stk, fi, ai, nt):
        exact(self.step == t and self.choice == 0 and self.open_event is None,
              "unselected application")
        if (fi, ai) in c.app_cache:
            return
        mark = process_time()
        exact(len(self.rows) == len(c.app_cache), "unindexed root")
        bank = len(c.id_key)
        pre = dict(ep=self.episode, step=t, pair=[fi, ai], g=stk[-1] if stk else None,
                   before=len(self.rows), bank=bank, review=self.review)
        if 17 <= self.active["period"] <= 32:
            # Prior bank only. Neither forecast becomes a measured example.
            while self.through < bank:
                self.known.add(self.form(c, self.through))
                self.through += 1
            exact(self.through == bank, "bank shrank")

            def read(i):
                return self.form(c, i)

            cost = self.active["cost"]
            note = domain.commit(self.domain_block, fi, ai, self.current,
                                 read, bounded, digest, cost)
            if note is not None:
                self.domain_bytes += len(canonical(note))
                exact(self.domain_bytes <= 4000000, "excess response commitments")
                pre["domain"] = note
            local = head_read.commit(self.domain_block, fi, ai, self.current, self.previous,
                                     read, bounded, digest, self.known, cost)
            exact((local is not None)==(fi>=2 and fi!=ai), "bad head eligibility")
            if local is not None:
                self.head_bytes += len(canonical(local))
                exact(self.head_bytes <= 4000000, "excess head commitments")
                pre["head"] = local

        event = dict(pre=pre, seal=checksum(pre))
        self.active["decisions"].append(event)
        self.open_event = event, {}
        self.predict_cpu += process_time() - mark

    def bridge(self, c, nt, rw, trace, index, tools, equations):
        exact(self.open_event is not None and trace, "unwitnessed rewrite")
        event, _ = self.open_event
        exact("bridge" not in event, "duplicate rewrite")
        refs = []
        for part in trace:
            ix = part["law_idx"]
            exact(0 <= ix < len(equations), "invalid law reference")
            refs.append([ix, equations[ix]])
        event["bridge"] = dict(snapshot_index=index, refs=refs)

    def close(self, c, y, ok, kind):
        if self.open_event is None:
            return
        mark = process_time()
        event, _ = self.open_event
        self.open_event = None
        pre = event["pre"]
        delta = len(c.app_cache) - pre["before"]
        exact(delta >= 0 and checksum(pre) == event["seal"], "pre-observation drift")
        # Index all new rows in physical order, even on a stopped rewrite.
        for pair in reversed(list(islice(reversed(c.app_cache), delta))):
            self.remember(len(self.rows), *pair, c.app_cache[pair])
        pair = tuple(pre["pair"])
        if ok:
            exact(pair in c.app_cache and c.app_cache[pair] == y, "missing original root")
        status = "STOP" if not ok else "NONE" if y is None else "ANSWER"
        event.update(status=status, after=len(self.rows), bank_after=len(c.id_key), row=self.rows.get(pair),
                     answer=y, kind=kind, returned=digest(self.form(c, y)) if status == "ANSWER" else None)
        self.predict_cpu += process_time() - mark
