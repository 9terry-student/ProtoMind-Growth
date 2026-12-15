"""Cold history with pre-action slates and pre-observation measurements."""
from hashlib import sha256
from itertools import islice
from time import process_time

import json
from collections import Counter
from . import evidence_masks
from . import domain, head_read, reentry, h7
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


def appointments(prior,practice,cost):
    exact(21<=prior["period"]<=24, "unexpected practice window")
    pending = {}
    for ticket in prior["returns"]:
        d = ticket["data"]
        exact(ticket["seal"] == checksum(d) and d["period"]==prior["period"],
              "invalid exposure")
        cost["return_indexed"] += 1
        if d["target"] is None:
            continue
        k = len(d["word"])
        point = (d["ep"], k+1)
        first = next(row for row in d["tests"] if row[3])
        exact(k in practice and point not in pending and first[0]==d["target"],
              "invalid appointment")
        cost["return_appointments"] += 1
        practice[k][0] += 1
        pending[point] = (k,[first[0],d["y"]],d["bank"],first[2])
    return pending


def accept(pending,m,practice,successes,cost):
    z = m["pre"]
    ap = pending.get((z["ep"], z["step"]))
    if ap and ap[1:]==(z["pair"],m["answer"],m["returned"]):
        k = ap[0]
        cost["return_supported"] += 1
        practice[k][1] += 1
        successes[m["answer"]] = k


def freeze(practice,successes,paths,cost):
    for answer, k in successes.items():
        if answer in paths:
            cost["return_visible"] += 1
            practice[k][2] += 1
    stats = {k:tuple(v) for k,v in practice.items()}
    exact(tuple(sum(x) for x in zip(*practice.values())) ==
          tuple(cost["return_"+key] for key in ("appointments","supported","visible"))
          and cost["return_appointments"] <= cost["return_indexed"] <= 256,
          "invalid practice counts")
    return stats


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
        self.passive = {}
        self.through = 0
        self.domain_bytes = self.head_bytes = self.choice_bytes = 0
        self.domain_block = None

    @staticmethod
    def _mask_charge(cost, key, values):
        for k,n in values.items():
            exact(type(n) is int and n>=0, "invalid shadow expense")
            cost["mask_"+key+"_"+k] += n

    def _enrol(self, c, candidates):
        # Prior commitments only. Neither shadow receives the omitted
        # record, the other mask or the live program's fitted condition.
        b,seed=self.review,c.cfg.seed
        cost=self.active["cost"]
        rows={}
        eligible=[]
        for h in sorted(self.challenged):
            live=self.current[h]["learner"]
            strata=candidates[h]
            options=[]
            for bit in (False,True):
                if strata.get(("error",bit)) and strata.get(("good",bit)):
                    options.append((checksum(["stratum145",seed,b,h,bit]),bit))
            if not options:continue
            _,bit=min(options)
            def pick(role):
                return min(strata[role,bit],key=lambda r:(checksum(["row145",seed,b,h,role,r]),r))
            bad,good=pick("error"),pick("good")
            exact(bad in live["adverse"] and good in live["positive"] and
                  bad in self.current[h]["incumbent_objections"], "unwitnessed challenge")
            size=sum(len(live[k]) for k in ("positive","adverse","undefined"))
            if 2 <= size <= 256:
                eligible.append((checksum(["panel145",seed,b,h]),h,bad,good,bit))
        roster=sorted(x[1:] for x in sorted(eligible)[:4])
        self.passive={}
        blocks=[]
        cost["witness_heads"]+=len(self.challenged)
        cost["witness_eligible"]+=len(eligible)
        rows={h:[] for h,_,_,_ in roster}
        if rows:
            cost["witness_scan"]+=len(c.app_cache)
            for i,((h,x),y) in enumerate(c.app_cache.items()):
                if h in rows and y is not None:rows[h].append((i,x,y))
        for h,error,good,bit in roster:
            live=self.current[h]["learner"]
            label={i:v for k,v in (("positive","+"),("adverse","-"),("undefined","?")) for i in live[k]}
            raw=rows[h]
            exact(len(raw)==len(label) and all(i in label for i,_,_ in raw), "missing shadow observation")
            views=[]
            for key,omit in (("A",good),("B",error)):
                batch=[[i,x,y,label[i]] for i,x,y in raw if i!=omit]
                exact(len(batch)+1==len(raw), "bad omission")
                bill=Counter()
                views.append(evidence_masks.train(batch,lambda i:self.form(c,i),bill))
                self._mask_charge(cost,key,bill)
            self.passive[h]=views
            blocks.append([h,error,good,bit,*views])
        data=dict(cut=b,seed=seed,models=blocks)
        note=dict(data=data,seal=checksum(data))
        exact(len(canonical(note))<=8192, "excess witness")
        self._charge_ticket(note)
        self.active["witness"]=note

    def _commit_masks(self,h,tree,cost):
        votes=[]
        for side,view in zip("AB",self.passive[h],strict=True):
            debit=Counter()
            value=evidence_masks.decision(view,tree,debit)
            exact(type(value) is int and -1<=value<=1,"invalid omission decision")
            self._mask_charge(cost,side,debit)
            votes.append(value+1)
        return 3*votes[0]+votes[1]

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

        if t in (21, 25, 29):
            mark = process_time()
            # No route label or future syntax test. This is a per-head
            # learner's own positive support and its observed track record.
            sources = set()
            # An empirical table uses measured actions only, never the evaluator's credit flag.
            self.stats = {}
            practice = {k:[0,0,0] for k in (3,5,7)}
            successes = {}
            cost = self.active["cost"]
            self.challenged = set()
            candidates = {}
            for packet in self.pages[t-5:t-1]:
                prior = json.loads(packet)
                if t == 25:
                    pending = appointments(prior,practice,cost)
                for m in prior["decisions"]:
                    self.active["cost"]["return_history"] += 1
                    z = m["pre"]
                    if "head" not in z or m["status"] != "ANSWER" or m["kind"] != "DIRECT":
                        continue
                    h,x = z["pair"]
                    reading = h7.restore(z["head"])["readings"]["L"]
                    case = self.current.get(h) or {}
                    item = case.get("learner")
                    if h != x and reading[0] == "available" and reading[1] == m["returned"]:
                        candidates.setdefault(h,{}).setdefault(("good",reading[2]),[]).append(m["row"])
                    if h != x and reading[0] == "available" and reading[1] != m["returned"]:
                        old = (self.previous.get(h) or {}).get("learner")
                        if (item and old and case.get("status") == "REVISE"
                                and item["code"] == old["code"] and item["n"] == old["n"]
                                and item.get("guard") != old.get("guard")
                                and m["row"] in case["incumbent_objections"]):
                            self.challenged.add(h)
                            candidates.setdefault(h,{}).setdefault(("error",reading[2]),[]).append(m["row"])
                    if m["answer"] != z["bank"] or reading != ["available",m["returned"],True]:
                        continue
                    if item and case.get("status") == "MAINTAIN" and m["row"] in item["support"]:
                        exact(m["answer"] not in sources and 2<=h<m["answer"],"duplicate source")
                        sources.add(m["answer"])
                        if t == 25:
                            accept(pending,m,practice,successes,cost)
            self._enrol(c,candidates)
            self.paths = reentry.build(list(c.actions), c.app_cache, sources, self.active["cost"])
            if t == 25:
                self.stats = freeze(practice,successes,self.paths,cost)
            self.fit_cpu += process_time() - mark
        if t >= 21 and t not in (21,25,29):
            exact(list(c.actions) == self.path_menu, "roster action drift")
        if t in (21,25,29):
            self.path_menu = list(c.actions)

    def start_episode(self, c, number):
        self.route = None
        # Censor any unanswered prefix; never carry across episodes.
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
        exact(self.open_event is None and self.step == t - 1 and ordinary in legal and
              len(q["turns"][-1]) == t and a == self.path_menu and 21 <= period <= 32
              and self.review == (period-1)//4*4,
              "invalid return phase")
        if t == 0:
            exact(self.route is None and not stk and 1 <= ordinary <= len(a), "first ordinary push")
            if len(q["returns"]) == 64:
                return ordinary
            mark = process_time()
            bank = len(c.id_key)
            while self.through < bank:
                self.known.add(self.form(c, self.through))
                self.through += 1
            exact(self.through == bank and len(c.app_cache) == len(self.rows),"return stale")
            bill = reentry.offer(c.cfg.seed, period, self.episode, a, len(c.app_cache),
                                 bank, ordinary, self.paths, c.app_cache, self.current,
                                 self.previous, self.challenged,
                                 lambda i:self.form(c,i), bounded, digest, self.known, q["cost"], self.stats)
            self.predict_cpu += process_time() - mark
            if bill is None:
                return ordinary
            if 25 <= period <= 28:
                d = bill["data"]
                heads = [row[0] for row in d["tests"]]
                exact(len(heads)==8 and heads[:4]==heads[4:] and len(d["look"])==8,
                      "pair alignment")
                exact(len(set(heads))==4, "inconsistent layout")
                if d["lot"] is not None:
                    i,j,n,u,v,m,r,w,e,b,flag,policy=d["cue"]
                    exact(0<=i<4 and j==4+i and heads[i]==d["target"]==heads[j]
                          and e in (i,j) and b in (i,j) and policy in ("E","I")
                          and (e if policy=="E" else b)==(i if d["lot"]=="R" else j),
                          "unaligned assignment")
            self._charge_ticket(bill)
            q["returns"].append(bill)
            if bill["data"]["lot"] in ("R", "B"):
                self.route = (bill, bill["seal"])
        if self.route is None:
            return ordinary
        ticket, seal = self.route
        d = ticket["data"]
        route = [a.index(d["target"])+1]+d["word"]+[0]
        exact(ticket is q["returns"][-1] and seal == ticket["seal"] == checksum(d)
              and d["ep"] == self.episode and d["period"] == period
              and d["lot"] in ("R", "B") and q["turns"][-1] == route[:t]
              and d["bank"] == len(c.id_key) and d["before"] == len(c.app_cache)
              and t < len(route) and route[t] in legal, "invalid or illegal return path")
        chosen = route[t]
        if t == len(route)-1:
            exact(list(stk) == [d["target"], d["y"]] and tuple(stk) not in c.app_cache,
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
                if fi in self.passive:
                    pre['om']=self._commit_masks(fi,read(ai),cost)
                    self.head_bytes+=7  # exact marginal ASCII ,"om":d
                local = h7.commit(local)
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
