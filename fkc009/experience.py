"""Generate fresh experience by recombining constructions already discovered in the stream."""
from collections import Counter, defaultdict, deque
from math import log, sqrt
from random import Random

from fkc007.search import Search, sample


class Recombination:
    def __init__(self, agent, seed, cfg, mode, window):
        self.agent = agent
        self.bank = agent.bank
        self.cfg = cfg
        self.mode = mode
        self.rng = Random(seed)
        self.ev = agent.evaluator(cfg["arity"])
        self.recent = deque(maxlen=window)
        self.seen = set()
        self.classes = set()
        self.anchors = defaultdict(list)
        self.feedback = defaultdict(Counter)
        self.attempts = Counter()
        self.novel = Counter()
        self.base = Search(agent, None, "ADAPTIVE", seed, cfg)
        self.palettes = self.base.palettes()
        self.ops = agent.syms()
        self.roots = [s for s in self.ops if self.bank.arity[s] > 0]
        self.max_size = cfg["max_size"]

    def route(self, requested):
        if requested < 2 or not self.anchors or self.rng.random() < 0.5:
            return None
        if not any(self.anchors.get(n) for n in range(1, requested)):
            return None
        eligible = self.roots
        if self.mode == "COMPOSE":
            return self.rng.choice(eligible)
        scores = self.feedback[(requested - 1) // 2]
        total = sum(scores[s, "draws"] for s in eligible)

        def ucb(s):
            n = scores[s, "draws"]
            return scores[s, "novel"] / n + sqrt(log(total + 1) / (2 * n)) if n else float("inf")

        return max(self.rng.sample(eligible, k=len(eligible)), key=ucb)

    def combine(self, size, sym):
        b, rng = self.bank, self.rng
        arity = self.cfg["arity"]
        possible = [n for n in range(1, size) if self.anchors.get(n)]
        sub_size = rng.choice(possible)
        anchor = rng.choice(self.anchors[sub_size])
        remaining = size - sub_size - 1
        width = b.arity[sym]
        args = []
        for i in range(width - 1):
            part = remaining if i == width - 2 else rng.randrange(remaining + 1)
            args.append(sample(b, rng, self.ops, part, arity))
            remaining -= part
        args.insert(rng.randrange(width), anchor)
        return b.mk(sym, tuple(args))

    def tick(self):
        size = self.rng.randint(1, self.max_size)
        label = self.route(size)
        if label is None:
            name, palette, counters = self.base.choose(size, self.palettes)
            counters[name, "draws"] += 1
            t = sample(self.bank, self.rng, palette, size, self.cfg["arity"])
            label_name = "direct"
        else:
            t = self.combine(size, label)
            label_name = str(label)
        self.attempts[label_name] += 1
        feedback = self.feedback[(size - 1) // 2]
        if label is not None:
            feedback[label, "draws"] += 1
        if t in self.seen:
            return
        self.seen.add(t)
        self.recent.append(t)
        fp = self.ev.ev(t).tobytes()
        if fp in self.classes:
            return
        self.classes.add(fp)
        self.anchors[self.bank.size[t]].append(t)
        self.novel[label_name] += 1
        if label is None:
            counters[name, "new"] += 1
        else:
            feedback[label, "novel"] += 1


def collect(agent, seed, cfg, mode, window, draws):
    if mode == "BASE":
        search = Search(agent, None, "ADAPTIVE", seed, dict(cfg, window=window))
        tick = search.tick
        palettes = search.palettes()
        invoke = lambda: tick(palettes)
    else:
        search = Recombination(agent, seed, cfg, mode, window)
        invoke = search.tick
    attempts = 0
    batch = cfg["batch"]
    while attempts < draws:
        for _ in range(min(batch, draws - attempts)):
            invoke()
            attempts += 1
    if mode == "BASE":
        metrics = search.counts()
    else:
        metrics = {"proposals": attempts, "executed": len(search.seen), "classes": len(search.classes),
                   "routes": {k: {"attempts": u, "new": search.novel[k]} for k, u in search.attempts.items()}}
    return list(search.recent), metrics
