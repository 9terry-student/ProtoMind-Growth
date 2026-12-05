"""Portable witness terms and a budgeted, context-local construction agenda."""
from collections import deque

from .source import PARAMS


def compose_code(left, right):
    if left is None or right is None:
        return None
    length = 1+len(left)+len(right)
    if length > 2*PARAMS["max_recipe_primitive_occurrences"]+1:
        return None
    return "f"+left+right


def eligible(code):
    return code is not None and code.count("f") >= PARAMS["min_recipe_primitive_occurrences"]


def ancestral_recipes(proofs):
    codes = []
    for expr in proofs[:PARAMS["recipe_prefix_nodes"]]:
        if isinstance(expr, int):
            codes.append(str(expr))
        else:
            a,b = expr
            codes.append(compose_code(codes[a], codes[b]))
    return list(dict.fromkeys(s for s in reversed(codes) if eligible(s)))[:PARAMS["capacity"]]


def admit(current, discovered):
    return list(dict.fromkeys([*reversed(discovered), *current]))[:PARAMS["capacity"]]


def decode(code):
    queue = []
    for symbol in reversed(code):
        if symbol == "f":
            left,right = queue.pop(),queue.pop()
            queue.append((left,right))
        else:
            queue.append(int(symbol))
    if len(queue) != 1:
        raise ValueError("Malformed proof recipe")
    return queue[0]


class ReplayLimit(Exception):
    """The next uncached replay product would exceed the allocated work."""


class Agenda:
    def __init__(self, seeds, upper, operation):
        self.seeds = seeds
        self.upper = upper
        self.operation = operation
        self.values = list(dict.fromkeys(seeds))
        self.known = sum(1 << v for v in self.values)
        if self.known & ~upper:
            raise ValueError("The upper bound excludes a projection")
        self.code = {row: str(seeds.index(row)) for row in self.values}
        self.queue = deque((a,b) for a in self.values for b in self.values)
        self.products = {}
        self.events = []
        self.replay_dependent = set()
        self.dependent_exploration = 0
        self.discovered = []

    def apply(self, a, b, origin, limit):
        pair = (a,b)
        if pair in self.products:
            return self.products[pair]
        if len(self.events) >= limit:
            raise ReplayLimit
        out = int(self.operation[a,b])
        self.products[pair] = out
        self.events.append([a,b,out,origin])
        point = 1 << out
        if not self.upper & point:
            raise ValueError("Constructive witness escaped its inductive upper bound")
        if self.known & point:
            return out

        self.queue.extend((x,out) for x in self.values)
        self.queue.extend((out,x) for x in self.values)
        self.queue.append((out,out))
        self.values.append(out)
        self.known |= point
        self.code[out] = compose_code(self.code[a], self.code[b])
        if origin == "replay" or a in self.replay_dependent or b in self.replay_dependent:
            self.replay_dependent.add(out)
            self.dependent_exploration += origin == "explore"
        if origin == "explore" and eligible(self.code[out]):
            self.discovered.append(self.code[out])
        return out

    def replay(self, library, limit):
        cached = {}
        tried = []
        for code in library:
            if self.known == self.upper:
                break
            before = self.known
            try:
                value = self.evaluate(decode(code), cached, limit)
            except ReplayLimit:
                tried.append({"code": code, "output": None, "new_states": (self.known & ~before).bit_count()})
                break
            tried.append({"code": code, "output": value, "new_states": (self.known & ~before).bit_count()})
        return tried

    def evaluate(self, expression, cache, limit):
        if isinstance(expression, int):
            return self.seeds[expression % len(self.seeds)]
        if expression not in cache:
            a,b = expression
            cache[expression] = self.apply(self.evaluate(a, cache, limit),
                                           self.evaluate(b, cache, limit), "replay", limit)
        return cache[expression]

    def run(self, library, budget):
        tried = self.replay(library, budget//3)
        replay_products = len(self.events)
        while self.queue and len(self.events) < budget and self.known != self.upper:
            a,b = self.queue.popleft()
            self.apply(a,b,"explore",budget)
        certificate = ("upper" if self.known == self.upper else
                       "closure" if len(self.products) == len(self.values)**2 else None)
        return {"witnesses": format(self.known,"x"), "certificate": certificate,
                "exploration_recipes": self.discovered, "work": len(self.events),
                "replay_products": replay_products,
                "dependent_exploration_states": self.dependent_exploration,
                "tried_recipes": tried, "events": self.events}
