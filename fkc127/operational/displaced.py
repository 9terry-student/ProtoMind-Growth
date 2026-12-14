"""Passive readouts for an uninterrupted, objection-linked revision.

Only direct row IDs and heads survive within a review interval. A version
carries its own displaced program, not the program of the latest review.
"""
from .formation import checksum, exact
from .forward import project
from .transduction import tuples


def _syntax(value):
    # A restored page is JSON; a just-finished page can still contain tuples.
    # Detach lists even if mixed into a tuple at an intermediate level.
    if type(value) in (tuple, list):
        return tuples([_syntax(child) for child in value])
    return value


def _identity(item):
    if item is None:
        return None
    return checksum([item["code"], item.get("guard")])


def _version(item):
    if item is None:
        return None
    n = item["n"]
    exact(type(n) is int and n > 0, "invalid contrast program weight")
    return (_syntax(item["code"]), _syntax(item.get("guard")), n, _identity(item))


def _heads(review):
    for key, case in review["procedures"].items():
        f = int(key)
        exact(str(f) == key and f >= 0, "invalid contrast head")
        if f >= 2:
            yield f, case


class Contrast:
    @classmethod
    def from_native(cls, prior):
        header = prior["header"]
        frontier = header["frontier"]
        start = frontier["period"]
        through = frontier["through"]
        exact(type(start) is int and start >= 0 and start % 4 == 0
              and header.get("start", start) == start and len(prior["pages"]) == 8
              and type(through) is int and through >= 0, "invalid contrast frontier")
        obj = cls()
        obj._period = obj._cut = start
        obj._through = through
        obj._previous = {f: _version(case["learner"]) for f, case in _heads(frontier)
                         if case["learner"] is not None}
        obj._direct = {}
        obj._live = {}
        for page in prior["pages"]:
            obj.observe(page)
        exact(obj._cut == start + 8 and not obj._direct, "unfinished imported interval")
        return obj

    def observe(self, page):
        t = page["period"]
        exact(type(t) is int and t == self._period + 1
              and ("review" in page) == (t % 4 == 0)
              and page.get("cut", self._cut) == self._cut, "contrast page chronology")
        base = page.get("rows_before", self._through)
        exact(type(base) is int and base >= self._through, "contrast row chronology")
        direct = self._direct.copy()
        for event in page["decisions"]:
            if event["status"] != "ANSWER" or event["kind"] != "DIRECT":
                continue
            pre = event["pre"]
            f, _ = pre["pair"]
            row = event["row"]
            exact(type(f) is int and f >= 0 and pre.get("review", self._cut) == self._cut
                  and type(row) is int and row >= base and row not in direct,
                  "invalid contrast contact")
            direct[row] = f
        if t % 4:
            self._direct = direct
            self._period = t
            return

        # The last page's selected measurements belong to this review too.
        review = page["review"]
        through = review["through"]
        exact(t == self._cut + 4 and review["period"] == t
              and review.get("previous_cut", self._cut) == self._cut
              and type(through) is int and through >= base
              and all(r < through for r in direct), "contrast review chronology")
        previous = {}
        live = {}
        for f, case in _heads(review):
            old = self._previous.get(f)
            new = _version(case["learner"])
            status = case["status"]
            if new is None:
                exact(status == ("WITHDRAW" if old else "UNRESOLVED"),
                      "invalid contrast retirement")
                continue
            previous[f] = new
            if old is None:
                exact(status == "PROPOSE", "missing displaced version")
                continue
            if status == "MAINTAIN":
                exact(old[3] == new[3], "changed maintained version")
                if f in self._live:
                    live[f] = self._live[f]
                continue
            exact(status == "REVISE" and old[3] != new[3], "invalid contrast revision")
            # Prior disagreements and physical rows belonging to other heads
            # are not direct evidence for this particular revision.
            objections = case["incumbent_objections"]
            exact(all(type(r) is int and 0 <= r < through for r in objections),
                  "invalid objection row")
            rows = tuple(sorted({r for r in objections if direct.get(r) == f}))
            if rows:
                live[f] = (t, rows, old, new)
        self._previous, self._live = previous, live
        self._direct = {}
        self._period = self._cut = t
        self._through = through

    def commit(self, f, operand, current, bounded, digest, cost):
        active = self._live.get(f)
        if active is None:
            return None
        origin, rows, old, replacement = active
        case = current.get(f)
        exact(case is not None and _identity(case["learner"]) == replacement[3],
              "stale contrast version")
        displaced = dict(code=old[0], guard=old[1], n=old[2])
        readings = {}
        for name, model in (("curr", case["learner"]), ("old", displaced),
                            ("early", case.get("early")), ("single", case.get("single")),
                            ("rival", case.get("rival"))):
            state, tree = project(model, operand, bounded, cost, "contrast_" + name)
            word = digest(tree) if tree is not None else None
            identity = (replacement[3] if name == "curr" else old[3] if name == "old"
                        else _identity(model))
            readings[name] = [state, word, identity]
        cost["contrast_observed"] += 1
        return dict(origin=origin, through=self._cut, rows=list(rows), readings=readings)
