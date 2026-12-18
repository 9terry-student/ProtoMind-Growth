"""Prompt rendering and token-level annotation of one problem record (exp3-data-v1 schema).

Every CoT token gets a role (ORD/EXPL/SP/OPND/OPR/RES/END) and a step index from the record's char spans; every
prompt token that overlaps the target expression gets the step index of the op node that owns it (-2 when its
non-space chars belong to more than one owner, -1 outside the expression)."""
import re

ROLES = ("ORD", "EXPL", "SP", "OPND", "OPR", "RES", "END")
RID = {r: i for i, r in enumerate(ROLES)}
_PRIORITY = [RID[r] for r in ("RES", "OPND", "OPR", "END", "ORD", "EXPL", "SP")]

USER = "Compute {expr}. Solve it one operation at a time."
DEMOS = [
    ("18 + 25", "First, we compute 18 + 25, which equals 43.\n", 43),
    ("(4 + 5) * 3", "First, we compute 4 + 5, which equals 9.\nFinally, we compute 9 * 3, which equals 27.\n", 27),
    ("(6 * 2) - (3 + 4)", "First, we compute 6 * 2, which equals 12.\nNext, we compute 3 + 4, which equals 7.\n"
                          "Finally, we compute 12 - 7, which equals 5.\n", 5),
    ("((2 + 3) * 4) + (5 * 6)", "First, we compute 2 + 3, which equals 5.\nNext, we compute 5 * 4, which equals 20.\n"
                                "Next, we compute 5 * 6, which equals 30.\nFinally, we compute 20 + 30, which equals 50.\n",
     50),
]

STEP_RE = re.compile(
    r"(First|Next|Then|Finally|Now), we (?:compute|calculate|evaluate|(?:add|subtract|multiply):?) "
    r"(-?\d+) ([+\-*]) (-?\d+), which equals (-?\d+)\.[ \t]*\n+"
)
STEP_PROSE_RE = re.compile(
    r"(First|Next|Then|Finally|Now), we (add|subtract|multiply) (-?\d+) (to|from|by|and) (-?\d+), "
    r"which equals (-?\d+)\.[ \t]*\n+"
)
ANS_RE = re.compile(r"(?:^|\n)Answer:[ \t]*(-?\d+)[ \t]*\Z")


def parse_step_line(line):
    m = STEP_RE.fullmatch(line)
    if m:
        return int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
    m = STEP_PROSE_RE.fullmatch(line)
    if m:
        verb, a, prep, b, r = m.group(2), int(m.group(3)), m.group(4), int(m.group(5)), int(m.group(6))
        if verb == "add":
            return (b, "+", a, r) if prep == "to" else (a, "+", b, r)
        if verb == "subtract":
            return (b, "-", a, r) if prep == "from" else (a, "-", b, r)
        return (a, "*", b, r)
    return None


def prompt_text(tok, expr):
    msgs = []
    for e, cot, ans in DEMOS:
        msgs += [{"role": "user", "content": USER.format(expr=e)},
                 {"role": "assistant", "content": f"{cot}Answer: {ans}"}]
    msgs.append({"role": "user", "content": USER.format(expr=expr)})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def line_roles(line):
    """Char-level roles of one step line (None if the line does not match the format)."""
    m = STEP_RE.fullmatch(line)
    if m:
        roles = [RID["EXPL"]] * len(line)

        def put(a, b, r):
            for i in range(a, b):
                roles[i] = RID[r]

        put(*m.span(1), "ORD")
        put(m.start(2) - 1, m.start(2), "SP")
        put(*m.span(2), "OPND")
        put(m.start(3) - 1, m.end(3), "OPR")
        put(m.start(4) - 1, m.start(4), "SP")
        put(*m.span(4), "OPND")
        put(m.start(5) - 1, m.start(5), "SP")
        put(*m.span(5), "RES")
        put(m.end(5), len(line), "END")
        return roles
    m = STEP_PROSE_RE.fullmatch(line)
    if not m:
        return None
    roles = [RID["EXPL"]] * len(line)

    def put(a, b, r):
        for i in range(a, b):
            roles[i] = RID[r]

    put(*m.span(1), "ORD")
    put(*m.span(2), "OPR")
    put(m.start(3) - 1, m.start(3), "SP")
    put(*m.span(3), "OPND")
    put(m.start(5) - 1, m.start(5), "SP")
    put(*m.span(5), "OPND")
    put(m.start(6) - 1, m.start(6), "SP")
    put(*m.span(6), "RES")
    put(m.end(6), len(line), "END")
    return roles


def token_role(char_roles, text, a, b):
    idx = [i for i in range(a, b) if not text[i].isspace()] or list(range(a, b))
    present = {char_roles[i] for i in idx}
    for r in _PRIORITY:
        if r in present:
            return r
    raise AssertionError((text[a:b], present))


class Instance:
    """Token view of one record. cot_* lists cover the canonical CoT; ans_ids = 'Answer: N' + <|im_end|>."""

    def __init__(self, rec, tok, im_end_id):
        self.rec = rec
        self.id = rec["id"]
        self.n_steps = rec["n_steps"]
        text = prompt_text(tok, rec["expr"])
        user = USER.format(expr=rec["expr"])
        e0 = text.rindex(user) + USER.index("{expr}")
        assert text[e0:e0 + len(rec["expr"])] == rec["expr"]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        self.prompt_ids = enc["input_ids"]
        owner = rec["expr_owner_step"]
        e1 = e0 + len(rec["expr"])
        self.q_owner = []
        for a, b in enc["offset_mapping"]:
            lo, hi = max(a, e0), min(b, e1)
            if lo >= hi:
                self.q_owner.append(-1)
                continue
            idx = [i for i in range(a, b) if not text[i].isspace()] or list(range(a, b))
            own = {owner[i - e0] if e0 <= i < e1 else -1 for i in idx}
            self.q_owner.append(own.pop() if len(own) == 1 else -2)
        assert any(o >= 0 for o in self.q_owner)

        cot = rec["cot"]
        char_role = [None] * len(cot)
        char_step = [None] * len(cot)
        for s in rec["cot_spans"]:
            for i in range(s["start"], s["end"]):
                assert char_role[i] is None
                char_role[i], char_step[i] = RID[s["role"]], s["step"]
        assert None not in char_role
        enc = tok(cot, add_special_tokens=False, return_offsets_mapping=True)
        self.cot_ids = enc["input_ids"]
        self.cot_role, self.cot_step = [], []
        for a, b in enc["offset_mapping"]:
            steps = {char_step[i] for i in range(a, b)}
            assert len(steps) == 1, ("token crosses steps", cot[a:b])
            self.cot_step.append(steps.pop())
            self.cot_role.append(token_role(char_role, cot, a, b))
        self.step_tok = []
        for j in range(self.n_steps):
            ix = [i for i, s in enumerate(self.cot_step) if s == j]
            assert ix == list(range(ix[0], ix[-1] + 1))
            assert self.cot_role[ix[-1]] == RID["END"]
            self.step_tok.append((ix[0], ix[-1] + 1))
        ans_enc = tok(rec["answer_text"], add_special_tokens=False, return_offsets_mapping=True)
        self.ans_ids = ans_enc["input_ids"] + [im_end_id]
        val_start = rec["answer_text"].rindex(" ") + 1
        self.ans_digit = [i for i, (a, b) in enumerate(ans_enc["offset_mapping"]) if b > val_start]
        joint = tok(text + cot + rec["answer_text"], add_special_tokens=False)["input_ids"]
        assert joint == self.prompt_ids + self.cot_ids + self.ans_ids[:-1], "tokenization is not separable"
        consumers = {}
        for s, st in enumerate(rec["steps"]):
            for src in (st["x_src"], st["y_src"]):
                if src.startswith("step:"):
                    consumers.setdefault(int(src[5:]), []).append(s)
        self.consumers = consumers

    def needed(self, k):
        """Steps j<k whose result is consumed by a step >= k (structure from the record, not from the model)."""
        return {j for j in range(k) if any(c >= k for c in self.consumers.get(j, []))}

    def prefix_len(self, k):
        """Number of CoT tokens in steps < k."""
        return self.step_tok[k - 1][1] if k else 0

    def gold_line(self, k):
        """Gold text of step k's line, or the answer text when k == n_steps."""
        if k < self.n_steps:
            a = self.rec["cot_spans"]
            lo = min(s["start"] for s in a if s["step"] == k)
            hi = max(s["end"] for s in a if s["step"] == k)
            return self.rec["cot"][lo:hi]
        return self.rec["answer_text"]


def parse_generation(text):
    """Canonical step tuples and the answer from generated text (truncated at EOS by the caller)."""
    steps = [s for line in text.splitlines(keepends=True) if (s := parse_step_line(line)) is not None]
    m = ANS_RE.search(text)
    first_line = text.split("\n", 1)[0] + ("\n" if "\n" in text else "")
    return steps, (int(m.group(1)) if m else None), first_line
