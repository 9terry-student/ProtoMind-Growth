"""Frozen-model inference engine for EXP2: prefill, continuous latent steps, discrete steps, finalization.

All model calls go through Runner.forward, which keeps one explicit attention-mask column, column type and
RoPE position per cached KV entry. Positions are always passed explicitly, so masked (invisible) columns can
be appended for finished examples and old latent columns can be hidden without changing relative positions.
"""
import re

import torch

MODEL_ID = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

PAD, PROMPT, EXPR, LATENT, THOUGHT, FIXED, GEN = range(7)

USER_TEMPLATES = {
    "base": ("Evaluate the following arithmetic expression. Use standard operator precedence; "
             "every division is exact.\n\n{expr}\n\nGive the final answer as a single integer."),
    "concise": ("Evaluate the following arithmetic expression. Use standard operator precedence; "
                "every division is exact.\n\n{expr}\n\nShow your work as brief arithmetic steps only, "
                "without words, then write 'Answer: <integer>' on the last line."),
    "rewrite": ("Evaluate the following arithmetic expression. Use standard operator precedence; "
                "every division is exact.\n\n{expr}\n\nSimplify it one operation at a time. After each "
                "operation, rewrite the entire remaining expression on a new line, until a single integer "
                "remains. Write no words. Then write 'Answer: <integer>' on the last line.\n\nFormat example "
                "for a different expression:\n(1 + 2) * (2 + 3)\n= 3 * (2 + 3)\n= 3 * 5\n= 15\nAnswer: 15"),
}

FINALIZERS = {
    # name: (text when thinking is still open, text after the model emitted </think>, answer-parse mode).
    # Rows that stopped at the 'Answer:' marker get no text; rows that stopped at EOS are scored from their text,
    # unless the condition sets eos_final (hybrids: latent steps leave no text), where the EOS gives way to the text.
    # No trailing space after 'Answer:' so the model chooses ' ' or ' -' itself (Qwen splits digits, keeps ' -').
    "think_answer": ("\n</think>\n\nAnswer:", "\n\nAnswer:", "anchored"),
    "answer_prefix": ("\nAnswer:", "\n\nAnswer:", "anchored"),
    "instruction": ("\nNow state only the final integer.\n</think>\n\nAnswer:", "\n\nAnswer:", "anchored"),
    "readout": ("", "", "search"),
    "nonthinking": ("\nAnswer:", "\nAnswer:", "anchored"),
}

ANSWER_RE = {"anchored": re.compile(r"^\s*(-?\d+)"), "search": re.compile(r"(-?\d+)")}
COT_ANSWER_RE = re.compile(r"answer\W{0,6}?(-?\d+)", re.IGNORECASE)
LAST_INT_RE = re.compile(r"-?\d+")


def parse_cot_text(text):
    """Answer from a finished explicit CoT text: last 'Answer: N' (lenient), else the last integer."""
    m = COT_ANSWER_RE.findall(text)
    if m:
        return int(m[-1]), "cot_text"
    m = LAST_INT_RE.findall(text)
    return (int(m[-1]), "cot_last_int") if m else (None, "cot_none")


def load_frozen(model_id=MODEL_ID, revision=REVISION, dtype=torch.float32, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()
    freeze(model)
    return model, tok


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters())


class State:
    """Batch state. mask/ctype have one column per KV-cache entry."""

    def __init__(self, B, device):
        self.B = B
        self.cache = None
        self.mask = torch.zeros(B, 0, dtype=torch.long, device=device)
        self.ctype = torch.zeros(B, 0, dtype=torch.long, device=device)
        self.next_pos = torch.zeros(B, dtype=torch.long, device=device)
        self.post = None
        self.cap = {}
        self.phase = "prompt"
        self.think_closed = torch.zeros(B, dtype=torch.bool, device=device)
        self.eos_stop = torch.zeros(B, dtype=torch.bool, device=device)
        self.marker_stop = torch.zeros(B, dtype=torch.bool, device=device)
        self.eos_col = torch.full((B,), -1, dtype=torch.long, device=device)
        z = lambda: torch.zeros(B, dtype=torch.long, device=device)
        self.n_forward, self.n_tokens, self.n_latent, self.n_thought = z(), z(), z(), z()
        self.n_vocab_proj, self.n_argmax, self.n_fixed = z(), z(), z()
        self.prompt_len = z()
        self.emb_norm_example = None


class Runner:
    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        self.base = model.model
        self.layers = self.base.layers
        self.L = len(self.layers)
        self.E = model.get_input_embeddings().weight
        self.W = model.get_output_embeddings().weight
        self.device = self.E.device
        self.dtype = self.E.dtype
        self.capture = set()
        self.capture_all = False
        self._cap = {}
        self.inject = None  # {layer index: (B, d)} residual replacing the input of that layer at the last position
        self.path_vocab_calls = 0
        for i, layer in enumerate(self.layers):
            layer.register_forward_hook(self._layer_hook(i))
            layer.register_forward_pre_hook(self._inject_hook(i), with_kwargs=True)
        self.base.norm.register_forward_hook(self._norm_hook)
        n_real = len(tok)
        rows = self.E[:n_real].float()
        norms = rows.norm(dim=1)
        self.emb_stats = {
            "mean": norms.mean().item(),
            "median": norms.median().item(),
            "rms": norms.pow(2).mean().sqrt().item(),
            "dim_mean": rows.mean(0),
            "dim_std": rows.std(0),
        }
        self.think_open_id = tok.convert_tokens_to_ids("<think>")
        self.think_close_id = tok.convert_tokens_to_ids("</think>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_ids = {self.im_end_id, tok.convert_tokens_to_ids("<|endoftext|>")}
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
        self.digit_ids = torch.tensor([i for i in range(n_real) if re.fullmatch(r"\d+", tok.decode([i]) or "")],
                                      device=self.device)

        def single(strings):
            ids = [tok(s, add_special_tokens=False)["input_ids"] for s in strings]
            return torch.tensor(sorted({i[0] for i in ids if len(i) == 1}), device=self.device)

        self.answer_ids = single(["Answer", " Answer", "**Answer", " **Answer"])
        self.colon_ids = single([":", ":**"])
        self.single_digit_ids = single([str(d) for d in range(10)])
        assert len(self.single_digit_ids) == 10
        (self.sp_id,), (self.sp_minus_id,), (self.minus_id,) = (single([s]).tolist() for s in (" ", " -", "-"))

    # ---------------- hooks ----------------
    def _layer_hook(self, i):
        def f(mod, inp, out):
            if i in self.capture:
                h = out[0] if isinstance(out, tuple) else out
                self._cap[i] = h.float() if self.capture_all else h[:, -1].float()
        return f

    def _norm_hook(self, mod, inp, out):
        if "pre" in self.capture:
            self._cap["pre"] = inp[0].float() if self.capture_all else inp[0][:, -1].float()

    def _inject_hook(self, i):
        def f(mod, args, kwargs):
            if self.inject is None or i not in self.inject:
                return None
            in_kw = "hidden_states" in kwargs
            hs = (kwargs["hidden_states"] if in_kw else args[0]).clone()
            hs[:, -1] = self.inject[i].to(hs.dtype)
            if in_kw:
                kwargs["hidden_states"] = hs
                return args, kwargs
            return (hs,) + tuple(args[1:]), kwargs
        return f

    # ---------------- vocabulary ----------------
    def logits(self, h, st, rows=None):
        """Vocabulary projection used inside the inference path (counted per example in `rows`)."""
        self.path_vocab_calls += 1
        st.n_vocab_proj += 1 if rows is None else rows.long()
        return torch.nn.functional.linear(h.to(self.dtype), self.W).float()

    def diag_logits(self, h):
        """Diagnostic-only projection; never feeds the trajectory."""
        return torch.nn.functional.linear(h.to(self.dtype), self.W).float()

    # ---------------- prompts ----------------
    def build_prompt(self, expr, mode="thinking", variant="base"):
        tmpl = USER_TEMPLATES[variant]
        user = tmpl.format(expr=expr)
        text = self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=(mode == "thinking"))
        if mode == "thinking":
            text += "<think>\n"
        u0 = text.index(user)
        s = u0 + tmpl.index("{expr}")
        e = s + len(expr)
        assert text[s:e] == expr
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        ctype = [EXPR if (a < e and b > s) else PROMPT for a, b in enc["offset_mapping"]]
        assert EXPR in ctype
        return ids, ctype

    def text_ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    # ---------------- core forward ----------------
    def forward(self, st, ids=None, embeds=None, col_type=PROMPT, valid=None, mask_fn=None):
        """Append n columns. Content is right-aligned: invalid (masked) columns precede valid ones per row."""
        x = ids if ids is not None else embeds
        B, n = x.shape[0], x.shape[1]
        if valid is None:
            valid = torch.ones(B, n, dtype=torch.bool, device=self.device)
        if not torch.is_tensor(col_type):
            col_type = torch.full((B, n), col_type, dtype=torch.long, device=self.device)
        elif col_type.dim() == 1:
            col_type = col_type[:, None].expand(B, n)
        pos = st.next_pos[:, None] + (valid.long().cumsum(1) - 1).clamp(min=0)
        st.mask = torch.cat([st.mask, valid.long()], 1)
        st.ctype = torch.cat([st.ctype, torch.where(valid, col_type, torch.full_like(col_type, PAD))], 1)
        attn = st.mask if mask_fn is None else mask_fn(st, st.mask.clone(), n)
        self._cap = {}
        out = self.base(input_ids=ids, inputs_embeds=embeds, attention_mask=attn, position_ids=pos,
                        past_key_values=st.cache, use_cache=True)
        st.cache = out.past_key_values
        st.next_pos = st.next_pos + valid.long().sum(1)
        new_post = out.last_hidden_state[:, -1].float()
        keep = valid.any(1)
        if st.post is None or self.capture_all or bool(keep.all()):
            st.post, st.cap = new_post, self._cap
        else:  # rows with no real column keep their previous state
            st.post = torch.where(keep[:, None], new_post, st.post)
            st.cap = {k: torch.where(keep[:, None], v, st.cap[k]) if k in st.cap else v for k, v in self._cap.items()}
        anyv = valid.any(1).long()
        st.n_forward += anyv
        st.n_tokens += valid.long().sum(1)
        return out

    def prefill(self, prompts):
        """prompts: list of (ids, ctype). Left-padded batch prefill."""
        B = len(prompts)
        T = max(len(p[0]) for p in prompts)
        ids = torch.full((B, T), self.pad_id, dtype=torch.long, device=self.device)
        ct = torch.full((B, T), PAD, dtype=torch.long, device=self.device)
        valid = torch.zeros(B, T, dtype=torch.bool, device=self.device)
        for i, (p, c) in enumerate(prompts):
            ids[i, T - len(p):] = torch.tensor(p, device=self.device)
            ct[i, T - len(p):] = torch.tensor(c, device=self.device)
            valid[i, T - len(p):] = True
        st = State(B, self.device)
        self.forward(st, ids=ids, col_type=ct, valid=valid)
        st.prompt_len = valid.long().sum(1)
        emb = self.E[ids].float().norm(dim=-1)
        st.emb_norm_example = (emb * valid).sum(1) / valid.sum(1)
        st.phase = "latent"
        return st

    def append_texts(self, st, token_lists, col_type=FIXED, mask_fn=None):
        B = st.B
        n = max(len(t) for t in token_lists)
        if n == 0:
            return
        ids = torch.full((B, n), self.pad_id, dtype=torch.long, device=self.device)
        valid = torch.zeros(B, n, dtype=torch.bool, device=self.device)
        for i, t in enumerate(token_lists):
            if t:
                ids[i, n - len(t):] = torch.tensor(t, device=self.device)
                valid[i, n - len(t):] = True
        self.forward(st, ids=ids, col_type=col_type, valid=valid, mask_fn=mask_fn)
        st.n_fixed += valid.long().sum(1)

    # ---------------- reasoning phase ----------------
    def run_steps(self, st, checkpoints, policy, on_checkpoint=None, mask_fn=None, recorder=None, stop_ids=None,
                  marker=False):
        """Transitions up to max(checkpoints); on_checkpoint(st, k, active) is called after k transitions.
        policy.next returns dict(embeds (B,d), discrete (B,) bool, ids (B,) or None).
        A row stops when its discrete token is in stop_ids (</think> or EOS), or, with marker=True, when its
        discrete tokens complete the 'Answer' + ':' marker. Later columns of stopped rows are masked."""
        cps = sorted(set(checkpoints))
        assert set(policy.needs) <= self.capture, (policy.needs, self.capture)
        assert all(k in st.cap for k in policy.needs), "captures must be enabled before prefill"
        active = torch.ones(st.B, dtype=torch.bool, device=self.device)
        prev_disc = torch.full((st.B,), -1, dtype=torch.long, device=self.device)
        policy.start(self, st)
        done = 0
        if on_checkpoint is not None and 0 in cps:
            on_checkpoint(st, 0, active)
        for t in range(cps[-1]):
            if not active.any():
                break
            step = policy.next(self, st, t, active)
            emb = step["embeds"]
            disc = step["discrete"]
            ct = torch.where(disc, torch.full_like(disc, THOUGHT, dtype=torch.long),
                             torch.full_like(disc, LATENT, dtype=torch.long))
            if recorder is not None:
                recorder.record(self, st, t, step, active)
            self.inject = step.get("inject")
            try:
                self.forward(st, embeds=emb[:, None, :].to(self.dtype), col_type=ct, valid=active[:, None],
                             mask_fn=mask_fn)
            finally:
                self.inject = None
            st.n_latent += (active & ~disc).long()
            st.n_thought += (active & disc).long()
            ids = step.get("ids")
            if ids is not None and (stop_ids is not None or marker):
                d = disc & active
                hit = torch.zeros_like(d)
                if stop_ids is not None:
                    hs = d & torch.isin(ids, stop_ids)
                    st.think_closed |= hs & (ids == self.think_close_id)
                    st.eos_stop |= hs & (ids != self.think_close_id)
                    st.eos_col = torch.where(hs & (ids != self.think_close_id),
                                             torch.full_like(st.eos_col, st.mask.shape[1] - 1), st.eos_col)
                    hit |= hs
                if marker:
                    hm = d & torch.isin(ids, self.colon_ids) & torch.isin(prev_disc, self.answer_ids) & ~hit
                    st.marker_stop |= hm
                    hit |= hm
                prev_disc = torch.where(d, ids, prev_disc)
                active = active & ~hit
            done = t + 1
            if on_checkpoint is not None and done in cps:
                on_checkpoint(st, done, active)
        if on_checkpoint is not None:
            for k in cps:
                if k > done:
                    on_checkpoint(st, k, active)
        policy.finish(self, st)
        return active

    # ---------------- snapshot / restore (finalize at several K from one trajectory) ----------------
    COUNTERS = ("n_forward", "n_tokens", "n_latent", "n_thought", "n_vocab_proj", "n_argmax", "n_fixed")

    def snapshot(self, st):
        return {"T": st.mask.shape[1], "mask": st.mask, "ctype": st.ctype, "next_pos": st.next_pos.clone(),
                "post": st.post, "cap": st.cap, "phase": st.phase,
                "flags": {k: getattr(st, k).clone() for k in ("think_closed", "eos_stop", "marker_stop", "eos_col")},
                "counters": {k: getattr(st, k).clone() for k in self.COUNTERS}}

    def restore(self, st, snap):
        extra = st.mask.shape[1] - snap["T"]
        if extra:
            st.cache.crop(-extra)
        assert st.cache.get_seq_length() == snap["T"]
        st.mask, st.ctype, st.next_pos = snap["mask"], snap["ctype"], snap["next_pos"]
        st.post, st.cap, st.phase = snap["post"], snap["cap"], snap["phase"]
        for k, v in list(snap["flags"].items()) + list(snap["counters"].items()):
            setattr(st, k, v.clone())

    def drop_eos(self, st):
        """End-of-reasoning readout: each EOS-stopped row loses its EOS column from the context and reuses its
        RoPE position, as if it had stopped right before emitting it; the row then takes the final text, whose
        forward replaces the post-EOS state (so a final text must follow)."""
        rows = st.eos_stop.nonzero().flatten()
        if len(rows) == 0:
            return
        st.mask, st.ctype = st.mask.clone(), st.ctype.clone()
        st.mask[rows, st.eos_col[rows]] = 0
        st.ctype[rows, st.eos_col[rows]] = PAD
        st.next_pos = st.next_pos - st.eos_stop.long()
        st.eos_stop = torch.zeros_like(st.eos_stop)

    # ---------------- finalization ----------------
    def finalize_texts(self, st, finalizer):
        open_txt, closed_txt, _ = FINALIZERS[finalizer]
        out = []
        for c, e, m in zip(st.think_closed.tolist(), st.eos_stop.tolist(), st.marker_stop.tolist()):
            out.append([] if (e or m) else self.text_ids(closed_txt if c else open_txt))
        return out

    def finalize(self, st, finalizer="think_answer", max_new=6, mask_fn=None, numeric=True):
        """Append the final text and decode the answer: numeric-constrained (primary) or free greedy."""
        st.phase = "final"
        self.append_texts(st, self.finalize_texts(st, finalizer), FIXED, mask_fn=mask_fn)
        if numeric:
            return self.generate_numeric(st, max_new=max_new, mask_fn=mask_fn)
        return self.generate_answer(st, max_new=max_new, parse=FINALIZERS[finalizer][2], mask_fn=mask_fn)

    def generate_answer(self, st, max_new=6, parse="anchored", mask_fn=None):
        """Free greedy decoding of the answer (secondary readout; the model may choose any format)."""
        toks = []
        for i in range(max_new):
            nxt = self.logits(st.post, st).argmax(-1)
            st.n_argmax += 1
            toks.append(nxt)
            if i < max_new - 1:
                self.forward(st, ids=nxt[:, None], col_type=GEN, mask_fn=mask_fn)
        preds, texts, n_eff = [], [], []
        for row in torch.stack(toks, 1).tolist():
            p, txt, n = self.parse_answer(row, parse)
            preds.append(p)
            texts.append(txt)
            n_eff.append(n)
        return preds, texts, n_eff

    def generate_numeric(self, st, max_new=6, mask_fn=None):
        """Primary readout: greedy decoding constrained to an integer. Before the first digit only ' ', ' -', '-'
        and single digits are allowed (' -'/'-' at most once); after the first digit decoding is free and the
        first non-digit token ends the number. No explicit recomputation fits in this format."""
        B, dev = st.B, self.device
        lead = torch.tensor([self.sp_id, self.sp_minus_id, self.minus_id], device=dev)
        allow_start = torch.zeros(self.W.shape[0], dtype=torch.bool, device=dev)
        allow_start[self.single_digit_ids] = True
        allow_after_sp, allow_after_sign = allow_start.clone(), allow_start.clone()
        allow_start[lead] = True
        allow_after_sp[self.minus_id] = True
        state = torch.zeros(B, dtype=torch.long, device=dev)  # 0 start, 1 after ' ', 2 after sign, 3 digits, 4 done
        toks, n_eff = [], torch.full((B,), max_new, dtype=torch.long, device=dev)
        for i in range(max_new):
            lg = self.logits(st.post, st)
            st.n_argmax += 1
            allow = torch.ones_like(lg, dtype=torch.bool)
            for s, a in ((0, allow_start), (1, allow_after_sp), (2, allow_after_sign)):
                allow[state == s] = a
            nxt = lg.masked_fill(~allow, float("-inf")).argmax(-1)
            dig = torch.isin(nxt, self.digit_ids)
            ending = (state == 3) & ~dig
            n_eff = torch.where(ending, torch.full_like(n_eff, i + 1), n_eff)
            state = torch.where(state == 4, state,
                    torch.where(dig, torch.full_like(state, 3),
                    torch.where(ending, torch.full_like(state, 4),
                    torch.where(nxt == self.sp_id, torch.full_like(state, 1), torch.full_like(state, 2)))))
            toks.append(nxt)
            if bool((state == 4).all()):
                break
            if i < max_new - 1:
                self.forward(st, ids=nxt[:, None], col_type=GEN, mask_fn=mask_fn)
        preds, texts = [], []
        for b, row in enumerate(torch.stack(toks, 1).tolist()):
            body = row[:int(n_eff[b]) - 1] if int(n_eff[b]) <= len(row) and bool(state[b] == 4) else row
            text = self.tok.decode(body)
            m = ANSWER_RE["anchored"].match(text)
            preds.append(int(m.group(1)) if m else None)
            texts.append(self.tok.decode(row[:int(n_eff[b])]))
        return preds, texts, [min(int(n), len(toks)) for n in n_eff]

    def parse_answer(self, row, parse="anchored"):
        """Parse greedy answer tokens, truncated at the first EOS. Returns (pred, text, effective token count):
        the tokens a production decoder emits = leading tokens, the digits, and one terminator (or the EOS)."""
        cut = len(row)
        for j, t in enumerate(row):
            if t in self.eos_ids:
                cut = j + 1
                break
        body = [t for t in row[:cut] if t not in self.eos_ids]
        text = self.tok.decode(body)
        m = ANSWER_RE[parse].search(text) if parse == "search" else ANSWER_RE[parse].match(text)
        if not m:
            return None, text, cut
        n, seen = 0, False
        for t in row[:cut]:
            n += 1
            if re.fullmatch(r"\d+", self.tok.decode([t])):
                seen = True
            elif seen:
                return int(m.group(1)), text, n
        return int(m.group(1)), text, n


def window_mask(W=None, mask_expr=None, mask_prompt=None):
    """Attention policy over existing columns.
    W: keep only the most recent W latent/thought columns (plus the column(s) being added); None = all.
    mask_expr / mask_prompt: phases ('latent', 'final') in which expression / whole-prompt columns are hidden.
    The first real prompt token (attention sink) is never hidden."""
    if W is None and not mask_expr and not mask_prompt:
        return None
    mask_expr = set(mask_expr or ())
    mask_prompt = set(mask_prompt or ())

    def fn(st, attn, n_new):
        T = attn.shape[1]
        if W is not None:
            lat = (st.ctype == LATENT) | (st.ctype == THOUGHT)
            old = lat.clone()
            old[:, T - n_new:] = False
            rank = old.long().flip(1).cumsum(1).flip(1)
            attn = attn * ~(old & (rank > W))
        hide = None
        if st.phase in mask_expr:
            hide = st.ctype == EXPR
        if st.phase in mask_prompt:
            hide = (st.ctype == EXPR) | (st.ctype == PROMPT)
            first = (st.ctype != PAD).long().cumsum(1) == 1
            hide = hide & ~first
        if hide is not None:
            hide[:, T - n_new:] = False
            attn = attn * ~hide
        return attn

    return fn
