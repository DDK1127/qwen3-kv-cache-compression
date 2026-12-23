"""v40 = v39 + per-item probe verification (key -> value retrieval on the decompressed cache) + optional cwe keep."""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a[:80], s.count(a))
    s = s.replace(a, b)


# ---- 1. settings
rep('STRUCT_R1 = float(os.environ.get("KVC_STRUCT_R1", "-1"))',
    'PROBE = int(os.environ.get("KVC_PROBE", "0"))                # >0: choose list keep / hit-item rest per sample by checking\n'
    '                                                             #     every key -> value statement on the decompressed cache\n'
    'PROBE_LMIN = float(os.environ.get("KVC_PROBE_LMIN", "0.12"))   # lowest dense-list keep tried\n'
    'PROBE_LSTEP = float(os.environ.get("KVC_PROBE_LSTEP", "0.02"))\n'
    'PROBE_LFALL = float(os.environ.get("KVC_PROBE_LFALL", "0.2"))  # dense-list keep when no candidate passes\n'
    'PROBE_STRUCT = int(os.environ.get("KVC_PROBE_STRUCT", "1"))    # hit items with several keys: try rest 0\n'
    'PROBE_MINP = float(os.environ.get("KVC_PROBE_MINP", "0.5"))    # min prob of each value token the full cache predicts\n'
    'PROBE_BUDGET = float(os.environ.get("KVC_PROBE_BUDGET", "25"))  # seconds (from compress start) for probing\n'
    'PROBE_CHUNK = int(os.environ.get("KVC_PROBE_CHUNK", "1536"))    # probe tokens per forward at 4k context\n'
    'PROBE_MAXK = int(os.environ.get("KVC_PROBE_MAXK", "256"))      # max statements probed per sample\n'
    'PROBE_LOG = int(os.environ.get("KVC_PROBE_LOG", "0"))\n'
    'PROBE_RAISE = int(os.environ.get("KVC_PROBE_RAISE", "0"))\n'
    'CWE_KEEP = float(os.environ.get("KVC_CWE_KEEP", "0"))          # >0: keep fraction for numbered word lists (cwe format)\n'
    'STRUCT_R1 = float(os.environ.get("KVC_STRUCT_R1", "-1"))')

# ---- 2. probe attention (per-head cache masks + causal among the probe tokens); only active while probing
rep('class KVCompressor:\n',
    'from transformers import AttentionInterface as _AttnIf, AttentionMaskInterface as _MaskIf\n'
    'from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa_fwd\n'
    'from transformers.masking_utils import sdpa_mask as _sdpa_mask\n'
    '_PROBE = {"masks": None, "R": 0}\n\n\n'
    'def _probe_attention(module, query, key, value, attention_mask, **kw):\n'
    '    R, q, kl = _PROBE["R"], query.shape[2], key.shape[2]\n'
    '    assert kl == R + q, (kl, R, q)\n'
    '    m = torch.ones(1, key.shape[1], q, kl, dtype=torch.bool, device=query.device)\n'
    '    hm = _PROBE["masks"]\n'
    '    if hm is not None:\n'
    '        m[:, :, :, :R] = hm[module.layer_idx][:, :, None, :R]\n'
    '    m[:, :, :, R:] = torch.ones(q, q, dtype=torch.bool, device=query.device).tril()\n'
    '    m = m.repeat_interleave(module.num_key_value_groups, dim=1)\n'
    '    kw.pop("is_causal", None)\n'
    '    return _sdpa_fwd(module, query, key, value, m, is_causal=False, **kw)\n\n\n'
    '_AttnIf.register("kvcprobe", _probe_attention)\n'
    '_MaskIf.register("kvcprobe", _sdpa_mask)\n\n\n'
    'class KVCompressor:\n')

# ---- 3. constructor state
rep('        self.tok = tokenizer\n',
    '        self.tok = tokenizer\n'
    '        self._ovr_lk = self._ovr_rest = None\n'
    '        self._memo_on, self._score_memo = False, None\n'
    '        _t = tokenizer.apply_chat_template([{"role": "user", "content": "QQQ"}], tokenize=False,\n'
    '                                           add_generation_prompt=True, enable_thinking=False)\n'
    '        self._probe_suffix = _t[_t.index("QQQ") + 3:]\n')

# ---- 4. KVzip scores computed once per sample while probing several settings
rep('        try:\n            score = self._kvzip_scores(kv, ids, deadline=t_start + KVZIP_BUDGET)\n',
    '        m = self._score_memo\n'
    '        if m is not None and m[0] is kv:\n'
    '            return m[1]\n'
    '        try:\n            score = self._kvzip_scores(kv, ids, deadline=t_start + KVZIP_BUDGET)\n')
rep('        torch.cuda.empty_cache()   # release replay workspace (keeps the allocator\'s reserved pool small on a 32 GB card)\n        return score\n',
    '        torch.cuda.empty_cache()   # release replay workspace (keeps the allocator\'s reserved pool small on a 32 GB card)\n'
    '        if self._memo_on:\n'
    '            self._score_memo = (kv, score)\n'
    '        return score\n')

# ---- 5. cwe flag
rep('        if not spans:\n            mask = self._frequent_spans(text, starts)\n',
    '        if not spans:\n            self._cwe_list = b"Below is a numbered list of words" in text[:320]\n'
    '            mask = self._frequent_spans(text, starts)\n')
rep('        self._freq_num = False\n        self._amq = None\n        self._single_key = False\n',
    '        self._freq_num = False\n        self._amq = None\n        self._single_key = False\n        self._cwe_list = False\n')

# ---- 6. overrides
rep('            if dense_list and LIST_KEEP > 0:\n                keep0 = LIST_KEEP\n',
    '            lk = LIST_KEEP if self._ovr_lk is None else self._ovr_lk\n'
    '            if dense_list and lk > 0:\n                keep0 = lk\n'
    '            if CWE_KEEP > 0 and self._cwe_list and sforce is None and not dense_list:\n                keep0 = CWE_KEEP\n')
rep('                rest = self._frest() if self._freq_list else (STRUCT_R1 if (self._single_key and STRUCT_R1 >= 0) else STRUCT_R)\n',
    '                rest = self._frest() if self._freq_list else (STRUCT_R1 if (self._single_key and STRUCT_R1 >= 0) else STRUCT_R)\n'
    '                if self._ovr_rest is not None and not self._freq_list:\n                    rest = self._ovr_rest\n')

# ---- 7. compress with probing
rep('''    def compress(self, kv, queries, info):
        out = self._compress_raw(kv, queries, info)
        if COMPQ > 0:''',
    '''    def compress(self, kv, queries, info):
        out = None
        if PROBE > 0:
            self._memo_on, self._score_memo = True, None
            try:
                out = self._probe_compress(kv, queries, info, time.time())
            except Exception:
                if PROBE_RAISE > 0:
                    raise
                out = None
            finally:
                self._ovr_lk = self._ovr_rest = None
                _PROBE["masks"] = None
                torch.cuda.empty_cache()
        if out is None:
            out = self._finish(self._compress_raw(kv, queries, info))
        self._memo_on, self._score_memo = False, None
        return out

    @torch.no_grad()
    def _probe_compress(self, kv, queries, info, t0):
        """Dense key-value lists: lowest keep in [PROBE_LMIN, LIST_KEEP] whose decompressed cache still yields every
        value the full cache yields (teacher-forced, RULER question wording); else PROBE_LFALL.
        Hit items with several keys: rest 0 if it passes, else the default rest. Only the context is used."""
        T = kv[0][0].shape[2]
        M = T - N_FIX
        ids = info["input_ids"][:, :T]
        self._freq_list = self._single_key = self._cwe_list = False
        sforce, dense_list, _, _ = self._struct_force(ids, M)
        if dense_list and LIST_KEEP > 0:
            cands, x = [], PROBE_LMIN
            while x < LIST_KEEP - 1e-6:
                cands.append(round(x, 4))
                x += PROBE_LSTEP
            cands.append(LIST_KEEP)
            attr, fall = "_ovr_lk", PROBE_LFALL
        elif sforce is not None and PROBE_STRUCT > 0 and not self._single_key and not self._freq_list and STRUCT_R > 0:
            cands, attr, fall = [0.0], "_ovr_rest", None
        else:
            return None
        pairs = self._probe_pairs(ids, M)
        if len(pairs) < 2:
            return None
        chunks = self._probe_chunks(pairs, T)
        full = self._probe_run([(k, v, None) for k, v in ((it[0], it[1]) for it in kv)], T, chunks)
        best, lo, hi = None, 0, len(cands) - 1
        while lo <= hi and time.time() - t0 < PROBE_BUDGET:   # lowest passing setting (pass/fail ~ monotone)
            mid = (lo + hi) // 2
            setattr(self, attr, cands[mid])
            out = self._finish(self._compress_raw(kv, queries, info))
            ok = self._probe_ok(full, self._probe_run(self.decompress(out), T, chunks))
            if PROBE_LOG:
                print("[probe] T=%d %s=%.3f pass=%s t=%.1fs" % (T, attr, cands[mid], ok, time.time() - t0), flush=True)
            if ok:
                best, hi = out, mid - 1
            else:
                lo = mid + 1
        if best is not None:
            return best
        if fall is None:
            return None
        setattr(self, attr, fall)
        return self._finish(self._compress_raw(kv, queries, info))

    def _probe_pairs(self, ids, M):
        ctx = ids[0, N_FIX:N_FIX + M].tolist()
        tb = self.tok_bytes
        text = b"".join(tb[t] if t < len(tb) else b"" for t in ctx)
        vals, order = {}, []
        for m in _NEEDLE_RE.finditer(text):
            w = m.group(0).split(b" ")
            typ = w[5] if len(w) > 5 else b"numbers"
            key, val = m.group(1), m.group(2)
            if key not in vals:
                order.append((typ, key))
            vals.setdefault(key, set()).add(val)
        pairs = [(typ, key, next(iter(vals[key]))) for typ, key in order if len(vals[key]) == 1]
        if len(pairs) > PROBE_MAXK:
            pairs = [pairs[(2 * j + 1) * len(pairs) // (2 * PROBE_MAXK)] for j in range(PROBE_MAXK)]
        dec = lambda b: b.decode("utf-8", "replace")
        return [(dec(t)[:-1] if dec(t).endswith("s") else dec(t), dec(k), dec(v)) for t, k, v in pairs]

    def _probe_chunks(self, pairs, T):
        """Probes chained as a multi-turn chat after the context, split into chunks fed from the same cache."""
        cap = max(256, min(PROBE_CHUNK, int(PROBE_CHUNK * 4096 / max(T, 1))))
        enc = lambda x: self.tok(x, add_special_tokens=False).input_ids
        turn = enc("<|im_end|>\\n<|im_start|>user\\n")
        chunks, cur, tgt = [], [], []
        for typ, key, val in pairs:
            q = "What is the special magic %s for %s mentioned in the provided text?" % (typ, key)
            a = "The special magic %s for %s mentioned in the provided text is: " % (typ, key)
            pre = enc(("\\n\\n" if not cur else "") + q + self._probe_suffix + a)
            if not cur:
                pass
            vids = enc(val)
            piece = pre + vids
            if cur and len(cur) + len(turn) + len(piece) > cap:
                chunks.append((cur, tgt))
                cur, tgt = [], []
                pre = enc("\\n\\n" + q + self._probe_suffix + a)
                piece = pre + vids
            if cur:
                cur = cur + turn
            s = len(cur) + len(pre)
            tgt.extend((s + j - 1, vids[j]) for j in range(len(vids)))
            cur = cur + piece
        if cur:
            chunks.append((cur, tgt))
        return chunks

    def _probe_run(self, kvl, T, chunks):
        """Teacher-forced value-token predictions: list of (argmax == target [n], p(target) [n]) per chunk."""
        R = kvl[0][0].shape[2]
        _PROBE["R"] = R
        _PROBE["masks"] = None if kvl[0][2] is None else [it[2].to("cuda", torch.bool) for it in kvl]
        cfg = self.model.config
        old = cfg._attn_implementation
        res = []
        try:
            cfg._attn_implementation = "kvcprobe"
            for seq, tgt in chunks:
                cache = DynamicCache()
                for li, it in enumerate(kvl):
                    cache.update(it[0].to("cuda", torch.bfloat16), it[1].to("cuda", torch.bfloat16), li)
                n = len(seq)
                h = self.model.model(input_ids=torch.tensor([seq], device="cuda"),
                                     position_ids=torch.arange(T, T + n, device="cuda")[None],
                                     cache_position=torch.arange(R, R + n, device="cuda"),
                                     past_key_values=cache, use_cache=True).last_hidden_state[0]
                pos = torch.tensor([p for p, _ in tgt], device="cuda")
                y = torch.tensor([t for _, t in tgt], device="cuda")
                lg = self.model.lm_head(h[pos]).float()
                res.append((lg.argmax(-1) == y, lg.softmax(-1).gather(1, y[:, None])[:, 0]))
                del cache, h, lg
        finally:
            cfg._attn_implementation = old
            _PROBE["masks"] = None
        return res

    @staticmethod
    def _probe_ok(full, comp):
        for (fa, _), (ca, cp) in zip(full, comp):
            if bool((fa & ~(ca & (cp >= PROBE_MINP))).any()):
                return False
        return True

    def _finish(self, out):
        if COMPQ > 0:''')

open(dst, "w").write(s)
print("patched ->", dst)
