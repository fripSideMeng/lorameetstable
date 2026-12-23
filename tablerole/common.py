import json
import os
import random
import re

import numpy as np
import torch

import table_layout as TLY


SOURCES = {
    "t2d": {"cta": "cta_t2d_full", "cpa": "cpa_t2d_full"},
    "sotab_full": {"cta": "cta_sotab_full", "cpa": "cpa_sotab_full"},
}
TEST_TASKS = {
    "t2d": {"cta": "cta_mmtu", "cpa": "cpa_mmtu"},
    "sotab_full": {"cta": "cta", "cpa": "cpa"},
}
GOLD_KEY = {
    "t2d": {"cta": "DBpedia ontology class", "cpa": "DBpedia property"},
    "sotab_full": {"cta": "column type", "cpa": "property"},
}
PRED_KEYS = {
    "t2d": {"cta": ["DBpedia ontology class", "column type"],
            "cpa": ["DBpedia property", "property"]},
    "sotab_full": {"cta": ["column type"], "cpa": ["property"]},
}
TEST_PRED_KEYS = {
    "cta": ["column type"],
    "cpa": ["property"],
    "cta_mmtu": ["DBpedia ontology class", "column type"],
    "cpa_mmtu": ["DBpedia property", "property"],
}
TEST_GOLD_KEY = {
    "cta": "column type",
    "cpa": "property",
    "cta_mmtu": "DBpedia ontology class",
    "cpa_mmtu": "DBpedia property",
}
TASKS = ("cta", "cpa")
INVALID = "__invalid__"


def data_root():
    return os.environ.get("TABLEROLE_DATA", "data_prepared")


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def set_all_seeds(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def has_chat_template(tok):
    return getattr(tok, "chat_template", None) is not None


def _chat(tok, text, tokenize):
    return tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=tokenize,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_prompt(tok, text):
    if has_chat_template(tok):
        return _chat(tok, text, True)
    return tok(text, add_special_tokens=True)["input_ids"]


def render_prompt(tok, text):
    if not has_chat_template(tok):
        return text
    return _chat(tok, text, False)


def force_greedy_generation(model):
    cfg = model.generation_config
    cfg.do_sample = False
    cfg.num_beams = 1
    for attr, value in {"temperature": 1.0, "top_p": 1.0, "top_k": 50, "typical_p": 1.0,
                        "epsilon_cutoff": 0.0, "eta_cutoff": 0.0}.items():
        if hasattr(cfg, attr):
            setattr(cfg, attr, value)
    if hasattr(cfg, "min_p"):
        cfg.min_p = None


_CTA_TARGET_RE = re.compile(r"Target entity column:\s*(\S+)")
_CPA_HEAD_RE = re.compile(r"Head column:\s*(\S+)")
_CPA_TAIL_RE = re.compile(r"Tail column:\s*(\S+)")
_MD_TABLE_RE = re.compile(r"^\|.*(?:\n\|.*)*", re.M)
_SEP_CELL_RE = re.compile(r"^:?-+:?$")
_NULL_TOKENS = {"undefined", "null", "n/a", "none"}


def _md_cells(row):
    s = row
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return s.split("|")


def _named_col_empty(text, colname):
    tm = _MD_TABLE_RE.search(text)
    if not tm:
        return None
    rows = tm.group(0).split("\n")
    header = [c.strip() for c in _md_cells(rows[0])]
    if colname not in header:
        return None
    ci = header.index(colname)
    for r in rows[1:]:
        cs = _md_cells(r)
        if cs and all(_SEP_CELL_RE.match(c.strip()) for c in cs):
            continue
        if ci < len(cs):
            v = str(cs[ci]).strip()
            if v and v.lower() not in _NULL_TOKENS:
                return False
    return True


def target_is_empty(task, text):
    if task.startswith("cpa"):
        mh, mt = _CPA_HEAD_RE.search(text), _CPA_TAIL_RE.search(text)
        if not (mh and mt):
            return False
        return (_named_col_empty(text, mh.group(1)) is True
                or _named_col_empty(text, mt.group(1)) is True)
    m = _CTA_TARGET_RE.search(text)
    return bool(m) and _named_col_empty(text, m.group(1)) is True


def _label_of(task, source, row):
    if source == "sotab_full":
        return json.loads(row["target"])[GOLD_KEY[source][task]]
    return row["meta"]["label"]


def _label_coverage_sample(pool, budget, rng, label_of):
    by_label = {}
    for i, r in enumerate(pool):
        by_label.setdefault(label_of(r), []).append(i)
    if budget < len(by_label):
        raise ValueError(f"budget {budget} is below the {len(by_label)} distinct labels")
    chosen = set()
    for idxs in by_label.values():
        chosen.add(idxs[rng.randrange(len(idxs))])
    rest = [i for i in range(len(pool)) if i not in chosen]
    rng.shuffle(rest)
    for i in rest[: budget - len(chosen)]:
        chosen.add(i)
    out = [pool[i] for i in sorted(chosen)]
    rng.shuffle(out)
    return out


def build_train_rows(budget, seed, source, drop_empty_target):
    rng = random.Random(seed)
    pools = {}
    for task in TASKS:
        p = read_jsonl(f"{data_root()}/{SOURCES[source][task]}/train_pool.jsonl")
        if drop_empty_target:
            p = [r for r in p if not target_is_empty(task, r["input"])]
        rng.shuffle(p)
        pools[task] = p
    base, rem = divmod(budget, len(TASKS))
    rows = []
    for i, task in enumerate(TASKS):
        n = base + (1 if i < rem else 0)
        if len(pools[task]) < n:
            raise ValueError(f"{task} pool has {len(pools[task])} rows, needs {n}")
        rows += _label_coverage_sample(pools[task], n, random.Random(seed),
                                       lambda r, t=task: _label_of(t, source, r))
    random.Random(seed).shuffle(rows)
    return rows


def apply_table_first(rows):
    for r in rows:
        r["input"] = TLY.move_tables_first(r["input"])


def strip_thinking(text):
    if text is None:
        return ""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def extract_json(text):
    text = strip_thinking(text)
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    return None
    return None


def strict(x):
    return str(x).strip()


def loose(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())


def read_value(pred_obj, keys):
    if not isinstance(pred_obj, dict):
        return None
    for k in keys:
        if k in pred_obj:
            return pred_obj[k]
    vals = list(pred_obj.values())
    return vals[0] if len(vals) == 1 else None


def score(test_task, pred_obj, gold_obj, accept, n=strict):
    accepted = {n(a) for a in (accept or [])} or {n(gold_obj[TEST_GOLD_KEY[test_task]])}
    pred = read_value(pred_obj, TEST_PRED_KEYS[test_task])
    pred = n(pred) if pred is not None else None
    return int(pred in accepted)


def val_scorer_task(task, source):
    return TEST_TASKS[source][task] if source == "t2d" else task


def gold_and_pred_for_f1(task, source, pred_json, gold_json):
    gold = strict(gold_json.get(GOLD_KEY[source][task]))
    pred = INVALID
    if pred_json is not None:
        for k in PRED_KEYS[source][task]:
            v = pred_json.get(k)
            if v is not None:
                pred = strict(v)
                break
    return gold, pred


def macro_weighted_f1(golds, preds):
    from collections import Counter
    tp, fp, fn = Counter(), Counter(), Counter()
    support = Counter(golds)
    for g, p in zip(golds, preds):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    classes = [c for c in support if support[c] > 0]
    if not classes:
        return 0.0, 0.0
    f1 = {}
    for c in classes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    macro = sum(f1[c] for c in classes) / len(classes)
    tot = sum(support[c] for c in classes)
    weighted = sum(f1[c] * support[c] for c in classes) / tot
    return macro, weighted