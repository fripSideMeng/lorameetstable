import collections
import hashlib
import json
import random
import re

import table_layout as TLY

SLUG = "structrel"

LABEL_ROW = "same_row"
LABEL_COL = "same_column"
LABEL_NEITHER = "neither"
LABELS = (LABEL_ROW, LABEL_COL, LABEL_NEITHER)

INSTRUCTION = (
    "You are given a table. Below the table are two cell values taken from it; each of the two "
    "values occurs exactly once in the table.\n\n"
    "Your task is to decide how the two values are positioned in the table: whether they come "
    "from the SAME row, from the SAME column, or from neither.\n\n"
    "No explanation and return the final answer as a JSON object, {\"label\": \"<LABEL>\"}, "
    "where \"<LABEL>\" is \"" + LABEL_ROW + "\" if the two values are in the same row, \""
    + LABEL_COL + "\" if the two values are in the same column, or \"" + LABEL_NEITHER
    + "\" if they share neither a row nor a column."
)

_SEP_CELL_RE = re.compile(r"^\s*:?-{2,}:?\s*$")
_TABLE_FIRST = False


def set_table_first(on):
    global _TABLE_FIRST
    _TABLE_FIRST = bool(on)


def norm_value(v):
    return " ".join(str(v).split()).lower()


def md_cells(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return s.split("|")


def _is_separator(line, ncols):
    cells = md_cells(line)
    return len(cells) == ncols and all(_SEP_CELL_RE.match(c) for c in cells)


def find_tables(text):
    lines = text.split("\n")
    tables = []
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            j += 1
        block = lines[i:j]
        i = j
        if len(block) >= 3 and _is_separator(block[1], len(md_cells(block[0]))):
            tables.append((block[0], block[1], block[2:]))
    return tables


def parse_table(header_line, sep_line, data_lines):
    header = [c.strip() for c in md_cells(header_line)]
    rows, kept_lines = [], []
    for ln in data_lines:
        cells = md_cells(ln)
        if len(cells) != len(header):
            continue
        rows.append([c.strip() for c in cells])
        kept_lines.append(ln)
    block_text = "\n".join([header_line, sep_line] + kept_lines)
    return block_text, header, rows, kept_lines


def table_hash(block_text):
    return hashlib.sha1(block_text.encode("utf-8", "replace")).hexdigest()


def build_prompt(block_text, value_a, value_b):
    text = (f"{INSTRUCTION}\n\n"
            f"Table:\n{block_text}\n\n"
            f"Value A: {value_a}\n"
            f"Value B: {value_b}\n")
    if _TABLE_FIRST:
        text = TLY.move_tables_first(text)
    return text


def target_for(label):
    return json.dumps({"label": label})


def max_target_tokens(tok):
    n = max(len(tok(target_for(lab), add_special_tokens=False)["input_ids"]) for lab in LABELS)
    return n + (1 if tok.eos_token_id is not None else 0)


def pick_triple(block_text, header, rows):
    ncols = len(header)
    if ncols < 2 or len(rows) < 2:
        return None, "too_small"
    counts = collections.Counter()
    for c in header:
        counts[norm_value(c)] += 1
    for row in rows:
        for c in row:
            counts[norm_value(c)] += 1

    def eligible(r, c):
        n = norm_value(rows[r][c])
        return bool(n) and counts[n] == 1

    good = {c: [r for r in range(len(rows)) if eligible(r, c)] for c in range(ncols)}
    cands = []
    for ca in range(ncols):
        if len(good[ca]) < 2:
            continue
        gset_a = set(good[ca])
        for cb in range(ncols):
            if cb == ca or len(good[cb]) < 2:
                continue
            inter = [r for r in good[cb] if r in gset_a]
            if inter:
                cands.append((ca, cb, tuple(inter)))
    if not cands:
        return None, "no_unambiguous_triple"
    seed = int.from_bytes(
        hashlib.blake2b(block_text.encode("utf-8", "replace"), digest_size=8).digest(), "big")
    rng = random.Random(seed)
    ca, cb, pos_rows = cands[rng.randrange(len(cands))]
    r_pos = pos_rows[rng.randrange(len(pos_rows))]
    a_rest = [r for r in good[ca] if r != r_pos]
    b_rest = [r for r in good[cb] if r != r_pos]
    r2 = a_rest[rng.randrange(len(a_rest))]
    r_neg = b_rest[rng.randrange(len(b_rest))]
    return (ca, cb, r_pos, r2, r_neg), None


def _worst_case_values(rows, k):
    cells = sorted((c for r in rows[:k] for c in r), key=len, reverse=True)
    if not cells:
        return "", ""
    if len(cells) == 1:
        return cells[0], cells[0]
    return cells[0], cells[1]


def _fits(header_line, sep_line, kept_lines, rows, k, encode, max_len, reserve):
    va, vb = _worst_case_values(rows, k)
    block = "\n".join([header_line, sep_line] + kept_lines[:k])
    return len(encode(build_prompt(block, va, vb))) + reserve <= max_len


def fit_rows(header_line, sep_line, kept_lines, rows, encode, max_len, reserve):
    n = len(rows)
    if n == 0 or _fits(header_line, sep_line, kept_lines, rows, n, encode, max_len, reserve):
        return n
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _fits(header_line, sep_line, kept_lines, rows, mid, encode, max_len, reserve):
            lo = mid
        else:
            hi = mid
    return lo


def synthesize(src_row, encode, max_len, reserve):
    tables = find_tables(src_row["input"])
    if not tables:
        return None, "no_table"
    parsed = [parse_table(h, s, d) for h, s, d in tables]
    parsed.sort(key=lambda t: -len(t[2]))
    block_text, header, rows, kept_lines = parsed[0]
    if len(header) < 2:
        return None, "single_column"
    if len(rows) < 2:
        return None, "too_few_rows"
    header_line, sep_line = block_text.split("\n")[:2]
    k = fit_rows(header_line, sep_line, kept_lines, rows, encode, max_len, reserve)
    if k < 2:
        return None, "too_long"
    while True:
        if k < len(rows):
            block_text = "\n".join([header_line, sep_line] + kept_lines[:k])
            rows, kept_lines = rows[:k], kept_lines[:k]
        got, reason = pick_triple(block_text, header, rows)
        if got is None:
            return None, reason
        ca, cb, r_pos, r2, r_neg = got
        va = rows[r_pos][ca]
        b_row, b_col, b_neg = rows[r_pos][cb], rows[r2][ca], rows[r_neg][cb]
        if all(len(encode(build_prompt(block_text, va, vb))) + reserve <= max_len
               for vb in (b_row, b_col, b_neg)):
            break
        k -= 1
        if k < 2:
            return None, "too_long"
    th = table_hash(block_text)
    out = []
    for label, vb in ((LABEL_ROW, b_row), (LABEL_COL, b_col), (LABEL_NEITHER, b_neg)):
        out.append({
            "id": f"{SLUG}-{th[:12]}-{label}",
            "task": SLUG,
            "input": build_prompt(block_text, va, vb),
            "target": target_for(label),
            "meta": {"table_sha1": th, "src_task": src_row.get("task"),
                     "src_id": src_row.get("id"), "label": label},
        })
    return out, None


def synthesize_pool(src_rows, encode, max_len, reserve):
    seen = set()
    stats = collections.Counter()
    out = []
    for r in src_rows:
        stats["src_rows"] += 1
        triple, reason = synthesize(r, encode, max_len, reserve)
        if triple is None:
            stats[f"skip_{reason}"] += 1
            continue
        th = triple[0]["meta"]["table_sha1"]
        if th in seen:
            stats["skip_duplicate_table"] += 1
            continue
        seen.add(th)
        out.extend(triple)
        stats["tables_used"] += 1
    stats["examples"] = len(out)
    return out, dict(stats)


def verify_rows(rows):
    bad = 0
    for r in rows:
        text = r["input"]
        tables = find_tables(text)
        if len(tables) != 1:
            bad += 1
            continue
        _, _, grid, _ = parse_table(*tables[0])
        va = text.split("\nValue A: ", 1)[1].split("\n", 1)[0]
        vb = text.split("\nValue B: ", 1)[1].split("\n", 1)[0]
        pos = []
        for v in (va, vb):
            hits = [(ri, ci) for ri, row in enumerate(grid) for ci, c in enumerate(row)
                    if norm_value(c) == norm_value(v)]
            if len(hits) == 1:
                pos.append(hits[0])
        if len(pos) != 2 or pos[0] == pos[1]:
            bad += 1
            continue
        want = (LABEL_ROW if pos[0][0] == pos[1][0]
                else LABEL_COL if pos[0][1] == pos[1][1] else LABEL_NEITHER)
        if want != json.loads(r["target"])["label"]:
            bad += 1
    if bad:
        raise SystemExit(f"{bad}/{len(rows)} structural examples failed gold re-derivation")
    return {"checked": len(rows)}