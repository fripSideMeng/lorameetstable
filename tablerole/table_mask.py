import torch
import torch.nn as nn

import table_layout as TLY

R_PAD, R_PRE, R_TABLE, R_POST = -1, 0, 1, 2


def _table_char_span(content, templated):
    for cand in (content, str(content).strip()):
        base = templated.rfind(cand)
        if base < 0:
            continue
        span = TLY.find_markdown_table_span(cand)
        if span is None:
            return None
        return base + span[0], base + span[1]
    return None


def build_regions(tok, content, rendered, expect_ids):
    enc = tok(rendered, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if list(ids) != list(expect_ids):
        raise RuntimeError("region tokenization does not reproduce the prompt tokenization")
    span = _table_char_span(content, rendered)
    if span is None:
        return [R_PRE] * len(ids)
    t0, t1 = span
    out = []
    for (a, b) in offs:
        if b <= a:
            b = a + 1
        if b <= t0:
            out.append(R_PRE)
        elif a >= t1:
            out.append(R_POST)
        else:
            out.append(R_TABLE)
    return out


class _Ctx:
    mask_full = None
    cur = None


CTX = _Ctx()


def set_table_mask_from_regions(region_ids):
    CTX.mask_full = torch.as_tensor(region_ids) == R_TABLE
    CTX.cur = None


def _slice_prehook(module, args, kwargs):
    if CTX.mask_full is None:
        return None
    cp = kwargs.get("cache_position", None)
    ids = kwargs.get("input_ids", None)
    if ids is None and args:
        ids = args[0]
    t = CTX.mask_full.shape[1]
    if cp is None:
        n = int(ids.shape[1]) if ids is not None else t
        cp = torch.arange(n, device=CTX.mask_full.device)
    cp = cp.to(CTX.mask_full.device).long()
    idx = cp.clamp(max=t - 1)
    CTX.cur = CTX.mask_full[:, idx] & (cp < t)
    return None


def _hook(module, args, kwargs, output):
    cur = CTX.cur
    if cur is None:
        raise RuntimeError("no table mask is installed for this forward")
    return output * cur.to(device=output.device, dtype=output.dtype).unsqueeze(-1)


def attach(model):
    mods = []
    for name, mod in model.named_modules():
        parts = name.split(".")
        if len(parts) >= 2 and parts[-2] == "lora_B" and isinstance(mod, nn.Linear):
            mods.append(mod)
    if not mods:
        raise RuntimeError("no PEFT lora_B modules found")
    for m in mods:
        m.register_forward_hook(_hook, with_kwargs=True)
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    hosts = [model] if inner is model else [model, inner]
    for h in hosts:
        h.register_forward_pre_hook(_slice_prehook, with_kwargs=True)
    return len(mods)