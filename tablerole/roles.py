import json
import math
import os
import re
from pathlib import Path

import torch
import torch.nn as nn


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ROLE_MODULES = ["k_proj", "v_proj"]
ADAPTER_DTYPE = torch.float32

ROLE_NONE = 0
ROLE_CTA_CONTEXT = 1
ROLE_CTA_TARGET = 2
ROLE_CPA_CONTEXT = 3
ROLE_CPA_HEAD = 4
ROLE_CPA_TAIL = 5

ROLE_VECTOR_NAMES = ("cta_context", "cta_target", "cpa_context", "cpa_head", "cpa_tail")
N_ROLE_VECTORS = len(ROLE_VECTOR_NAMES)
N_ROLES = N_ROLE_VECTORS + 1

ROLE_NAMES = {ROLE_NONE: "none"}
ROLE_NAMES.update({i + 1: n for i, n in enumerate(ROLE_VECTOR_NAMES)})
ROLE_IDS = {n: i for i, n in ROLE_NAMES.items()}

ROLE_RANK = {ROLE_NONE: 0}
ROLE_RANK.update({ROLE_IDS[n]: (1 if n.endswith("_context") else 2) for n in ROLE_VECTOR_NAMES})


def task_key(task):
    t = str(task).lower()
    if t.startswith("cta"):
        return "cta"
    if t.startswith("cpa"):
        return "cpa"
    raise ValueError(f"no role vocabulary for task {task!r}")


class _RoleCtx:
    role_full = None
    cur_role = None


CTX = _RoleCtx()


def set_role_ids(role_full):
    if role_full.dim() != 2:
        raise ValueError(f"role ids must be [B, T], got {tuple(role_full.shape)}")
    if role_full.numel() and (int(role_full.max()) >= N_ROLES or int(role_full.min()) < 0):
        raise ValueError("role id out of range")
    CTX.role_full = role_full
    CTX.cur_role = None


def clear_role_ids():
    CTX.role_full = None
    CTX.cur_role = None


def _role_prehook(module, args, kwargs):
    if CTX.role_full is None:
        CTX.cur_role = None
        return
    input_ids = kwargs.get("input_ids", None)
    if input_ids is None and args:
        input_ids = args[0]
    if input_ids is None:
        CTX.cur_role = CTX.role_full
        return
    seq_len = input_ids.shape[1]
    dev = CTX.role_full.device
    cp = kwargs.get("cache_position", None)
    cp = torch.arange(seq_len, device=dev) if cp is None else cp.to(dev)
    stored_t = CTX.role_full.shape[1]
    idx = cp.clamp(max=stored_t - 1)
    valid = (cp < stored_t).long()
    CTX.cur_role = CTX.role_full[:, idx] * valid


class RoleLowRankLinear(nn.Module):
    def __init__(self, base, r, alpha, dropout, use_role=True):
        super().__init__()
        self.use_role = bool(use_role)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base.in_features, base.out_features
        self.in_features = in_f
        self.out_features = out_f
        self.r = r
        self.scaling = alpha / r
        self.lora_dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        dev = base.weight.device
        self.lora_A = nn.Linear(in_f, r, bias=False)
        self.lora_B = nn.Linear(r, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.lora_A.to(dev, ADAPTER_DTYPE)
        self.lora_B.to(dev, ADAPTER_DTYPE)
        if self.use_role:
            self.role_vec = nn.Parameter(
                torch.zeros(N_ROLE_VECTORS, r, device=dev, dtype=ADAPTER_DTYPE))
        else:
            self.register_parameter("role_vec", None)

    def role_table(self):
        zero = self.role_vec.new_zeros(1, self.role_vec.shape[1])
        return torch.cat([zero, self.role_vec], dim=0)

    def forward(self, x):
        out = self.base(x)
        out_dtype = out.dtype
        z = self.lora_A(self.lora_dropout(x).to(self.lora_A.weight.dtype))
        role = CTX.cur_role
        if role is not None and self.use_role:
            if role.shape[0] != z.shape[0] or role.shape[1] != z.shape[1]:
                raise RuntimeError("role ids do not match the hidden states")
            z = z + self.role_table().to(z.dtype)[role]
        return out + (self.lora_B(z) * self.scaling).to(out_dtype)

    def trainable_state_dict(self):
        sd = {"lora_A.weight": self.lora_A.weight.detach().cpu(),
              "lora_B.weight": self.lora_B.weight.detach().cpu()}
        if self.use_role:
            sd["role_vec"] = self.role_vec.detach().cpu()
        return sd

    def load_trainable(self, sd):
        def _copy(dst, key):
            w = sd[key]
            if tuple(w.shape) != tuple(dst.shape):
                raise RuntimeError(f"shape mismatch for {key}")
            dst.data.copy_(w.to(dst.device, dst.dtype))
        _copy(self.lora_A.weight, "lora_A.weight")
        _copy(self.lora_B.weight, "lora_B.weight")
        if self.use_role:
            _copy(self.role_vec, "role_vec")


def _set_submodule(root, dotted, new):
    parent = root
    parts = dotted.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def patch_model(model, r, alpha, dropout, target_modules=None, role_modules=None):
    mods = list(target_modules or TARGET_MODULES)
    rmods = list(ROLE_MODULES if role_modules is None else role_modules)
    if any(m not in mods for m in rmods):
        raise ValueError(f"role_modules {rmods} must be a subset of target_modules {mods}")
    targets = [(name, m) for name, m in model.named_modules()
               if isinstance(m, nn.Linear) and name.split(".")[-1] in mods]
    if not targets:
        raise RuntimeError(f"no modules matched {mods}")
    for name, m in targets:
        use_role = name.split(".")[-1] in rmods
        _set_submodule(model, name, RoleLowRankLinear(m, r, alpha, dropout, use_role=use_role))
    model._role_hook = model.register_forward_pre_hook(_role_prehook, with_kwargs=True)
    return {"target_modules": mods, "role_modules": rmods}


_QKV_MODULES = ("q_proj", "k_proj", "v_proj")


def init_from_struct_adapter(model, adapter_dir, r, alpha):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    src_mods = set(cfg.get("target_modules") or ())
    if not src_mods or not src_mods <= set(_QKV_MODULES):
        raise SystemExit(f"stage-1 adapter target_modules={sorted(src_mods)} must be q/k/v only")
    if cfg.get("r") != r or cfg.get("lora_alpha") != alpha:
        raise SystemExit("stage-1 adapter r / lora_alpha differ from this run")
    from safetensors.torch import load_file
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    patched = {n: m for n, m in model.named_modules() if isinstance(m, RoleLowRankLinear)}
    plan, copied = [], set()
    for k, v in sd.items():
        which = "lora_A" if "lora_A" in k else "lora_B"
        path = k.split(f".{which}.")[0]
        for pre in ("base_model.model.", "base_model."):
            if path.startswith(pre):
                path = path[len(pre):]
                break
        mod = patched.get(path)
        if mod is None:
            raise SystemExit(f"stage-1 tensor {k} has no matching module")
        dst = getattr(mod, which).weight
        if tuple(dst.shape) != tuple(v.shape):
            raise SystemExit(f"stage-1 tensor {k} has shape {tuple(v.shape)}")
        plan.append((dst, v))
        copied.add(f"{path}.{which}")
    want = {f"{n}.{w}" for n in patched for w in ("lora_A", "lora_B")
            if any(n.endswith(f".{m}") for m in src_mods)}
    if want - copied:
        raise SystemExit(f"{len(want - copied)} stage-1 LoRA tensors are missing")
    with torch.no_grad():
        for dst, v in plan:
            dst.copy_(v.to(dst.dtype))
    return {"init_qkv_adapter": os.path.abspath(adapter_dir),
            "structural_target_modules": sorted(src_mods), "tensors_copied": len(plan)}


def gather_trainable_state(model):
    state = {}
    for name, m in model.named_modules():
        if isinstance(m, RoleLowRankLinear):
            for k, v in m.trainable_state_dict().items():
                state[f"{name}.{k}"] = v
    return state


def scatter_trainable_state(model, state):
    by_mod = {}
    for full_k, v in state.items():
        if full_k.endswith(".role_vec"):
            mod_name, leaf = full_k[: -len(".role_vec")], "role_vec"
        else:
            mod_name = full_k.rsplit(".", 2)[0]
            leaf = full_k[len(mod_name) + 1:]
        by_mod.setdefault(mod_name, {})[leaf] = v
    for name, m in model.named_modules():
        if isinstance(m, RoleLowRankLinear) and name in by_mod:
            m.load_trainable(by_mod[name])


def save_role_adapter(model, out_dir, config):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(gather_trainable_state(model), out / "role_low_rank.pt")
    with open(out / "role_low_rank_config.json", "w") as f:
        json.dump(config, f, indent=2)


def load_role_adapter(model, adapter_dir):
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "role_low_rank_config.json").read_text())
    if list(cfg.get("role_vector_names") or ()) != list(ROLE_VECTOR_NAMES):
        raise RuntimeError("adapter role vocabulary differs from this code")
    patch_model(model, cfg["lora_r"], cfg["lora_alpha"], cfg.get("lora_dropout", 0.0),
                target_modules=cfg.get("target_modules"), role_modules=cfg.get("role_modules"))
    state = torch.load(adapter_dir / "role_low_rank.pt", map_location="cpu")
    scatter_trainable_state(model, state)
    return cfg


class RoleSpec:
    __slots__ = ("task", "name_to_role", "context_role", "allowed")

    def __init__(self, task, name_to_role, context_role):
        self.task = task
        self.name_to_role = dict(name_to_role)
        self.context_role = context_role
        self.allowed = frozenset((ROLE_NONE, context_role, *name_to_role.values()))


_CTA_TARGET_RE = re.compile(r"Target entity column:\s*(\S+)")
_CPA_HEAD_RE = re.compile(r"Head column:\s*(\S+)")
_CPA_TAIL_RE = re.compile(r"Tail column:\s*(\S+)")


def role_spec(user_prompt, task):
    t = task_key(task)
    if t == "cta":
        m = _CTA_TARGET_RE.search(user_prompt)
        names = {m.group(1).strip(): ROLE_CTA_TARGET} if m else {}
        return RoleSpec("cta", names, ROLE_CTA_CONTEXT)
    head = _CPA_HEAD_RE.search(user_prompt)
    tail = _CPA_TAIL_RE.search(user_prompt)
    names = {}
    if head:
        names[head.group(1).strip()] = ROLE_CPA_HEAD
    if tail:
        tn = tail.group(1).strip()
        if tn in names:
            raise ValueError(f"column {tn!r} is declared as both head and tail")
        names[tn] = ROLE_CPA_TAIL
    return RoleSpec("cpa", names, ROLE_CPA_CONTEXT)


def _is_separator_line(line):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return len(cells) > 0 and all(c != "" and set(c) <= set("-: ") for c in cells)


def scan_table_columns(text):
    n = len(text)
    col = [0] * n
    content = [False] * n
    lines = text.splitlines(keepends=True)
    offs, p = [], 0
    for ln in lines:
        offs.append(p)
        p += len(ln)
    is_tbl = [ln.strip().startswith("|") for ln in lines]
    header_cell_text = {}
    content_cols = set()
    i = 0
    while i < len(lines):
        if not is_tbl[i]:
            i += 1
            continue
        j = i
        while j < len(lines) and is_tbl[j]:
            j += 1
        row_ctr = 0
        for k in range(i, j):
            ln, base = lines[k], offs[k]
            sep = _is_separator_line(ln)
            if not sep:
                row_ctr += 1
            is_header_row = (not sep) and row_ctr == 1
            c_idx = 0
            for t, ch in enumerate(ln):
                g = base + t
                if ch == "\n":
                    continue
                if ch == "|":
                    col[g] = max(1, c_idx)
                    c_idx += 1
                    continue
                if sep:
                    col[g] = max(1, c_idx)
                    continue
                col[g] = c_idx
                if is_header_row and c_idx >= 1:
                    header_cell_text.setdefault(c_idx, []).append(ch)
                if c_idx >= 1 and not ch.isspace():
                    content[g] = True
                    content_cols.add(c_idx)
        i = j
    headers = {c: "".join(chars).strip() for c, chars in header_cell_text.items()}
    return col, content, headers, content_cols


def char_role_ids(text, spec):
    col, content, headers, content_cols = scan_table_columns(text)
    col_role = {c: spec.name_to_role.get(headers.get(c, ""), spec.context_role)
                for c in content_cols}
    role = [ROLE_NONE] * len(text)
    for g in range(len(text)):
        if content[g]:
            r = col_role.get(col[g])
            if r is not None:
                role[g] = r
    return role


def _span_role(span):
    best, best_rank = ROLE_NONE, 0
    for r in span:
        k = ROLE_RANK[r]
        if k > best_rank:
            best, best_rank = r, k
    return best


def tokens_role_ids(tok, text, spec):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    cmap = char_role_ids(text, spec)
    roles = [_span_role(cmap[a:b]) if b > a else ROLE_NONE for (a, b) in offs]
    if set(roles) - spec.allowed:
        raise RuntimeError(f"role construction produced ids outside task {spec.task!r}")
    return ids, roles


def role_id_counts(role_ids):
    return {name: sum(1 for r in role_ids if r == rid) for rid, name in ROLE_NAMES.items()}