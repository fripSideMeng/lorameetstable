import argparse
import glob
import json
import os
import random
import shutil

import numpy as np
import torch
from tqdm import tqdm
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)

import common as C
import roles as R


def _trim_user_prompt(user_prompt):
    lines = user_prompt.split("\n")
    tbl = [i for i, l in enumerate(lines) if l.lstrip().startswith("|")]
    if len(tbl) <= 3:
        return user_prompt, False
    del lines[tbl[-1]]
    return "\n".join(lines), True


def encode_example(tok, row, max_len):
    spec = R.role_spec(row["input"], row["task"])
    target_ids = tok(row["target"], add_special_tokens=False)["input_ids"]
    if tok.eos_token_id is not None:
        target_ids = target_ids + [tok.eos_token_id]
    user_prompt = row["input"]
    p_ids, p_role = R.tokens_role_ids(tok, C.render_prompt(tok, user_prompt), spec)
    trimmed = False
    while len(p_ids) + len(target_ids) > max_len:
        user_prompt, did = _trim_user_prompt(user_prompt)
        if not did:
            break
        p_ids, p_role = R.tokens_role_ids(tok, C.render_prompt(tok, user_prompt), spec)
        trimmed = True
    input_ids = p_ids + target_ids
    if len(input_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + target_ids
    role_ids = p_role + [R.ROLE_NONE] * len(target_ids)
    return input_ids, labels, role_ids, trimmed


class RoleDataset(torch.utils.data.Dataset):
    def __init__(self, enc):
        self.enc = enc

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, i):
        ids, lab, role = self.enc[i]
        return {"input_ids": ids, "labels": lab, "attention_mask": [1] * len(ids),
                "role_ids": role}


class RoleCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        m = max(len(b["input_ids"]) for b in batch)
        ii, ll, am, rr = [], [], [], []
        for b in batch:
            n = m - len(b["input_ids"])
            ii.append(b["input_ids"] + [self.pad_id] * n)
            ll.append(b["labels"] + [-100] * n)
            am.append(b["attention_mask"] + [0] * n)
            rr.append(b["role_ids"] + [R.ROLE_NONE] * n)
        return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll),
                "attention_mask": torch.tensor(am), "role_ids": torch.tensor(rr)}


@torch.no_grad()
def role_generate(model, tok, prompts, max_new_tokens, bs, task):
    dev = model.device
    pad_id = tok.pad_token_id
    seqs = []
    for i, c in enumerate(prompts):
        ids, role = R.tokens_role_ids(tok, C.render_prompt(tok, c), R.role_spec(c, task))
        seqs.append((i, ids, role))
    seqs.sort(key=lambda x: len(x[1]))
    outs = [None] * len(prompts)
    for s in tqdm(range(0, len(seqs), bs), desc=f"generate[{task}]", leave=False):
        chunk = seqs[s:s + bs]
        m = max(len(x[1]) for x in chunk)
        ii, am, rr = [], [], []
        for _, ids, role in chunk:
            n = m - len(ids)
            ii.append([pad_id] * n + ids)
            am.append([0] * n + [1] * len(ids))
            rr.append([R.ROLE_NONE] * n + role)
        input_ids = torch.tensor(ii, device=dev)
        R.set_role_ids(torch.tensor(rr, device=dev))
        try:
            gen = model.generate(input_ids=input_ids, attention_mask=torch.tensor(am, device=dev),
                                 max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=pad_id, use_cache=True)
        finally:
            R.clear_role_ids()
        for j, (idx, _, _) in enumerate(chunk):
            outs[idx] = tok.decode(gen[j][input_ids.shape[1]:], skip_special_tokens=True)
    return outs


class RoleTrainer(Trainer):
    def __init__(self, *a, gen_tok=None, source=None, val_max=1024, val_max_new_tokens=64,
                 gen_bs=8, defer_clear=False, table_first=False, val_seed=42, **kw):
        super().__init__(*a, **kw)
        self.defer_clear = defer_clear
        self.gen_tok = gen_tok
        self.source = source
        self.val_max_new_tokens = val_max_new_tokens
        self.gen_bs = gen_bs
        self.eval_history = []
        self.best_val_score = None
        self.best_state = None
        self.val_data = {}
        rng = random.Random(val_seed)
        for task in C.TASKS:
            rows = C.read_jsonl(f"{C.data_root()}/{C.SOURCES[source][task]}/val.jsonl")
            if val_max and len(rows) > val_max:
                rows = rng.sample(rows, val_max)
            if table_first:
                C.apply_table_first(rows)
            self.val_data[task] = rows

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        role_ids = inputs.pop("role_ids")
        defer = self.defer_clear and model.training
        R.set_role_ids(role_ids)
        try:
            out = model(**inputs)
        except Exception:
            R.clear_role_ids()
            raise
        if not defer:
            R.clear_role_ids()
        return (out.loss, out) if return_outputs else out.loss

    def training_step(self, model, inputs, *args, **kwargs):
        try:
            return super().training_step(model, inputs, *args, **kwargs)
        finally:
            if self.defer_clear:
                R.clear_role_ids()

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        tok = self.gen_tok
        was_training = self.model.training
        self.model.eval()
        prev_pad, prev_cache = tok.padding_side, self.model.config.use_cache
        tok.padding_side = "left"
        self.model.config.use_cache = True
        try:
            per = {}
            for task, rows in self.val_data.items():
                gens = role_generate(self.model, tok, [r["input"] for r in rows],
                                     self.val_max_new_tokens, self.gen_bs, task)
                st = C.val_scorer_task(task, self.source)
                correct, golds, preds = 0, [], []
                for r, g in zip(rows, gens):
                    pj = C.extract_json(g)
                    gj = json.loads(r["target"])
                    correct += C.score(st, pj, gj, r.get("accept"))
                    gold, pred = C.gold_and_pred_for_f1(task, self.source, pj, gj)
                    golds.append(gold)
                    preds.append(pred)
                macro, weighted = C.macro_weighted_f1(golds, preds)
                per[task] = {"macro_f1": macro, "weighted_f1": weighted,
                             "acc": correct / max(1, len(rows)), "n_val": len(rows)}
            val_score = float(np.mean([d["macro_f1"] for d in per.values()]))
            self.eval_history.append((val_score, per))
            if self.best_val_score is None or val_score > self.best_val_score:
                self.best_val_score = val_score
                self.best_state = R.gather_trainable_state(self.model)
            metrics = {f"{metric_key_prefix}_val_score": val_score}
            for task, d in per.items():
                for k, v in d.items():
                    metrics[f"{metric_key_prefix}_{task}_{k}"] = v
            self.log(metrics)
            return metrics
        finally:
            tok.padding_side = prev_pad
            self.model.config.use_cache = prev_cache
            if was_training:
                self.model.train()


class EpochEval(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_epoch_end(self, args, state, control, **kwargs):
        self.trainer.evaluate()
        return control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True, choices=sorted(C.SOURCES))
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--drop_empty_target", action="store_true")
    ap.add_argument("--init_qkv_adapter", default=None)
    ap.add_argument("--table_first", action="store_true")
    ap.add_argument("--max_seq_len", type=int, required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--micro_bs", type=int, required=True)
    ap.add_argument("--grad_accum", type=int, required=True)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--attn_impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--val_max", type=int, default=1024)
    ap.add_argument("--val_max_new_tokens", type=int, default=64)
    ap.add_argument("--gen_bs", type=int, default=8)
    ap.add_argument("--log_steps", type=int, default=100)
    ap.add_argument("--grad_checkpointing", action="store_true")
    args = ap.parse_args()

    C.set_all_seeds(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    rows = C.build_train_rows(args.budget, args.seed, args.source, args.drop_empty_target)
    if args.table_first:
        C.apply_table_first(rows)

    enc, dropped, trimmed = [], 0, 0
    role_totals = {n: 0 for n in R.ROLE_NAMES.values()}
    n_tokens = n_supervised = 0
    for r in tqdm(rows, desc="encode"):
        e = encode_example(tok, r, args.max_seq_len)
        if e is None:
            dropped += 1
            continue
        ids, lab, role, was = e
        enc.append((ids, lab, role))
        trimmed += int(was)
        n_tokens += len(ids)
        n_supervised += sum(1 for x in lab if x != -100)
        for k, v in R.role_id_counts(role).items():
            role_totals[k] += v
    print(f"[data] requested={len(rows)} used={len(enc)} trimmed_to_max_len={trimmed} "
          f"dropped_over_len={dropped} tokens={n_tokens} supervised={n_supervised}")
    print(f"[roles] token counts {role_totals}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_impl,
        device_map={"": 0})
    C.force_greedy_generation(model)
    model.config.use_cache = False
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    for p in model.parameters():
        p.requires_grad = False
    patched = R.patch_model(model, args.lora_r, args.lora_alpha, args.lora_dropout)
    qkv_init = None
    if args.init_qkv_adapter:
        qkv_init = R.init_from_struct_adapter(model, args.init_qkv_adapter, args.lora_r,
                                              args.lora_alpha)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] trainable parameters {n_trainable:,}")

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_bs, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        bf16=True, tf32=True, optim="adamw_torch_fused",
        logging_steps=args.log_steps, report_to=[], seed=args.seed,
        eval_strategy="no", save_strategy="no",
        label_names=["labels"], remove_unused_columns=False)
    trainer = RoleTrainer(
        model=model, args=targs, train_dataset=RoleDataset(enc),
        data_collator=RoleCollator(tok.pad_token_id),
        gen_tok=tok, source=args.source, val_max=args.val_max,
        val_max_new_tokens=args.val_max_new_tokens, gen_bs=args.gen_bs,
        defer_clear=bool(args.grad_checkpointing), table_first=args.table_first)
    trainer.add_callback(EpochEval(trainer))
    trainer.train()

    best_idx = max(range(len(trainer.eval_history)), key=lambda i: trainer.eval_history[i][0])
    if trainer.best_state is not None:
        R.scatter_trainable_state(model, trainer.best_state)

    config = {
        "pipeline": "role_low_rank",
        "source": args.source,
        "seed": args.seed,
        "drop_empty_target": bool(args.drop_empty_target),
        "table_first": bool(args.table_first),
        "lora_r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout,
        "target_modules": patched["target_modules"],
        "role_modules": patched["role_modules"],
        "role_vector_names": list(R.ROLE_VECTOR_NAMES),
        "qkv_init": qkv_init,
        "model": args.model,
    }
    R.save_role_adapter(model, args.out, config)
    tok.save_pretrained(args.out)
    for ck in glob.glob(f"{args.out}/checkpoint-*"):
        shutil.rmtree(ck, ignore_errors=True)
    with open(f"{args.out}/train_manifest.json", "w") as f:
        json.dump({**config, "budget": args.budget, "n_requested": len(rows),
                   "n_used": len(enc), "trimmed_to_max_len": trimmed,
                   "dropped_over_len": dropped, "train_tokens_total": n_tokens,
                   "train_supervised_tokens_total": n_supervised,
                   "role_token_totals": role_totals, "n_trainable": n_trainable,
                   "best_epoch_index": best_idx,
                   "best_val_score": trainer.eval_history[best_idx][0],
                   "best_val_per_task": trainer.eval_history[best_idx][1],
                   "train_ids": [r["id"] for r in rows], "args": vars(args)}, f, indent=2)
    print(f"[stage2] saved {args.out}")


if __name__ == "__main__":
    main()