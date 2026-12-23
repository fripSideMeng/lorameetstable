import argparse
import collections
import glob
import json
import os
import random
import shutil

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

import common as C
import structrel as STR
import table_mask as TM


class StructDataset(torch.utils.data.Dataset):
    def __init__(self, enc):
        self.enc = enc

    def __len__(self):
        return len(self.enc)

    def __getitem__(self, i):
        ids, lab, reg = self.enc[i]
        return {"input_ids": ids, "labels": lab, "attention_mask": [1] * len(ids),
                "region_ids": reg}


class StructCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        m = max(len(b["input_ids"]) for b in batch)
        ii, ll, am, gg = [], [], [], []
        for b in batch:
            n = m - len(b["input_ids"])
            ii.append(b["input_ids"] + [self.pad_id] * n)
            ll.append(b["labels"] + [-100] * n)
            am.append(b["attention_mask"] + [0] * n)
            gg.append(b["region_ids"] + [TM.R_PAD] * n)
        return {"input_ids": torch.tensor(ii), "labels": torch.tensor(ll),
                "attention_mask": torch.tensor(am),
                "region_ids": torch.tensor(gg, dtype=torch.long)}


class TableMaskTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        TM.set_table_mask_from_regions(inputs.pop("region_ids"))
        return super().compute_loss(model, inputs, return_outputs=return_outputs, **kw)


def encode_struct_example(tok, row, max_len):
    target_ids = tok(row["target"], add_special_tokens=False)["input_ids"]
    if tok.eos_token_id is not None:
        target_ids = target_ids + [tok.eos_token_id]
    prompt_ids = C.encode_prompt(tok, row["input"])
    if len(prompt_ids) + len(target_ids) > max_len:
        raise SystemExit(f"{row['id']} exceeds max_seq_len after the row fit")
    regions = TM.build_regions(tok, row["input"], C.render_prompt(tok, row["input"]),
                               expect_ids=prompt_ids)
    ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    regions = regions + [TM.R_POST] * len(target_ids)
    if not any(g == TM.R_TABLE for g in regions):
        raise SystemExit(f"{row['id']} has no table tokens")
    return ids, labels, regions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", required=True, choices=sorted(C.SOURCES))
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--drop_empty_target", action="store_true")
    ap.add_argument("--struct_modules", nargs="+", required=True,
                    choices=["q_proj", "k_proj", "v_proj"])
    ap.add_argument("--table_first", action="store_true")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--micro_bs", type=int, required=True)
    ap.add_argument("--grad_accum", type=int, required=True)
    ap.add_argument("--max_seq_len", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_steps", type=int, default=20)
    ap.add_argument("--attn_impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    ap.add_argument("--grad_checkpointing", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    args = ap.parse_args()

    C.set_all_seeds(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    STR.set_table_first(args.table_first)

    src = C.build_train_rows(args.budget, args.seed, args.source, args.drop_empty_target)
    rows, stats = STR.synthesize_pool(
        src, encode=lambda t: C.encode_prompt(tok, t), max_len=args.max_seq_len,
        reserve=STR.max_target_tokens(tok))
    random.Random(args.seed).shuffle(rows)
    STR.verify_rows(rows)
    labels = collections.Counter(json.loads(r["target"])["label"] for r in rows)
    print(f"[stage1] {stats} labels={dict(labels)}")

    enc = [encode_struct_example(tok, r, args.max_seq_len) for r in rows]
    n_tok = sum(len(e[0]) for e in enc)
    n_table = sum(sum(1 for g in e[2] if g == TM.R_TABLE) for e in enc)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_impl,
        device_map={"": 0})
    C.force_greedy_generation(model)
    model.config.use_cache = False
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=list(args.struct_modules))
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    n_hooked = TM.attach(model)

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        tf32=True,
        optim="adamw_torch_fused",
        logging_steps=args.log_steps,
        report_to=[],
        seed=args.seed,
        eval_strategy="no",
        save_strategy="no",
        label_names=["labels"],
        remove_unused_columns=False,
    )
    trainer = TableMaskTrainer(model=model, args=targs, train_dataset=StructDataset(enc),
                               data_collator=StructCollator(tok.pad_token_id))
    trainer.train()

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    for ck in glob.glob(f"{args.out}/checkpoint-*"):
        shutil.rmtree(ck, ignore_errors=True)

    hist = [h for h in trainer.state.log_history if "loss" in h]
    with open(f"{args.out}/struct_manifest.json", "w") as f:
        json.dump({
            "target_modules": list(args.struct_modules),
            "table_first": bool(args.table_first),
            "build_stats": stats,
            "label_counts": dict(labels),
            "n_train_examples": len(enc),
            "n_train_tokens": n_tok,
            "n_table_tokens": n_table,
            "n_lora_B_masked": n_hooked,
            "train_table_sha1": sorted({r["meta"]["table_sha1"] for r in rows}),
            "train_loss_history": hist,
            "args": vars(args),
        }, f, indent=2)
    print(f"[stage1] saved {args.out}")


if __name__ == "__main__":
    main()