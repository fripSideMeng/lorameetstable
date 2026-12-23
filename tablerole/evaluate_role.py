import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import common as C
import roles as R
from train_role import role_generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", required=True,
                    choices=["cta", "cpa", "cta_mmtu", "cpa_mmtu"])
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--gen_bs", type=int, default=8)
    ap.add_argument("--attn_impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_impl,
        device_map={"": 0})
    C.force_greedy_generation(model)
    cfg = R.load_role_adapter(model, args.adapter)
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"

    out_dir = os.path.dirname(args.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.out))[0]
    results = {"adapter": args.adapter, "model": args.model, "role_config": cfg, "tasks": {}}

    for task in args.tasks:
        test = C.read_jsonl(f"{C.data_root()}/{task}/test.jsonl")
        if cfg.get("drop_empty_target"):
            test = [r for r in test if not C.target_is_empty(task, r["input"])]
        prompts = [r["input"] for r in test]
        if cfg.get("table_first"):
            prompts = [C.TLY.move_tables_first(p) for p in prompts]
        gens = role_generate(model, tok, prompts, args.max_new_tokens, args.gen_bs, task)

        s_c = n_c = parse_fail = 0
        sg, sp, per = [], [], []
        for r, g in zip(test, gens):
            pj = C.extract_json(g)
            parse_fail += int(pj is None)
            gj = json.loads(r["target"])
            sc = C.score(task, pj, gj, r.get("accept"), n=C.strict)
            nc = C.score(task, pj, gj, r.get("accept"), n=C.loose)
            s_c += sc
            n_c += nc
            pv = C.read_value(pj, C.TEST_PRED_KEYS[task])
            sg.append(C.strict(gj.get(C.TEST_GOLD_KEY[task])))
            sp.append(C.strict(pv) if pv is not None else C.INVALID)
            per.append({"id": r["id"], "gold": gj, "pred": pv, "raw": g,
                        "strict_correct": sc, "norm_correct": nc})
        macro, weighted = C.macro_weighted_f1(sg, sp)
        metrics = {"n": len(test), "micro_acc": s_c / max(1, len(test)),
                   "norm_micro_acc": n_c / max(1, len(test)),
                   "macro_f1": macro, "weighted_f1": weighted, "parse_fail": parse_fail}
        with open(f"{out_dir}/{base}_{task}_predictions.jsonl", "w") as f:
            for p in per:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"{task}: micro_acc={metrics['micro_acc']:.4f} macro_f1={macro:.4f} "
              f"parse_fail={parse_fail}/{len(test)}")
        results["tasks"][task] = metrics

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()