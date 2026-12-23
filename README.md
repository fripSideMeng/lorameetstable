# Table structure pretraining + role-vector LoRA for CTA / CPA

Three stages, run in order by `run.sh`:

1. `tablerole/pretrain_struct.py` — structure pretraining. A LoRA on the attention projections
   named by `--struct_modules` learns a synthetic same_row / same_column / neither task built from
   the tables of the selected training instances. The LoRA update is applied on table tokens only.
2. `tablerole/train_role.py` — fine-tuning on multi-task CTA + CPA. LoRA on all seven projections,
   plus five role vectors per k_proj / v_proj module (`cta_context`, `cta_target`, `cpa_context`,
   `cpa_head`, `cpa_tail`). The stage-1 matrices initialise the matching LoRA modules. The epoch
   with the best mean validation macro-F1 is kept.
3. `tablerole/evaluate_role.py` — greedy generation on the test set; reports accuracy and macro-F1.

## Requirements

Python 3.11, torch 2.6.0, transformers 4.53.3, peft 0.19.1, numpy, safetensors, tqdm.
One CUDA GPU (bf16).

## Data

The code reads prepared JSONL files; it does not build them. Set `TABLEROLE_DATA` to the folder
holding:

```
cta_t2d_full/{train_pool,val}.jsonl     cpa_t2d_full/{train_pool,val}.jsonl
cta_sotab_full/{train_pool,val}.jsonl   cpa_sotab_full/{train_pool,val}.jsonl
cta_mmtu/test.jsonl  cpa_mmtu/test.jsonl  cta/test.jsonl  cpa/test.jsonl
```

Every row has `id`, `task` (`cta` / `cpa`), `input` (the prompt with a Markdown table), `target`
(the JSON answer), optional `accept`, and `meta` (`meta.label` for T2D).

## Launch

```
MODEL=/path/to/Qwen3-4B SOURCE=t2d STRUCT_MODULES="v_proj" MICRO_BS=2 GRAD_ACCUM=4 \
TABLEROLE_DATA=/path/to/data_prepared bash run.sh

MODEL=/path/to/Llama-3.2-3B-Instruct SOURCE=sotab_full STRUCT_MODULES="k_proj v_proj" \
MICRO_BS=4 GRAD_ACCUM=2 EVAL_BS=8 TABLEROLE_DATA=/path/to/data_prepared bash run.sh
```

Required: `MODEL`, `SOURCE` (`t2d` or `sotab_full`), `STRUCT_MODULES`, `MICRO_BS`, `GRAD_ACCUM`.
Optional, with defaults: `BUDGET=6000`, `SEED=42`, `LR=1e-4`, `EPOCHS=3`, `PRE_EPOCHS=1`,
`EVAL_BS=8`, `VAL_BS=$EVAL_BS`, `MAXLEN` (1024 for t2d, 2048 for sotab_full), `GRAD_CKPT`
(0 for t2d, 1 for sotab_full), `OUT_ROOT=outputs`, `PYTHON=python`.

Outputs land in `$OUT_ROOT/<model>_<source>_b<budget>_seed<seed>/`: `stage1_struct/` (PEFT adapter),
`stage2_role/` (`role_low_rank.pt`, `role_low_rank_config.json`, `train_manifest.json`), and
`eval/<task>.json` with per-example predictions next to it.