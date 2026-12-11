"""
Supervised fine-tuning (SFT) the model.
Run as:

python -m scripts.chat_sft --model-tag d12

Or torchrun for training:

torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft -- --model-tag d12 --device-batch-size=16

The SFT data mixture is given by --mixture (see tasks/registry.py), e.g.
    --mixture "gsm8k:4,mbpp:8,smoltalk:0.1,jsonl:/path/to/my_synthetic_data.jsonl:1"
Every --val-every steps the model is scored on (a subset of) the validation suite with greedy
decoding, and with --save-every you keep intermediate checkpoints for checkpoint selection.
The training FLOPs are added to the compute ledger inherited from the parent checkpoint.
"""

import gc
import math
import argparse
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import wandb
import torch
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_model, load_optimizer_state
from nanochat.loss_eval import evaluate_bpb
import torch.distributed as dist
from nanochat.flash_attention import HAS_FA3
from nanochat.compute import ledger_from_meta, ledger_add_stage, TOTAL_BUDGET_FLOPS
from nanochat.inference import MeteredLM, load_solver_class
from scripts.evaluate import run_suite, summarize
from tasks.eval_suite import load_suite, format_summary
from tasks.registry import build_sft_mixture, mixture_sources
from nanochat.datapipe import fingerprints
import random
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from nanochat.sft_curriculum import (InventoryExhausted, complete_optimizer_steps, family_for_index,
                                     difficulty, build_order, minibatch_orders, inventory_hash)
from nanochat.sft_prefix_audit import PrefixAudit, lr_progress, stop_horizon

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Supervised fine-tuning (SFT) the model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# Model loading
parser.add_argument("--source", type=str, default="base", help="where to load the model from: base|sft (sft allows multi-stage SFT)")
parser.add_argument("--model-tag", type=str, default=None, help="model tag to load from")
parser.add_argument("--model-step", type=int, default=None, help="model step to load from")
parser.add_argument("--output-tag", type=str, default=None, help="tag of the output checkpoint directory (default: same as --model-tag)")
parser.add_argument("--load-optimizer", type=int, default=1, help="warm-start optimizer from pretrained checkpoint (0=no, 1=yes)")
parser.add_argument("--require-optimizer-state", type=int, choices=(0, 1), default=0,
                    help="fail instead of fresh optimizer fallback if inherited optimizer shard is absent")
# Training horizon
parser.add_argument("--num-iterations", type=int, default=-1, help="stop after this many steps (-1 = one full pass over the mixture; never more than one pass)")
parser.add_argument("--stop-after-iterations", type=int, default=None,
                    help="optional earlier optimizer-update stop while retaining --num-iterations as the LR horizon")
parser.add_argument("--prefix-audit-output", type=str, default=None,
                    help="optional write-once hash and source audit of SFT microbatches actually trained")
# Batch sizes (default: inherit from pretrained checkpoint)
parser.add_argument("--max-seq-len", type=int, default=None, help="max context length (default: inherit from pretrain)")
parser.add_argument("--device-batch-size", type=int, default=None, help="per-device batch size (default: inherit from pretrain)")
parser.add_argument("--batch-size", type=int, default=None, help="sequences per optimization step, each of --max-seq-len tokens (default: inherit from pretrain)")
# Optimization (default: inherit from pretrained checkpoint)
parser.add_argument("--embedding-lr", type=float, default=None, help="learning rate for embedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--unembedding-lr", type=float, default=None, help="learning rate for unembedding parameters (Adam) (default: inherit from pretrain)")
parser.add_argument("--matrix-lr", type=float, default=None, help="learning rate for matrix parameters (Muon) (default: inherit from pretrain)")
parser.add_argument("--init-lr-frac", type=float, default=0.8, help="initial LR as fraction of base LR")
parser.add_argument("--warmup-ratio", type=float, default=0.0, help="ratio of iterations for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.5, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.0, help="final LR as fraction of initial LR")
# Evaluation and checkpointing
parser.add_argument("--eval-every", type=int, default=200, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=10*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--val-every", type=int, default=0, help="score on the validation suite every N steps (0 = only at the end, -1 = never)")
parser.add_argument("--val-max-problems", type=int, default=400, help="number of validation-suite problems used during training (random subset)")
parser.add_argument("--val-suite", type=str, default="data/val", help="validation suite directory")
parser.add_argument("--save-every", type=int, default=-1, help="save a checkpoint every N steps (-1 = only at the end)")
# Data mixture
parser.add_argument("--mixture", type=str, default="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1", help="SFT mixture over built SFT sources, see tasks/registry.py")
parser.add_argument("--curriculum-order", choices=("easy", "hard", "random"), default=None, help="optional fixed-packed-minibatch presentation order")
parser.add_argument("--curriculum-seed", type=int, default=42, help="seed for random minibatch order")
parser.add_argument("--token-balanced-plan", type=str, default=None, help="CPU-verified packed SFT inventory JSON")
parser.add_argument("--token-balanced-candidate", choices=("Exp34A", "Exp34B", "Exp34Control", "Exp83Control", "Exp83Treatment"), default=None,
                    help="candidate within --token-balanced-plan")
parser.add_argument("--replicate-exp83-control", action="store_true",
                    help="replay Exp83Control inventory from a designated Exp48/Exp21/Exp05/Exp92 base and optimizer")
args = parser.parse_args()
stop_iterations = stop_horizon(args.num_iterations, args.stop_after_iterations)
if args.require_optimizer_state and not args.load_optimizer:
    raise ValueError("--require-optimizer-state requires --load-optimizer=1")
if args.stop_after_iterations is not None and (args.curriculum_order is not None or args.token_balanced_plan is not None):
    raise ValueError("--stop-after-iterations currently supports only the original best-fit SFT loader")
if args.prefix_audit_output and args.curriculum_order is not None:
    raise ValueError("--prefix-audit-output cannot combine with curriculum ordering")
if args.replicate_exp83_control and (args.model_tag not in (
        "d12_exp48_code_heavy_long_base", "d12_exp21_full_specialized_long", "d12_exp05_specialized",
        "d12_exp92_seed123_6000_base") or
        args.token_balanced_candidate != "Exp83Control" or
        not args.token_balanced_plan or not args.prefix_audit_output or
        not args.require_optimizer_state or not args.load_optimizer):
    raise ValueError("Exp83Control replay requires a designated base, inventory, consumed-prefix audit and saved optimizer")
if args.prefix_audit_output and args.num_iterations <= 0:
    raise ValueError("--prefix-audit-output requires an explicit positive SFT horizon")
if args.prefix_audit_output and os.path.exists(args.prefix_audit_output):
    raise FileExistsError(args.prefix_audit_output)
user_config = vars(args).copy()
# -----------------------------------------------------------------------------

# Compute init
device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project="cs433-llm-sft", name=args.run, config=user_config)

# Flash Attention status
if not HAS_FA3:
    print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback. Training will be less efficient.")

# Load the model and tokenizer
model, tokenizer, meta = load_model(args.source, device, phase="train", model_tag=args.model_tag, step=args.model_step)
parent_ledger = ledger_from_meta(meta)
print0(f"Parent checkpoint training compute: {parent_ledger['train_flops']:.3e} FLOPs ({100 * parent_ledger['train_flops'] / TOTAL_BUDGET_FLOPS:.1f}% of budget)")

# Inherit training hyperparameters from pretrained checkpoint (None = inherit, explicit value = override)
pretrain_user_config = meta.get("user_config", {})
for name, fallback, source in [
    ("max_seq_len",       meta.get("model_config", {}).get("sequence_len", 2048), meta),
    ("device_batch_size", 32,    meta),
    ("batch_size",        meta.get("total_batch_size", 524288) // meta.get("max_seq_len", 1024), meta), # sequences per step
    ("embedding_lr",      0.3,   pretrain_user_config),
    ("unembedding_lr",    0.004, pretrain_user_config),
    ("matrix_lr",         0.02,  pretrain_user_config),
]:
    arg_val = getattr(args, name)
    pretrain_val = source.get(name)
    if arg_val is None:
        resolved = pretrain_val if pretrain_val is not None else fallback
        setattr(args, name, resolved)
        print0(f"Inherited {name}={resolved} from pretrained checkpoint")
    elif pretrain_val is not None and arg_val != pretrain_val:
        print0(f"NOTE: --{name.replace('_', '-')}={arg_val} overrides pretrained value of {pretrain_val}")
    else:
        print0(f"Using {name}={arg_val}")

orig_model = model
model = torch.compile(model, dynamic=False)
depth = model.config.n_layer
num_flops_per_token = model.estimate_flops()
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
total_batch_size = args.batch_size * args.max_seq_len # tokens per optimization step
assert args.batch_size % (args.device_batch_size * ddp_world_size) == 0, (
    f"--batch-size ({args.batch_size}) must be a multiple of --device-batch-size x GPUs ({args.device_batch_size} x {ddp_world_size})")
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
if args.prefix_audit_output and ddp_world_size != 1:
    raise ValueError("--prefix-audit-output requires one GPU/process")
prefix_audit = (PrefixAudit(args.num_iterations, stop_iterations, grad_accum_steps)
                if args.prefix_audit_output else None)
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")
token_bytes = get_token_bytes(device=device)

# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
# Note that pretraining ramps weight_decay to zero by end of pretraining, so SFT continues with zero
optimizer = model.setup_optimizer(unembedding_lr=args.unembedding_lr, embedding_lr=args.embedding_lr, matrix_lr=args.matrix_lr, weight_decay=0.0)

# Optionally warm-start optimizer from pretrained checkpoint (momentum buffers etc.)
# Note: load_state_dict overwrites param_group metadata (LRs, betas, etc.) with the
# pretrained values. Since pretraining warmdown brings LRs to ~0, we must save and
# restore our fresh SFT LRs after loading.
base_dir = get_base_dir()
if args.load_optimizer:
    optimizer_data = load_optimizer_state(args.source, device, rank=ddp_rank, model_tag=args.model_tag, step=args.model_step)
    if optimizer_data is not None:
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.load_state_dict(optimizer_data)
        del optimizer_data
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr
        print0("Loaded optimizer state from pretrained checkpoint (momentum buffers only, LRs reset)")
    else:
        if args.require_optimizer_state:
            raise FileNotFoundError("Required pretrained optimizer state is missing")
        print0("WARNING: optimizer checkpoint not found, starting with fresh optimizer (slightly worse)")

# GradScaler for fp16 training (bf16/fp32 don't need it)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if prefix_audit is not None and scaler is not None:
    raise ValueError("SFT prefix audit requires an unscaled optimizer step to count actual updates")
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# Override the initial learning rate as a fraction of the base learning rate
for group in optimizer.param_groups:
    group["lr"] = group["lr"] * args.init_lr_frac
    group["initial_lr"] = group["lr"]

# SFT data mixture and DataLoader
train_dataset, val_dataset, mixture_desc = build_sft_mixture(args.mixture)
print0(f"Training mixture: {len(train_dataset):,} rows: {mixture_desc}")
print0(f"Held-out val mixture (for val bpb): {len(val_dataset):,} rows")

# Validation-suite scoring (greedy decoding) for checkpoint selection
val_items = []
if args.val_every != -1:
    val_items = load_suite(args.val_suite)
    if 0 < args.val_max_problems < len(val_items):
        val_items = random.Random(0).sample(val_items, args.val_max_problems)
    print0(f"Validation suite: {len(val_items)} problems from {args.val_suite}")
GreedySolver = load_solver_class("solvers/default.py")
# DataLoader is defined here, it emits inputs, targets : 2D tensors of shape (device_batch_size, max_seq_len)
# A big problem is that we don't know the final num_iterations in advance. So we create
# these two global variables and update them from within the data generator.
last_step = False # we will toggle this to True when we reach the end of the training dataset
approx_progress = 0.0 # will go from 0 to 1 over the course of the epoch
current_epoch = 1 # track epoch for logging
def sft_data_generator_bos_bestfit(split, buffer_size=100, capture=None, no_wrap=False):
    """
    BOS-aligned dataloader for SFT with bestfit-pad packing.

    Each row in the batch starts with BOS (beginning of a conversation).
    Conversations are packed using best-fit algorithm. When no conversation fits,
    the row is padded (instead of cropping) to ensure no tokens are ever discarded.
    Padding positions have targets masked with -1 (ignore_index for cross-entropy).
    """
    global last_step, approx_progress, current_epoch
    assert split in {"train", "val"}, "split must be 'train' or 'val'"
    dataset = train_dataset if split == "train" else val_dataset
    dataset_size = len(dataset)
    assert dataset_size > 0
    row_capacity = args.max_seq_len + 1  # +1 for target at last position
    bos_token = tokenizer.get_bos_token_id()

    # Conversation buffer: list of (token_ids, loss_mask) tuples
    conv_buffer = []
    cursor = ddp_rank  # Each rank processes different conversations (for fetching)
    consumed = ddp_rank  # Track actual consumption separately from buffering
    epoch = 1
    it = 0  # iteration counter
    source_exhausted = False

    def refill_buffer():
        nonlocal cursor, epoch, source_exhausted
        while len(conv_buffer) < buffer_size and not source_exhausted:
            conversation = dataset[cursor]
            # truncate to the row capacity: a longer conversation would never fit in a row, and once the buffer
            # is full of such conversations every row would be pure padding (NaN loss, no progress)
            ids, mask = tokenizer.render_conversation(conversation, max_tokens=row_capacity)
            if prefix_audit is not None and split == "train":
                family, identity = family_for_index(dataset, cursor)
                conv_buffer.append((ids, mask, family, identity))
            elif capture is None:
                conv_buffer.append((ids, mask))
            else:
                family, identity = family_for_index(dataset, cursor)
                conv_buffer.append((ids, mask, family, difficulty(conversation, family), identity))
            cursor += ddp_world_size
            if cursor >= dataset_size:
                if no_wrap:
                    source_exhausted = True
                else:
                    cursor = cursor % dataset_size
                    epoch += 1
                    # Note: last_step is now triggered based on consumption, not fetching

    while True:
        rows = []
        mask_rows = []
        row_lengths = []  # Track actual content length (excluding padding) for each row
        feature_rows = [] if capture is not None else None
        audit_examples = [] if prefix_audit is not None and split == "train" else None
        for _ in range(args.device_batch_size):
            row = []
            mask_row = []
            row_features = []
            padded = False
            while len(row) < row_capacity:
                # Ensure buffer has conversations
                while len(conv_buffer) < buffer_size:
                    refill_buffer()
                    if source_exhausted:
                        break
                if no_wrap and not conv_buffer:
                    if not row:
                        raise InventoryExhausted(len(rows), sum(len(features) for features in feature_rows))
                    remaining = row_capacity - len(row)
                    content_len = len(row)
                    row.extend([bos_token] * remaining)
                    mask_row.extend([0] * remaining)
                    padded = True
                    break

                remaining = row_capacity - len(row)

                # Find largest conversation that fits entirely
                best_idx = -1
                best_len = 0
                for i, item in enumerate(conv_buffer):
                    conv = item[0]
                    conv_len = len(conv)
                    if conv_len <= remaining and conv_len > best_len:
                        best_idx = i
                        best_len = conv_len

                if best_idx >= 0:
                    # Found a conversation that fits - use it entirely
                    item = conv_buffer.pop(best_idx)
                    conv, conv_mask = item[:2]
                    row.extend(conv)
                    mask_row.extend(conv_mask)
                    if capture is not None:
                        row_features.append((item[2], item[3], len(conv), item[4]))
                    if audit_examples is not None:
                        audit_examples.append((item[2], item[3], len(conv), sum(conv_mask)))
                    consumed += ddp_world_size  # Track actual consumption
                else:
                    # No conversation fits - pad the remainder instead of cropping
                    # This ensures we never discard any tokens
                    content_len = len(row)
                    row.extend([bos_token] * remaining)  # Pad with BOS tokens
                    mask_row.extend([0] * remaining)
                    padded = True
                    break  # Row is now full (with padding)

            # Track content length: full row if no padding, otherwise the length before padding
            if padded:
                row_lengths.append(content_len)
            else:
                row_lengths.append(row_capacity)
            rows.append(row[:row_capacity])
            mask_rows.append(mask_row[:row_capacity])
            if capture is not None:
                feature_rows.append(row_features)

        # Stopping condition to respect num_iterations, if given
        it += 1
        # (each yield is one micro-batch; an optimization step consumes grad_accum_steps of them)
        if 0 < stop_iterations * grad_accum_steps <= it and split == "train":
            last_step = True

        # Update progress tracking (based on consumed, not cursor, to account for buffering)
        if split == "train":
            current_epoch = epoch
            if args.num_iterations > 0:
                approx_progress = lr_progress(it, args.num_iterations, grad_accum_steps)
            else:
                approx_progress = consumed / dataset_size
            # Trigger last_step when we've consumed enough (instead of when cursor wraps)
            if consumed >= dataset_size:
                last_step = True

        # Build tensors
        use_cuda = device_type == "cuda"
        batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
        inputs = batch_tensor[:, :-1].to(device=device, dtype=torch.int32, non_blocking=use_cuda).contiguous()
        targets = batch_tensor[:, 1:].to(device=device, dtype=torch.int64, non_blocking=use_cuda).contiguous()

        # Apply the loss mask from render_conversation (mask=1 for assistant completions,
        # mask=0 for user prompts, BOS, special tokens, tool outputs). mask[1:] aligns
        # with targets (shifted by 1). Unmasked positions get -1 (ignore_index).
        mask_tensor = torch.tensor(mask_rows, dtype=torch.int8)
        mask_targets = mask_tensor[:, 1:].to(device=device)
        targets[mask_targets == 0] = -1

        # Mask out padding positions in targets (set to -1 = ignore_index)
        # For each row, positions >= (content_length - 1) in targets should be masked
        for i, content_len in enumerate(row_lengths):
            if content_len < row_capacity:
                targets[i, content_len-1:] = -1

        if capture is not None:
            capture.append((inputs.cpu().clone(), targets.cpu().clone(), feature_rows))
        if audit_examples is not None:
            prefix_audit.enqueue(audit_examples)

        yield inputs, targets

curriculum_record = None
token_balanced_record = None
if args.token_balanced_plan is not None:
    from nanochat.sft_token_sampler import render_plan_batch, rows_sha256
    from scripts.sft_token_census import SOURCES, load_training_sources
    from scripts.exp34_sft_dry_run import sha256_file
    if args.curriculum_order is not None or args.token_balanced_candidate is None:
        raise ValueError("Token-balanced SFT requires one candidate and cannot combine with curriculum ordering")
    exp83 = args.token_balanced_candidate in ("Exp83Control", "Exp83Treatment")
    expected_tag, expected_step, expected_iterations = (
        ("d12_exp82_seed123_base", 5040, 50) if exp83 else ("d12_exp20_code_heavy", 2520, 85))
    if args.replicate_exp83_control:
        expected_tag = args.model_tag  # explicit replay-base allowlist checked before loading
        expected_step = 6000 if expected_tag == "d12_exp92_seed123_6000_base" else 5040
    if args.source != "base" or args.model_tag != expected_tag or args.model_step != expected_step:
        raise ValueError("Token-balanced SFT must start from its designated base checkpoint")
    if not args.output_tag or args.output_tag == args.model_tag or os.path.exists(
            os.path.join(base_dir, "chatsft_checkpoints", args.output_tag)):
        raise ValueError("Token-balanced SFT needs a new, unused output tag")
    if ddp_world_size != 1 or args.num_iterations != expected_iterations:
        raise ValueError("Token-balanced SFT requires one GPU and the fixed experiment horizon")
    with open(args.token_balanced_plan, encoding="utf-8") as stream:
        plan_document = json.load(stream)
    if plan_document["status"] != "feasible":
        raise ValueError("The complete CPU feasibility dry run must pass")
    if exp83 and (set(plan_document["candidates"]) != {"Exp83Control", "Exp83Treatment"}
                  or plan_document["matched_training_target_slots"] != 50 * 512 * 1024):
        raise ValueError("Exp83 requires both matched 50-step packed inventories")
    plan = plan_document["candidates"][args.token_balanced_candidate]
    if plan["status"] != "feasible" or plan["rows_sha256"] != rows_sha256(plan["rows"]):
        raise ValueError("Selected packed inventory is infeasible or has changed")
    if (plan["steps"], plan["batch_size"], plan["device_batch_size"], plan["max_seq_len"]) != (
            args.num_iterations, args.batch_size, args.device_batch_size, args.max_seq_len):
        raise ValueError("Planned packing differs from SFT training dimensions")
    if len(plan["rows"]) != args.num_iterations * args.batch_size:
        raise ValueError("Packed inventory has an incomplete SFT horizon")
    token_tasks, token_manifests = load_training_sources(base_dir)
    if token_manifests != plan_document["manifests"] or sha256_file(
            os.path.join(base_dir, "tokenizer", "tokenizer.pkl")) != plan_document["tokenizer_sha256"]:
        raise ValueError("Prepared training sources or fixed tokenizer differ from the dry run")
    for source in SOURCES:
        train_path = os.path.join(base_dir, "data", "sft", source, "train.jsonl")
        if sha256_file(train_path) != plan_document["train_jsonl_sha256"][source]:
            raise ValueError(f"Prepared training rows differ from the dry run: {source}")
    token_balanced_record = {"candidate": args.token_balanced_candidate,
                             "rows_sha256": plan["rows_sha256"],
                             "census_sha256": plan_document["census_sha256"],
                             "tokenizer_sha256": plan_document["tokenizer_sha256"],
                             "train_jsonl_sha256": plan_document["train_jsonl_sha256"],
                             "target_shares": plan["target_shares"],
                             "actual_supervised_shares": plan["actual_supervised_shares"],
                             "supervised_target_tokens": plan["supervised_target_tokens"],
                             "padding_target_tokens": plan["padding_target_tokens"],
                             "exposure": plan["exposure"]}
    user_config["token_balanced_record"] = token_balanced_record
    print0(f"Packed inventory: {args.token_balanced_candidate}, "
           f"{args.num_iterations} steps, {plan['rows_sha256']}, {plan['actual_supervised_shares']}")
    n_microbatches = args.num_iterations * grad_accum_steps
    last_step, approx_progress, current_epoch = False, 0.0, 1

    def token_balanced_training_batches():
        global last_step, approx_progress
        for micro_index in range(n_microbatches):
            x, y = render_plan_batch(plan, token_tasks, tokenizer, micro_index)
            if prefix_audit is not None:
                from nanochat.sft_token_sampler import plan_batch_examples
                prefix_audit.enqueue(plan_batch_examples(plan, token_tasks, tokenizer, micro_index))
            approx_progress = (micro_index + 1) / n_microbatches
            yield x.to(device), y.to(device)
        last_step = True
        yield x.to(device), y.to(device)  # final prefetch sentinel, never trained

    train_loader = token_balanced_training_batches()
elif args.token_balanced_candidate is not None:
    raise ValueError("--token-balanced-candidate requires --token-balanced-plan")
elif args.curriculum_order is None:
    train_loader = sft_data_generator_bos_bestfit("train")
else:
    if ddp_world_size != 1 or args.num_iterations <= 0:
        raise ValueError("SFT curriculum requires one GPU and a fixed positive --num-iterations")
    captured = []
    requested_steps = args.num_iterations
    source_loader = sft_data_generator_bos_bestfit("train", capture=captured, no_wrap=True)
    partial_rows = partial_examples = 0
    for _ in range(requested_steps * grad_accum_steps):
        try:
            next(source_loader)
        except InventoryExhausted as exhausted:
            partial_rows, partial_examples = exhausted.partial_rows, exhausted.partial_examples
            break
    actual_steps, discarded_microbatches = complete_optimizer_steps(
        len(captured), grad_accum_steps, requested_steps)
    if actual_steps == 0:
        raise ValueError("SFT mixture has no complete optimizer minibatch")
    discarded_examples = partial_examples + sum(
        len(features) for _x, _y, rows in captured[actual_steps * grad_accum_steps:]
        for features in rows)
    print0(f"SFT one-pass inventory: requested={requested_steps} steps, available={len(captured)} complete "
           f"device microbatches, usable={actual_steps} optimizer steps; discarded={discarded_microbatches} "
           f"incomplete optimizer microbatches, {partial_rows} partial device rows, "
           f"{discarded_examples} examples outside the complete-step inventory")
    captured = captured[:actual_steps * grad_accum_steps]
    args.num_iterations = actual_steps
    user_config["requested_num_iterations"] = requested_steps
    user_config["num_iterations"] = actual_steps
    n_microbatches = actual_steps * grad_accum_steps
    inventory_x = torch.cat([item[0] for item in captured])
    inventory_y = torch.cat([item[1] for item in captured])
    row_features = [row for _x, _y, features in captured for row in features]
    del captured, source_loader
    ordered_rows, batch_scores, row_families = build_order(row_features, args.batch_size, args.curriculum_seed)
    batch_order = minibatch_orders(len(batch_scores), args.curriculum_seed)[args.curriculum_order]
    fixed_hash = inventory_hash(inventory_x, inventory_y, ordered_rows, args.batch_size)
    order_hash = hashlib.sha256(",".join(map(str, batch_order)).encode()).hexdigest()
    sample_ids = [identity for features in row_features for _family, _score, _weight, identity in features]
    if len(sample_ids) + discarded_examples > len(train_dataset):
        raise RuntimeError("One-pass SFT inventory repeated a mixture entry")
    sample_multiplicities_hash = hashlib.sha256(json.dumps(sorted(Counter(sample_ids).items())).encode()).hexdigest()
    print0(f"SFT curriculum: {args.curriculum_order}, {len(batch_scores)} fixed minibatches, "
           f"{len(sample_ids)}/{len(train_dataset)} retained mixture entries "
           f"({len(set(sample_ids))} unique source examples), "
           f"inventory_sha256={fixed_hash}, sample_multiplicities_sha256={sample_multiplicities_hash}, order_sha256={order_hash}")
    segment_stats = []
    n_segments = min(4, len(batch_order))
    for segment in range(n_segments):
        chosen = batch_order[segment * len(batch_order) // n_segments:(segment + 1) * len(batch_order) // n_segments]
        rows = [ordered_rows[batch * args.batch_size + offset] for batch in chosen for offset in range(args.batch_size)]
        family_tokens = Counter()
        for row_index in rows:
            for family, _score, weight, _identity in row_features[row_index]:
                family_tokens[family] += weight
        total_family_tokens = sum(family_tokens.values())
        stats = {"mean_difficulty": sum(batch_scores[batch] for batch in chosen) / len(chosen),
                 "dominant_row_families": dict(Counter(row_families[index] for index in rows)),
                 "family_token_shares": {family: count / total_family_tokens for family, count in family_tokens.items()}}
        segment_stats.append(stats)
        print0(f"SFT curriculum segment {segment + 1}/{n_segments}: {stats}")
    if args.curriculum_order == "easy" and len(segment_stats) > 1 and not segment_stats[0]["mean_difficulty"] < segment_stats[-1]["mean_difficulty"]:
        raise ValueError("Easy curriculum did not increase difficulty")
    if args.curriculum_order == "hard" and len(segment_stats) > 1 and not segment_stats[0]["mean_difficulty"] > segment_stats[-1]["mean_difficulty"]:
        raise ValueError("Hard curriculum did not decrease difficulty")
    curriculum_record = {"order": args.curriculum_order, "seed": args.curriculum_seed,
                         "inventory_sha256": fixed_hash, "sample_multiplicities_sha256": sample_multiplicities_hash,
                         "order_sha256": order_hash,
                         "requested_steps": requested_steps, "actual_steps": actual_steps,
                         "discarded_microbatches": discarded_microbatches,
                         "discarded_partial_rows": partial_rows, "discarded_examples": discarded_examples,
                         "minibatches": len(batch_scores), "examples": len(sample_ids),
                         "mixture_rows": len(train_dataset),
                         "unique_source_examples": len(set(sample_ids)), "quarters": segment_stats}
    last_step, approx_progress, current_epoch = False, 0.0, 1

    def ordered_training_batches():
        global last_step, approx_progress
        for micro_index in range(n_microbatches):
            batch = batch_order[micro_index // grad_accum_steps]
            offset = batch * args.batch_size + (micro_index % grad_accum_steps) * args.device_batch_size
            indices = torch.tensor(ordered_rows[offset:offset + args.device_batch_size])
            approx_progress = (micro_index + 1) / n_microbatches
            yield inventory_x.index_select(0, indices).to(device), inventory_y.index_select(0, indices).to(device)
        last_step = True
        yield inventory_x[:args.device_batch_size].to(device), inventory_y[:args.device_batch_size].to(device)

    train_loader = ordered_training_batches()
build_val_loader = lambda: sft_data_generator_bos_bestfit("val")
progress = 0 # will go from 0 to 1 over the course of the epoch

# Learning rate schedule (linear warmup, constant, linear warmdown)
# Same shape as base_train but uses progress (0→1) instead of absolute step counts,
# because SFT doesn't always know num_iterations in advance (dataset-driven stopping).
def get_lr_multiplier(progress):
    if progress < args.warmup_ratio:
        return (progress + 1e-8) / args.warmup_ratio
    elif progress <= 1.0 - args.warmdown_ratio:
        return 1.0
    else:
        decay = (progress - (1.0 - args.warmdown_ratio)) / args.warmdown_ratio
        return (1 - decay) * 1.0 + decay * args.final_lr_frac

# Momentum scheduler for Muon optimizer
def get_muon_momentum(it):
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95
    return momentum

# -----------------------------------------------------------------------------
# Training loop
x, y = next(train_loader) # prefetch the very first batch of data
if prefix_audit is not None:
    prefix_audit.initial_lrs = [float(group["initial_lr"]) for group in optimizer.param_groups]
    prefix_audit.optimizer_kinds = [group["kind"] for group in optimizer.param_groups]
    rng_bytes = torch.get_rng_state().cpu().numpy().tobytes()
    if device_type == "cuda":
        rng_bytes += torch.cuda.get_rng_state(device).cpu().numpy().tobytes()
    prefix_audit.rng_state_sha256 = hashlib.sha256(rng_bytes).hexdigest()
min_val_bpb = float("inf")
smooth_train_loss = 0 # EMA of training loss
ema_beta = 0.9 # EMA decay factor
total_training_time = 0 # total wall-clock time of training
step = 0
while True:
    flops_so_far = num_flops_per_token * total_batch_size * step

    # Synchronize last_step across all ranks to avoid hangs in the distributed setting
    if ddp:
        last_step_tensor = torch.tensor(last_step, dtype=torch.int32, device=device)
        dist.all_reduce(last_step_tensor, op=dist.ReduceOp.MAX)
        last_step = bool(last_step_tensor.item())

    # once in a while: evaluate the val bpb (all ranks participate)
    if last_step or (args.eval_every > 0 and step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.4f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # once in a while: score the model on the validation suite (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    if val_items and (last_step or (args.val_every > 0 and step > 0 and step % args.val_every == 0)):
        model.eval()
        lms = {"policy": MeteredLM(orig_model, tokenizer)}
        solver = GreedySolver(lms, {"num_samples": 1, "temperature": 0.0, "max_new_tokens": 512})
        with torch.inference_mode():
            val_summary = summarize(run_suite(lms, solver, val_items))
        print0(f"Step {step:05d} | validation suite:\n{format_summary(val_summary)}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "val/score": val_summary["final_score"],
            **{f"val/{family}": acc for family, acc in val_summary["families"].items()},
            **{f"val/{name}": s_["accuracy"] for name, s_ in val_summary["subsets"].items()},
        })
        model.train()

    # save checkpoint at the end of the run, or every save_every steps (all ranks participate so each saves its optimizer shard)
    if last_step or (args.save_every > 0 and step > 0 and step % args.save_every == 0):
        output_dirname = args.output_tag or args.model_tag or f"d{depth}" # e.g. d12
        checkpoint_dir = os.path.join(base_dir, "chatsft_checkpoints", output_dirname)
        ledger = ledger_add_stage(ledger_from_meta({"compute_ledger": parent_ledger}), "sft", flops_so_far,
                                  run=args.run, model_tag=output_dirname, step=step, tokens=total_batch_size * step,
                                  mixture=(f"token_balanced:{args.token_balanced_candidate}"
                                           if token_balanced_record is not None else args.mixture),
                                  parent=f"{args.source}:{args.model_tag}:{args.model_step}",
                                  **({"curriculum": curriculum_record} if curriculum_record is not None else {}),
                                  **({"token_balanced": token_balanced_record} if token_balanced_record is not None else {}),
                                  data={"sft": fingerprints(mixture_sources(args.mixture), "sft")})
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(),
            optimizer.state_dict(),
            {
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": asdict(orig_model.config),
                "user_config": user_config, # inputs to the training script
                "max_seq_len": args.max_seq_len,
                "device_batch_size": args.device_batch_size,
                "batch_size": args.batch_size, # sequences per step
                "total_batch_size": total_batch_size, # tokens per step
                **({"curriculum": curriculum_record} if curriculum_record is not None else {}),
                **({"token_balanced": token_balanced_record} if token_balanced_record is not None else {}),
                **({"sft_prefix_audit": prefix_audit.summary()} if prefix_audit is not None else {}),
                "compute_ledger": ledger, # cumulative training compute of this checkpoint (incl. parents)
            },
            rank=ddp_rank,
        )

    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    synchronize()
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        if prefix_audit is not None:
            prefix_audit.consume(x, y)
        loss = model(x, y)
        train_loss = loss.detach() # for logging
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        x, y = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
        progress = min(max(progress, approx_progress), 1.0) # only increase progress monotonically (the loader prefetches, so clamp at 1)
    # step the optimizer
    lrm = get_lr_multiplier(progress)
    muon_momentum = get_muon_momentum(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
    if prefix_audit is not None:
        prefix_audit.record_applied_lr(
            step + 1, lrm, muon_momentum, optimizer.param_groups,
            get_lr_multiplier(min((step + 1) / args.num_iterations, 1.0)))
    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # State
    step += 1
    if prefix_audit is not None:
        prefix_audit.finish_step(step)

    # logging
    train_loss_f = train_loss.item()
    if not math.isfinite(train_loss_f):
        raise RuntimeError(f"Non-finite training loss at step {step}: check the data (e.g. batches without any supervised token) and the learning rates")
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * progress
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    print0(f"step {step:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | mfu: {mfu:.2f} | epoch: {current_epoch} | total time: {total_training_time/60:.2f}m")
    if step % 10 == 0:
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": current_epoch,
        })

    # The garbage collector spends ~500ms scanning for cycles quite frequently.
    # We manually manage it to avoid these pauses during training.
    if step == 1:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # freeze all currently surviving objects and exclude them from GC
        gc.disable() # disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very long runs

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
print0(f"Minimum validation bpb: {min_val_bpb:.4f}")
print0(f"Training FLOPs of this run: {num_flops_per_token * total_batch_size * step:.3e} | cumulative incl. parents: {parent_ledger['train_flops'] + num_flops_per_token * total_batch_size * step:.3e}")
if prefix_audit is not None:
    audit_record = prefix_audit.summary()
    audit_record["model_tag"] = args.output_tag or args.model_tag
    audit_record["parent"] = f"{args.source}:{args.model_tag}:{args.model_step}"
    audit_record["data_fingerprints"] = fingerprints(mixture_sources(args.mixture), "sft")
    audit_record["rng_seed"] = 42  # fixed by compute_init; TaskMixture has its own seed 42
    os.makedirs(os.path.dirname(os.path.abspath(args.prefix_audit_output)), exist_ok=True)
    with open(args.prefix_audit_output, "x", encoding="utf-8") as audit_file:
        json.dump(audit_record, audit_file, indent=2)
        audit_file.write("\n")
    print0(f"SFT prefix audit: {args.prefix_audit_output}, sha256={audit_record['xy_prefix_sha256']}")

# cleanup
wandb_run.finish() # wandb run finish
compute_cleanup()
