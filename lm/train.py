"""Training loop. Single device or DDP (torchrun). Checkpoints model/optim/scaler/RNG for exact resume.

    python -m lm.train --config configs/tiny.yaml --bin-dir data_dry/bin
    torchrun --nproc_per_node 2 -m lm.train --config configs/model_125m.yaml --bin-dir /kaggle/input/...
    ... --resume checkpoints/125m/last.pt   (or --resume auto)
    ... --init runs/kaggle_125m_s2/ckpt/final.pt   (fine-tune: weights only, fresh optimizer, step 0)
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from lm.data import RandomWindows, sequential_windows
from lm.model import GPT, GPTConfig

PEAK_FLOPS = {"T4": 65e12, "P100": 18.7e12, "A100": 312e12, "H100": 989e12, "L4": 121e12,
              "4090": 165e12, "A10": 125e12}


def lr_at(step: int, total: int, peak: float, warmup: int, min_frac: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * prog)))


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bin-dir", default=None, help="override data.bin_dir")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint path or 'auto' (out_dir/last.pt)")
    ap.add_argument("--init", default=None,
                    help="checkpoint whose model weights start a NEW run (fresh optimizer/schedule, step 0); "
                         "ignored when a resume checkpoint is found")
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    ap.add_argument("--set", nargs="*", default=[], help="train.key=value overrides")
    return ap.parse_args()


def main():
    args = parse()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    for kv in args.set:
        k, v = kv.split("=", 1)
        sec, key = k.split(".", 1)
        cfg[sec][key] = yaml.safe_load(v)
    tc, dc = cfg["train"], cfg["data"]
    bin_dir = Path(args.bin_dir or dc["bin_dir"])
    out_dir = Path(args.out_dir or tc["out_dir"])

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local)
        torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    master = rank == 0
    if master:
        out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tc["seed"] + rank)

    # precision: bf16 on Ampere+, fp16+GradScaler on older GPUs (T4/P100), fp32 on CPU
    if device.type == "cuda":
        bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if bf16 else torch.float16
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        dtype = torch.float32
    autocast = torch.autocast(device.type, dtype=dtype) if dtype != torch.float32 else nullcontext()
    scaler = torch.amp.GradScaler(device.type, enabled=(dtype == torch.float16))

    mcfg = GPTConfig(**cfg["model"])
    model = GPT(mcfg).to(device)
    T, B = mcfg.ctx_len, tc["micro_batch"]
    accum = max(1, tc["tokens_per_step"] // (B * T * world))
    tokens_per_step = accum * B * T * world
    total_steps = max(1, tc["total_tokens"] // tokens_per_step)
    warmup = max(1, int(tc["warmup_frac"] * total_steps))

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tc["lr"], betas=(tc["beta1"], tc["beta2"]),
                            fused=device.type == "cuda")
    loader = RandomWindows(bin_dir / dc["train"], T, B, tc["seed"], rank)

    step, tokens_seen = 0, 0
    resume = args.resume
    if resume == "auto":
        resume = str(out_dir / "last.pt") if (out_dir / "last.pt").exists() else None
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, tokens_seen = ck["step"], ck["tokens_seen"]
        loader.load_state(ck["loader"][rank] if rank < len(ck["loader"]) else ck["loader"][0])
        torch.set_rng_state(ck["torch_rng"].cpu())  # map_location moved it to the GPU; must be a CPU ByteTensor
        if master:
            print(f"resumed from {resume} at step {step} ({tokens_seen / 1e6:.1f}M tokens)")
    elif args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        assert ck["model_config"] == mcfg.to_dict(), f"--init model config differs: {ck['model_config']}"
        model.load_state_dict(ck["model"])
        if master:
            print(f"initialized weights from {args.init} (its step {ck['step']}); starting at step 0")
        del ck

    raw_model = model
    if tc.get("compile") and device.type == "cuda":
        model = torch.compile(model)
    if ddp:
        model = DDP(model, device_ids=[device.index])

    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    peak = next((v for k, v in PEAK_FLOPS.items() if k in gpu), None)
    flops_tok = raw_model.flops_per_token()
    if master:
        print(f"model {raw_model.num_params() / 1e6:.2f}M params "
              f"({raw_model.num_params(True) / 1e6:.2f}M non-emb) | device {gpu} x{world} | {dtype}")
        print(f"steps {total_steps} x {tokens_per_step} tok (accum {accum}) = "
              f"{total_steps * tokens_per_step / 1e9:.3f}B tokens, warmup {warmup}")
        with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        res = {}
        for name in [dc["val"], *dc.get("val_extra", [])]:
            p = bin_dir / name
            if not p.exists():
                continue
            losses = []
            for x, y in sequential_windows(p, T, B, tc["eval_batches"]):
                with autocast:
                    _, loss = raw_model(x.to(device), y.to(device))
                losses.append(loss.item())
            res[name] = sum(losses) / max(1, len(losses))
        model.train()
        return res

    def save(tag="last"):
        loader_states = [loader.state()]
        if ddp:  # collective: every rank must call save() so sampler states can be gathered
            loader_states = [None] * world
            dist.all_gather_object(loader_states, loader.state())
        if not master:
            return
        ck = {"model": raw_model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
              "step": step, "tokens_seen": tokens_seen, "loader": loader_states,
              "torch_rng": torch.get_rng_state(), "config": cfg, "model_config": mcfg.to_dict()}
        tmp = out_dir / f"{tag}.pt.tmp"
        torch.save(ck, tmp)
        os.replace(tmp, out_dir / f"{tag}.pt")
        print(f"saved {tag}.pt at step {step}")

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    log_f = open(out_dir / "log.csv", "a", newline="") if master else None
    logw = csv.writer(log_f) if log_f else None
    if logw and log_f.tell() == 0:
        logw.writerow(["step", "tokens", "lr", "loss", "val", "tok_per_s", "mfu", "elapsed_s"])

    if args.init and step == 0:  # baseline of the init weights on this run's val sets (logged as step 0)
        v0 = ";".join(f"{k}={l:.4f}" for k, l in evaluate().items())
        if master:
            print(f"step 0 | val {v0}")
            logw.writerow([0, 0, "", "", v0, "", "", 0])
            log_f.flush()

    t_start = t_ckpt = t_log = time.time()
    model.train()
    while step < total_steps:
        if args.max_steps is not None and step >= args.max_steps:
            break
        lr = lr_at(step, total_steps, tc["lr"], warmup, tc["min_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for micro in range(accum):
            x, y = loader.next(device)
            sync = (not ddp) or micro == accum - 1
            with (nullcontext() if sync else model.no_sync()), autocast:
                _, loss = model(x, y)
                loss = loss / accum
            scaler.scale(loss).backward()
            loss_acc += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tc["grad_clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += tokens_per_step

        val = ""
        if step % tc["eval_every"] == 0 or step == total_steps:
            v = evaluate()
            val = ";".join(f"{k}={l:.4f}" for k, l in v.items())
            if master:
                print(f"step {step} | val {val}")
        if master and (step % tc["log_every"] == 0 or val):
            now = time.time()
            dt = now - t_log
            n = tc["log_every"] if step % tc["log_every"] == 0 else 1
            tps = n * tokens_per_step / max(dt, 1e-9)
            mfu = (tps * flops_tok / (peak * world)) if peak else float("nan")
            t_log = now
            print(f"step {step}/{total_steps} | loss {loss_acc:.4f} | lr {lr:.2e} | "
                  f"{tps / 1e3:.1f}k tok/s | mfu {mfu:.1%}")
            logw.writerow([step, tokens_seen, f"{lr:.3e}", f"{loss_acc:.5f}", val, f"{tps:.0f}",
                           f"{mfu:.4f}", f"{now - t_start:.0f}"])
            log_f.flush()

        now = time.time()
        want_stop = stop["flag"] or (now - t_start) / 3600 >= tc["max_hours"]
        want_ckpt = now - t_ckpt >= tc["ckpt_minutes"] * 60
        if ddp:  # all ranks must agree on both: save() is a collective, and each rank's clock
            # drifts (rank 0 resets t_ckpt only after writing the file). Disagreeing here
            # deadlocked a 2xT4 run (NCCL all-reduce timeout at the 4th wall-clock checkpoint).
            t = torch.tensor([int(want_stop), int(want_ckpt)], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            want_stop, want_ckpt = bool(t[0].item()), bool(t[1].item())
        if want_stop or want_ckpt:
            save("last")
            t_ckpt = time.time()
        if want_stop:
            if master:
                print("stopping (signal or wall-clock limit); resume with --resume auto")
            break

    if step >= total_steps or (args.max_steps is not None and step >= args.max_steps):
        save("last")
        if step >= total_steps:
            save("final")
    if log_f:
        log_f.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
