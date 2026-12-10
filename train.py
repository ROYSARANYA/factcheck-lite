"""Fine-tune a compact cross-encoder for SUPPORTS / REFUTES / NOT ENOUGH INFO.

Three training modes (same model, same data; only batching and loss change):
  shuffled     cross-entropy, rows shuffled independently (routine baseline)
  paired       cross-entropy, all rows of a case_id kept in the same batch
  contrastive  paired batching + supervised contrastive loss on the [CLS] embedding.
               Rows with the same label attract, rows with different labels repel.
               Because pairs share a batch, every flipped revision is an in-batch
               hard negative for its partner.

Use --epochs 0 to evaluate a checkpoint zero-shot.

Usage:
    python train.py --mode contrastive --model cross-encoder/nli-MiniLM2-L6-H768 --out outputs/l6_contrastive
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import LABELS, load_split, save_json, save_predictions

# NLI head names -> our labels. Used when the checkpoint already has an NLI head.
NLI_NAME_TO_LABEL = {"entailment": "SUPPORTS", "contradiction": "REFUTES", "neutral": "NOT ENOUGH INFO"}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_to_head_index(model, head_order=""):
    """Map our label ids (0,1,2 in LABELS order) to the model's output indices.
    For an NLI checkpoint, read its id2label so we reuse the pretrained head correctly.
    --head_order overrides it if the config has generic names (e.g. LABEL_0).
    For a fresh head, use the identity mapping."""
    if head_order:
        id2label = dict(enumerate(x.strip().lower() for x in head_order.split(",")))
    else:
        id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    if set(id2label.values()) >= set(NLI_NAME_TO_LABEL):
        name_to_head = {NLI_NAME_TO_LABEL[v]: k for k, v in id2label.items() if v in NLI_NAME_TO_LABEL}
        return [name_to_head[l] for l in LABELS]
    if "nli" in model.config.name_or_path.lower():
        print("WARNING: NLI checkpoint without named labels; pass --head_order "
              "(e.g. contradiction,entailment,neutral) or the zero-shot numbers will be wrong")
    return [0, 1, 2]


class PairDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return r["evidence"], r["claim"], int(r["label_id"])


def group_batches(df, batch_size, seed):
    """Batches made of whole case_id groups, so contrastive partners always meet."""
    rng = random.Random(seed)
    groups = list(df.reset_index(drop=True).groupby("case_id").indices.values())
    rng.shuffle(groups)
    batches, cur = [], []
    for g in groups:
        if cur and len(cur) + len(g) > batch_size:
            batches.append(cur)
            cur = []
        cur.extend(g.tolist())
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def supcon_loss(emb, labels, temperature):
    """Supervised contrastive loss (Khosla et al., 2020) over one batch.
    Computed in fp32 (autocast off): the -1e9 diagonal mask overflows fp16."""
    with torch.autocast(emb.device.type, enabled=False):
        return _supcon_fp32(emb.float(), labels, temperature)


def _supcon_fp32(emb, labels, temperature):
    z = F.normalize(emb, dim=1)
    sim = z @ z.T / temperature
    n = z.size(0)
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return emb.new_zeros(())
    mean_log_prob_pos = (log_prob * pos).sum(1)[valid] / n_pos[valid]
    return -mean_log_prob_pos.mean()


def make_collate(tok, max_len, head_index):
    head = torch.tensor(head_index)

    def collate(items):
        ev, cl, y = zip(*items)
        enc = tok(list(ev), list(cl), truncation="only_first", max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = head[torch.tensor(y)]  # our label id -> model head index
        return enc

    return collate


@torch.no_grad()
def predict(model, df, tok, args, head_index, device):
    model.eval()
    loader = DataLoader(PairDataset(df), batch_size=args.eval_bs, shuffle=False,
                        collate_fn=make_collate(tok, args.max_len, head_index))
    probs = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.autocast(device.type, dtype=torch.float16, enabled=args.fp16):
            logits = model(**batch).logits.float()
        probs.append(torch.softmax(logits, -1)[:, head_index].cpu())  # reorder to LABELS order
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = 1000 * (time.time() - t0) / len(df)
    probs = torch.cat(probs).numpy()
    return probs.argmax(1), probs, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cross-encoder/nli-MiniLM2-L6-H768")
    ap.add_argument("--mode", choices=["shuffled", "paired", "contrastive"], default="shuffled")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--eval_bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--lambda_con", type=float, default=0.1, help="weight of the contrastive term")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--head_order", default="", help="override NLI head order, e.g. contradiction,entailment,neutral")
    ap.add_argument("--limit_eval", type=int, default=0, help="debug: evaluate on first N rows only")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        args.fp16 = False
    print(f"device={device} mode={args.mode} model={args.model}")

    train, val, test = (load_split(f"{args.data}/{s}.jsonl") for s in ("train", "val", "test"))
    if args.limit_eval:
        val, test = val.head(args.limit_eval), test.head(args.limit_eval)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, ignore_mismatched_sizes=True).to(device)
    head_index = label_to_head_index(model, args.head_order)
    print("label -> head index:", dict(zip(LABELS, head_index)))

    # how often does max_len cut the evidence?
    sample = train.sample(min(2000, len(train)), random_state=0)
    lens = [len(tok(e, c)["input_ids"]) for e, c in zip(sample["evidence"], sample["claim"])]
    print(f"token length p50={np.percentile(lens, 50):.0f} p95={np.percentile(lens, 95):.0f} "
          f"truncated@{args.max_len}={np.mean(np.array(lens) > args.max_len):.1%}")

    collate = make_collate(tok, args.max_len, head_index)
    ds = PairDataset(train)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(group_batches(train, args.bs, 0)) if args.mode != "shuffled" else -(-len(ds) // args.bs)
    total = max(1, steps_per_epoch * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler(enabled=args.fp16)

    best_f1, history = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        if args.mode == "shuffled":
            loader = DataLoader(ds, batch_size=args.bs, shuffle=True, collate_fn=collate)
        else:
            loader = DataLoader(ds, batch_sampler=group_batches(train, args.bs, args.seed + epoch),
                                collate_fn=collate)
        t0, run_ce, run_con = time.time(), 0.0, 0.0
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.fp16):
                out = model(**batch, output_hidden_states=(args.mode == "contrastive"))
                ce = out.loss
                loss = ce
                if args.mode == "contrastive":
                    cls = out.hidden_states[-1][:, 0]
                    con = supcon_loss(cls, batch["labels"], args.temperature)
                    loss = ce + args.lambda_con * con
                    run_con += con.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_ce += ce.item()
            if step % 200 == 0:
                rate = step * args.bs / (time.time() - t0)
                print(f"  ep{epoch} step {step}/{len(loader)} ce={run_ce / step:.4f} "
                      f"con={run_con / step:.4f} ~{rate:.0f} ex/s")
        train_min = (time.time() - t0) / 60

        preds, _, _ = predict(model, val, tok, args, head_index, device)
        f1 = f1_score(val["label_id"], preds, average="macro")
        history.append({"epoch": epoch, "val_macro_f1": f1, "train_minutes": train_min,
                        "train_examples_per_sec": len(ds) / (60 * train_min)})
        print(f"epoch {epoch}: val macro-F1={f1:.4f} ({train_min:.1f} min)")
        if f1 > best_f1:  # model selection on val macro-F1, not on the pair metrics we report
            best_f1 = f1
            model.save_pretrained(f"{args.out}/best")
            tok.save_pretrained(f"{args.out}/best")

    if args.epochs > 0:
        model = AutoModelForSequenceClassification.from_pretrained(f"{args.out}/best").to(device)

    info = {"model": args.model, "mode": args.mode, "args": vars(args), "history": history,
            "params_millions": sum(p.numel() for p in model.parameters()) / 1e6,
            "head_index": head_index,
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": transformers.__version__}
    for name, df in (("val", val), ("test", test)):
        preds, probs, ms = predict(model, df, tok, args, head_index, device)
        save_predictions(df, preds, probs.tolist(), f"{args.out}/preds_{name}.csv")
        info[f"ms_per_example_{name}"] = ms
        print(f"{name}: macro-F1={f1_score(df['label_id'], preds, average='macro'):.4f}  {ms:.3f} ms/example")
    if device.type == "cuda":
        info["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1024 ** 3
    save_json(info, f"{args.out}/info.json")


if __name__ == "__main__":
    main()
