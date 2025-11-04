import argparse
import os
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from datasets import load_dataset, Audio
import evaluate


def normalize_text_minimal(text: str) -> str:
    import unicodedata, re
    if text is None:
        return ""
    text = text.lower()
    kept: List[str] = []
    spaces = set("\u0020\u00A0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200A\u202F\u205F\u3000\n\t\r")
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("L") or cat.startswith("N") or ch in spaces:
            kept.append(ch)
    s = "".join(kept)
    return re.sub(r"\s+", " ", s).strip()


def collate_batch(batch: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, List[List[int]], torch.Tensor, List[str]]:
    wavs = [torch.tensor(s["wave"], dtype=torch.float32) for s in batch]
    lengths = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True, padding_value=0.0)
    labels = [s["labels"] for s in batch]
    label_lens = torch.tensor([len(l) for l in labels], dtype=torch.long)
    flat_labels = torch.tensor([i for seq in labels for i in seq], dtype=torch.long)
    texts = [s["text"] for s in batch]
    return padded, lengths, labels, (flat_labels, label_lens), texts


def run(args: argparse.Namespace) -> None:
    from transformers import set_seed
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading GigaAM (GitHub, seminar-style)...")
    import gigaam
    from gigaam import GigaAMASR

    cache_dir = os.path.expanduser("~/.cache/gigaam")
    os.makedirs(cache_dir, exist_ok=True)
    _, model_path = gigaam._download_model(args.gigaam_variant, cache_dir)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    try:
        ckpt["cfg"].encoder.flash_attn = False
    except Exception:
        pass
    model = GigaAMASR(ckpt["cfg"])
    _ = model.load_state_dict(ckpt["state_dict"], strict=False)
    model.train()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = model.to(device)

    tokenizer = model.decoding.tokenizer
    vocab = list(ckpt["cfg"].decoding.vocabulary)
    char_to_id = {ch: i for i, ch in enumerate(vocab)}
    vocab_size = len(vocab) + 1  # + blank ('|')
    blank_index = vocab_size - 1

    print("Preparing FLEURS dataset...")
    raw = load_dataset(args.dataset_name, args.dataset_config)
    raw = raw.cast_column("audio", Audio(sampling_rate=16000))

    def map_train(ex):
        audio = ex["audio"]
        wave = np.asarray(audio["array"], dtype=np.float32)
        text = ex.get("raw_transcription") or ex.get("transcription") or ex.get("text") or ""
        norm_text = normalize_text_minimal(text)
        label_ids = [char_to_id[ch] for ch in norm_text if ch in char_to_id]
        return {"wave": wave, "labels": label_ids, "text": norm_text}

    ds_train = raw.get("train").map(map_train, remove_columns=raw["train"].column_names) if raw.get("train") else None
    ds_val = raw.get("validation").map(map_train, remove_columns=raw["validation"].column_names) if raw.get("validation") else None

    if ds_train is not None:
        ds_train = ds_train.filter(lambda ex: len(ex["labels"]) > 0)
    if ds_val is not None:
        ds_val = ds_val.filter(lambda ex: len(ex["labels"]) > 0)

    if args.max_train_samples is not None and ds_train is not None:
        ds_train = ds_train.select(range(min(args.max_train_samples, len(ds_train))))
    if args.max_eval_samples is not None and ds_val is not None:
        ds_val = ds_val.select(range(min(args.max_eval_samples, len(ds_val))))

    train_loader = DataLoader(ds_train, batch_size=args.train_batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_batch) if ds_train else None
    val_loader = DataLoader(ds_val, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch) if ds_val else None

    criterion = nn.CTCLoss(blank=blank_index, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    global_step = 0
    best_wer = None
    wer_metric = evaluate.load("wer")

    def evaluate_model(max_batches: Optional[int] = None) -> float:
        if val_loader is None:
            return 1.0
        model.eval()
        preds: List[str] = []
        refs: List[str] = []
        with torch.no_grad():
            counted = 0
            for waves, lengths, _, _, texts in val_loader:
                waves = waves.to(device)
                lengths = lengths.to(device)
                encoded, enc_len = model.forward(waves, lengths)
                pred_str = model.decoding.decode(model.head, encoded, enc_len) 
                preds.extend([normalize_text_minimal(s) for s in pred_str])
                refs.extend(list(texts))
                counted += 1
                if max_batches is not None and counted >= max_batches:
                    break
        wer = wer_metric.compute(predictions=preds[: len(refs)], references=refs)
        model.train()
        return float(wer)

    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)

    log_path = os.path.join(args.output_dir, "step_metrics.jsonl")

    for epoch in range(int(args.num_train_epochs)):
        if train_loader is None:
            break
        for waves, lengths, labels_list, (flat_labels, label_lens), _ in train_loader:
            waves = waves.to(device)
            lengths = lengths.to(device)
            flat_labels = flat_labels.to(device)
            label_lens = label_lens.to(device)

            optimizer.zero_grad()
            encoded, enc_len = model.forward(waves, lengths)
            logits = model.head(encoded)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            loss = criterion(log_probs, flat_labels, enc_len, label_lens)
            loss.backward()
            optimizer.step()

            global_step += 1

            if args.logging_steps and global_step % args.logging_steps == 0:
                msg = f"epoch {epoch} step {global_step} loss {loss.item():.4f}"
                print(msg)
                try:
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps({"epoch": epoch, "step": global_step, "loss": float(loss.item())}) + "\n")
                except Exception:
                    pass

            if args.save_steps and global_step % args.save_steps == 0:
                ckpt_path = os.path.join(args.output_dir, "checkpoints", f"step_{global_step}.pt")
                torch.save({"state_dict": model.state_dict()}, ckpt_path)

            if args.eval_steps and val_loader is not None and global_step % args.eval_steps == 0:
                wer = evaluate_model(max_batches=args.eval_max_batches)
                print(f"eval step {global_step} WER {wer:.4f}")
                try:
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps({"epoch": epoch, "step": global_step, "wer": float(wer)}) + "\n")
                except Exception:
                    pass
                if best_wer is None or wer < best_wer:
                    best_wer = wer
                    torch.save({"state_dict": model.state_dict()}, os.path.join(args.output_dir, "best.pt"))
                    print(f"best improved -> {best_wer:.4f}; saved best.pt")

    torch.save({"state_dict": model.state_dict()}, os.path.join(args.output_dir, "last.pt"))
    final_wer = evaluate_model()
    with open(os.path.join(args.output_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"wer": final_wer}, f, ensure_ascii=False, indent=2)
    print(f"Validation WER: {final_wer:.4f}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="")
    p.add_argument("--gigaam-variant", type=str, default="ctc", help="ctc | v2_ctc | rnnt | v2_rnnt")
    p.add_argument("--dataset-name", type=str, default="google/fleurs")
    p.add_argument("--dataset-config", type=str, default="ru_ru")
    p.add_argument("--output-dir", type=str, default="./output")
    p.add_argument("--num-train-epochs", type=float, default=3.0)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--train-batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--logging-steps", type=int, default=50)
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--eval-max-batches", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-eval-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    run(build_argparser().parse_args())


