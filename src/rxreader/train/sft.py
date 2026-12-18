"""QLoRA fine-tuning of the local VLM on the synthetic mix. torch/transformers/peft/trl are imported lazily
(`train` extra). The training entry point is unverified until the Kaggle smoke test."""

import argparse
import json
import os
from pathlib import Path

from rxreader.extract.local import BASE_MODEL, generate, load_image
from rxreader.extract.prompt import parse_output
from rxreader.schema import GoldLine, Prescription
from rxreader.train.format import to_chat

LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def _read(split_dir: Path, name: str, task: str) -> list[dict]:
    rows = []
    for line in (split_dir / f"{name}.jsonl").read_text().splitlines():
        rec = json.loads(line)
        rows.append({"image": str(split_dir / rec["image"]), "target": rec["target"], "task": task})
    return rows


def load_mix(data: Path, split: str) -> list[dict]:
    """Every page and every word of a split; image paths resolved against the jsonl directory."""
    return _read(data / split, "pages", "page") + _read(data / split, "words", "word")


def val_page_gold(data: Path, n: int) -> list[tuple[str, list[GoldLine]]]:
    pages = _read(data / "val", "pages", "page")[:n]
    return [
        (p["image"], [GoldLine(**ln.model_dump(), generic=ln.drug) for ln in Prescription.model_validate_json(p["target"]).lines])
        for p in pages
    ]


def mask_prompt(input_ids: list[int], assistant_start: list[int]) -> list[int]:
    """Labels: -100 up to and including the last `assistant_start` marker, ids after it."""
    n = len(assistant_start)
    for i in range(len(input_ids) - n, -1, -1):
        if input_ids[i : i + n] == assistant_start:
            return [-100] * (i + n) + input_ids[i + n :]
    return [-100] * len(input_ids)


class Collator:
    def __init__(self, processor):
        self.processor = processor
        self.marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch: list[dict]) -> dict:
        texts, images = [], []
        for ex in batch:
            messages = to_chat(ex["image"], ex["target"], ex["task"])["messages"]
            for m in messages:  # the processor takes images separately
                m["content"] = [{"type": "image"} if c["type"] == "image" else c for c in m["content"]]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False))
            images.append(load_image(ex["image"]))
        enc = self.processor(text=texts, images=images, padding=True, return_tensors="pt")
        labels = []
        for row, mask in zip(enc["input_ids"].tolist(), enc["attention_mask"].tolist()):
            lab = mask_prompt(row, self.marker)
            labels.append([-100 if m == 0 else x for x, m in zip(lab, mask)])
        import torch

        enc["labels"] = torch.tensor(labels)
        return enc


def val_f1(model, processor, data: Path, n: int = 100) -> tuple[float, float, float]:
    from rxreader.eval.metrics import f1, score_page

    scores = []
    for image, gold in val_page_gold(data, n):
        pieces, _, _ = generate(model, processor, Path(image))
        scores.append(score_page(image, parse_output("".join(pieces)).lines, gold))
    return f1(scores)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after this many steps")
    ap.add_argument("--push", metavar="REPO", help="push the adapter to this Hub repo using HF_TOKEN")
    args = ap.parse_args(argv)
    if args.push and not os.environ.get("HF_TOKEN"):
        raise SystemExit("--push needs HF_TOKEN in the environment")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig, SFTTrainer

    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ),
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(args.out),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            fp16=args.fp16,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=10,
            report_to="none",
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
        train_dataset=Dataset.from_list(load_mix(args.data, "train")),
        eval_dataset=Dataset.from_list(load_mix(args.data, "val")),
        data_collator=Collator(processor),
        processing_class=processor,
        peft_config=LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=LORA_TARGETS, task_type="CAUSAL_LM"
        ),
    )
    trainer.model.config.use_cache = True
    trainer.model.eval()
    with trainer.model.disable_adapter():  # base model on the same 100 pages, for the go/no-go
        bp, br, bf = val_f1(trainer.model, processor, args.data)
    print(f"BASE val-page F1 on 100 pages: precision {bp:.3f} recall {br:.3f} f1 {bf:.3f}")
    trainer.model.config.use_cache = False
    trainer.model.train()
    trainer.train()
    trainer.save_model(str(args.out))
    trainer.model.gradient_checkpointing_disable()
    trainer.model.config.use_cache = True
    trainer.model.eval()
    p, r, f = val_f1(trainer.model, processor, args.data)
    print(f"FINE-TUNED val-page F1 on 100 pages: precision {p:.3f} recall {r:.3f} f1 {f:.3f}")
    if args.push:
        trainer.model.push_to_hub(args.push, token=os.environ["HF_TOKEN"], private=True)


if __name__ == "__main__":
    main()
