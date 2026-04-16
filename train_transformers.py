from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")

from transformers import AutoModelForSequenceClassification, AutoTokenizer


DATA_PATH = Path("output.csv")
ARTIFACTS_DIR = Path("artifacts")
OUTPUT_DIR = ARTIFACTS_DIR / "transformers_models"
MODEL_ID = os.getenv("MODEL_ID", "alexyalunin/RuBioRoBERTa")
TEXT_COLUMN = "text"
TASK_COLUMNS = ("urgency", "injury")
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "192"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
DEFAULT_TRAIN_BATCH_SIZE = "2" if "RuBioRoBERTa" in MODEL_ID else "8"
DEFAULT_EVAL_BATCH_SIZE = "4" if "RuBioRoBERTa" in MODEL_ID else "16"
TRAIN_BATCH_SIZE = int(os.getenv("TRAIN_BATCH_SIZE", DEFAULT_TRAIN_BATCH_SIZE))
EVAL_BATCH_SIZE = int(os.getenv("EVAL_BATCH_SIZE", DEFAULT_EVAL_BATCH_SIZE))
NUM_EPOCHS = int(os.getenv("NUM_EPOCHS", "4"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
LOCAL_FILES_ONLY = os.getenv("LOCAL_FILES_ONLY", "0").lower() in {"1", "true", "yes"}
UNFREEZE_LAST_N_LAYERS = int(os.getenv("UNFREEZE_LAST_N_LAYERS", "1"))


class EncodedTextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required_columns = [TEXT_COLUMN, *TASK_COLUMNS]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required_columns).copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()
    df = df[df[TEXT_COLUMN].ne("")]
    return df


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    label_encoders: dict[str, LabelEncoder] = {}
    for column in TASK_COLUMNS:
        encoder = LabelEncoder()
        df[f"{column}_id"] = encoder.fit_transform(df[column])
        label_encoders[column] = encoder
    return df, label_encoders


def split_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    stratify_target = df["urgency"] if df["urgency"].value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify_target,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def freeze_backbone(model: AutoModelForSequenceClassification) -> None:
    for param in model.parameters():
        param.requires_grad = False

    for name, param in model.named_parameters():
        if "classifier" in name or "pooler" in name:
            param.requires_grad = True

    if UNFREEZE_LAST_N_LAYERS <= 0:
        return

    last_layer_index = getattr(model.config, "num_hidden_layers", 0) - 1
    for offset in range(UNFREEZE_LAST_N_LAYERS):
        layer_index = last_layer_index - offset
        if layer_index < 0:
            break
        for name, param in model.named_parameters():
            if f".layer.{layer_index}." in name or f".layers.{layer_index}." in name:
                param.requires_grad = True


def build_model_inputs(batch: dict[str, torch.Tensor], device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    labels = batch["labels"].to(device)
    model_inputs = {
        key: value.to(device)
        for key, value in batch.items()
        if key != "labels"
    }
    return model_inputs, labels


def compute_class_weights(labels: list[int], num_labels: int) -> torch.Tensor:
    label_tensor = torch.tensor(labels, dtype=torch.long)
    counts = torch.bincount(label_tensor, minlength=num_labels).float()
    counts = torch.clamp(counts, min=1.0)
    weights = counts.sum() / counts
    return weights / weights.mean()


def run_epoch(
    model,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    class_weights: torch.Tensor,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    class_weights = class_weights.to(device)

    for batch in loader:
        model_inputs, labels = build_model_inputs(batch, device)
        optimizer.zero_grad()
        outputs = model(**model_inputs)
        loss = F.cross_entropy(outputs.logits, labels, weight=class_weights)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_items += batch_size

    return total_loss / max(total_items, 1)


def evaluate(
    model,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
) -> tuple[float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    predictions: list[int] = []
    labels: list[int] = []
    class_weights = class_weights.to(device)

    with torch.no_grad():
        for batch in loader:
            model_inputs, batch_labels = build_model_inputs(batch, device)
            outputs = model(**model_inputs)
            loss = F.cross_entropy(outputs.logits, batch_labels, weight=class_weights)
            logits = outputs.logits

            batch_size = batch_labels.size(0)
            total_loss += loss.item() * batch_size
            total_items += batch_size

            predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
            labels.extend(batch_labels.cpu().tolist())

    return total_loss / max(total_items, 1), predictions, labels


def train_single_task(
    task_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label_encoders: dict[str, LabelEncoder],
    tokenizer,
    device: torch.device,
) -> dict[str, object]:
    task_output_dir = OUTPUT_DIR / task_name
    task_output_dir.mkdir(parents=True, exist_ok=True)
    label_column = f"{task_name}_id"
    num_labels = len(label_encoders[task_name].classes_)

    train_dataset = EncodedTextDataset(
        train_df[TEXT_COLUMN].tolist(),
        train_df[label_column].tolist(),
        tokenizer,
    )
    val_dataset = EncodedTextDataset(
        val_df[TEXT_COLUMN].tolist(),
        val_df[label_column].tolist(),
        tokenizer,
    )

    train_loader = DataLoader(train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    class_weights = compute_class_weights(train_df[label_column].tolist(), num_labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
        use_safetensors=False,
        local_files_only=LOCAL_FILES_ONLY,
    )
    freeze_backbone(model)
    model.to(device)

    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=LEARNING_RATE,
    )

    best_state = None
    best_val_loss = float("inf")
    best_predictions: list[int] = []
    best_labels: list[int] = []

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, class_weights)
        val_loss, val_predictions, val_labels = evaluate(model, val_loader, device, class_weights)
        print(
            f"  epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_acc={accuracy_score(val_labels, val_predictions):.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_predictions = val_predictions
            best_labels = val_labels
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    model.save_pretrained(task_output_dir, safe_serialization=False)
    tokenizer.save_pretrained(task_output_dir)

    report = classification_report(
        best_labels,
        best_predictions,
        labels=list(range(num_labels)),
        target_names=[str(label) for label in label_encoders[task_name].classes_],
        output_dict=True,
        zero_division=0,
    )

    summary_metrics = {
        "accuracy": accuracy_score(best_labels, best_predictions),
        "f1_weighted": f1_score(best_labels, best_predictions, average="weighted"),
        "best_val_loss": best_val_loss,
    }

    return {
        "task": task_name,
        "num_labels": num_labels,
        "metrics": summary_metrics,
        "classification_report": report,
    }


def main() -> None:
    print("=" * 50)
    print("Training transformers models")
    print("=" * 50)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df = load_dataframe()
    df, label_encoders = encode_labels(df)
    train_df, val_df = split_dataframe(df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Dataset size: {len(df)}")
    print(f"Train size: {len(train_df)}")
    print(f"Validation size: {len(val_df)}")
    print(f"Model: {MODEL_ID}")
    print(f"Device: {device}")
    print(f"Local files only: {LOCAL_FILES_ONLY}")
    print(f"Unfreeze last N layers: {UNFREEZE_LAST_N_LAYERS}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=LOCAL_FILES_ONLY)
    results = {}
    for task_name in TASK_COLUMNS:
        print(f"\nTraining task: {task_name}")
        results[task_name] = train_single_task(
            task_name,
            train_df,
            val_df,
            label_encoders,
            tokenizer,
            device,
        )
        print(json.dumps(results[task_name]["metrics"], ensure_ascii=False, indent=2))

    metadata = {
        "model_id": MODEL_ID,
        "tasks": list(TASK_COLUMNS),
        "max_length": MAX_LENGTH,
        "train_batch_size": TRAIN_BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "num_epochs": NUM_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "unfreeze_last_n_layers": UNFREEZE_LAST_N_LAYERS,
        "results": results,
        "aggregate_f1_weighted": sum(
            results[task]["metrics"]["f1_weighted"] for task in TASK_COLUMNS
        ) / len(TASK_COLUMNS),
    }

    with (OUTPUT_DIR / "label_encoders.pkl").open("wb") as file:
        pickle.dump(label_encoders, file)

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nArtifacts saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
