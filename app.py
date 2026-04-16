from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request


os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")


BASE_DIR = Path(__file__).resolve().parent
TRANSFORMERS_DIR = BASE_DIR / "artifacts" / "transformers_models"
BASELINE_ARTIFACT = BASE_DIR / "artifacts" / "emergency_text_classifier.pkl"
BASELINE_METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
TRANSFORMERS_METADATA_PATH = TRANSFORMERS_DIR / "metadata.json"
VALID_SERVICE_MODES = {"auto", "baseline", "transformers"}
SERVICE_MODE = os.getenv("SERVICE_MODE", "auto")


class TransformersService:
    def __init__(self, model_root: Path) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.label_encoders = pickle.loads((model_root / "label_encoders.pkl").read_bytes())
        self.metadata = read_json(TRANSFORMERS_METADATA_PATH)
        self.model_name = str(self.metadata.get("model_id", "unknown"))
        self.max_length = int(self.metadata.get("max_length", 192))
        self.models = {}
        self.tokenizers = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for task in ("urgency", "injury"):
            task_dir = model_root / task
            tokenizer = AutoTokenizer.from_pretrained(task_dir, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                task_dir,
                local_files_only=True,
                use_safetensors=False,
            )
            model.to(self.device)
            model.eval()
            self.tokenizers[task] = tokenizer
            self.models[task] = model

    def _predict_task(self, task: str, text: str) -> dict[str, object]:
        tokenizer = self.tokenizers[task]
        model = self.models[task]
        encoder = self.label_encoders[task]

        encoded = tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            pred_idx = int(torch.argmax(probs).item())

        return {
            "label": str(encoder.inverse_transform([pred_idx])[0]),
            "id": pred_idx,
            "scores": {
                str(label): float(probs[idx].item())
                for idx, label in enumerate(encoder.classes_)
            },
        }

    def predict(self, text: str) -> dict[str, object]:
        return {
            "model_type": "transformers",
            "model_name": self.model_name,
            "urgency": self._predict_task("urgency", text),
            "injury": self._predict_task("injury", text),
        }


class BaselineService:
    def __init__(self, artifact_path: Path) -> None:
        payload = pickle.loads(artifact_path.read_bytes())
        self.model = payload["model"]
        self.label_encoders = payload["label_encoders"]
        self.metrics = payload.get("metrics", {})
        self.model_name = "TF-IDF + LogisticRegression"

    def predict(self, text: str) -> dict[str, object]:
        pred = self.model.predict([text])[0]
        proba = self.model.predict_proba([text])
        urgency_id = int(pred[0])
        injury_id = int(pred[1])

        urgency_scores = {
            str(label): float(proba[0][0][idx])
            for idx, label in enumerate(self.label_encoders["urgency"].classes_)
        }
        injury_scores = {
            str(label): float(proba[1][0][idx])
            for idx, label in enumerate(self.label_encoders["injury"].classes_)
        }

        return {
            "model_type": "baseline",
            "model_name": self.model_name,
            "urgency": {
                "label": str(self.label_encoders["urgency"].inverse_transform([urgency_id])[0]),
                "id": urgency_id,
                "scores": urgency_scores,
            },
            "injury": {
                "label": str(self.label_encoders["injury"].inverse_transform([injury_id])[0]),
                "id": injury_id,
                "scores": injury_scores,
            },
        }


def read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_service_mode(value: str | None) -> str:
    mode = (value or "auto").strip().lower()
    return mode if mode in VALID_SERVICE_MODES else "auto"


def has_baseline_artifacts() -> bool:
    return BASELINE_ARTIFACT.exists()


def has_transformers_artifacts() -> bool:
    return (TRANSFORMERS_DIR / "label_encoders.pkl").exists()


def get_baseline_score() -> float | None:
    metrics = read_json(BASELINE_METRICS_PATH)
    scores = [
        metrics.get("urgency_f1_weighted"),
        metrics.get("injury_f1_weighted"),
    ]
    valid_scores = [score for score in scores if isinstance(score, (int, float))]
    if not valid_scores:
        return None
    return float(sum(valid_scores) / len(valid_scores))


def get_transformers_score() -> float | None:
    metadata = read_json(TRANSFORMERS_METADATA_PATH)
    aggregate = metadata.get("aggregate_f1_weighted")
    if isinstance(aggregate, (int, float)):
        return float(aggregate)

    results = metadata.get("results", {})
    scores = []
    if isinstance(results, dict):
        for task_name in ("urgency", "injury"):
            task = results.get(task_name, {})
            if not isinstance(task, dict):
                continue
            metrics = task.get("metrics", {})
            if not isinstance(metrics, dict):
                continue
            score = metrics.get("f1_weighted")
            if isinstance(score, (int, float)):
                scores.append(score)

    if not scores:
        return None
    return float(sum(scores) / len(scores))


def get_transformers_model_name() -> str:
    metadata = read_json(TRANSFORMERS_METADATA_PATH)
    return str(metadata.get("model_id", "RuBioRoBERTa"))


def get_model_scores() -> dict[str, float | None]:
    return {
        "baseline": get_baseline_score(),
        "transformers": get_transformers_score(),
    }


def resolve_service_mode(requested_mode: str | None = None) -> str:
    mode = normalize_service_mode(requested_mode if requested_mode is not None else SERVICE_MODE)
    has_transformers = has_transformers_artifacts()
    has_baseline = has_baseline_artifacts()

    if mode == "transformers":
        return "transformers" if has_transformers else "baseline"
    if mode == "baseline":
        return "baseline" if has_baseline else "transformers"

    baseline_score = get_baseline_score()
    transformers_score = get_transformers_score()

    if has_transformers and has_baseline:
        if baseline_score is not None and transformers_score is not None:
            return "baseline" if baseline_score >= transformers_score else "transformers"
        return "transformers"
    if has_transformers:
        return "transformers"
    if has_baseline:
        return "baseline"
    raise FileNotFoundError("No trained model artifacts found.")


def get_mode_label(mode: str) -> str:
    return {
        "auto": "Авто",
        "baseline": "Быстрая",
        "transformers": "Нейросетевая",
    }.get(mode, mode)


def get_model_catalog() -> list[dict[str, object]]:
    scores = get_model_scores()
    recommended_mode = resolve_service_mode("auto")
    baseline_score = scores["baseline"]
    transformers_score = scores["transformers"]

    auto_score = scores.get(recommended_mode)
    baseline_note = "Рекомендуется для операторской работы." if recommended_mode == "baseline" else "Резервный быстрый режим."
    transformers_note = (
        "Лучший вариант по метрикам на текущих данных."
        if recommended_mode == "transformers"
        else "Глубже по архитектуре, но на текущем датасете слабее baseline."
    )

    return [
        {
            "id": "auto",
            "label": "Авто",
            "short_label": "Авто",
            "available": has_baseline_artifacts() or has_transformers_artifacts(),
            "recommended": True,
            "model_name": "Автовыбор",
            "speed_label": "Адаптивно",
            "quality_score": auto_score,
            "quality_note": f"Сейчас выбирается режим: {get_mode_label(recommended_mode).lower()}.",
            "description": "Система сама возьмёт лучший доступный вариант по сохранённым метрикам.",
        },
        {
            "id": "baseline",
            "label": "Быстрая",
            "short_label": "Быстрая",
            "available": has_baseline_artifacts(),
            "recommended": recommended_mode == "baseline",
            "model_name": "TF-IDF + LogisticRegression",
            "speed_label": "Быстро",
            "quality_score": baseline_score,
            "quality_note": baseline_note,
            "description": "Лёгкая модель с мгновенным откликом и стабильной работой на CPU.",
        },
        {
            "id": "transformers",
            "label": "Нейросетевая",
            "short_label": "Нейросеть",
            "available": has_transformers_artifacts(),
            "recommended": recommended_mode == "transformers",
            "model_name": get_transformers_model_name(),
            "speed_label": "Медленнее",
            "quality_score": transformers_score,
            "quality_note": transformers_note,
            "description": "Тяжёлая языковая модель для более глубокого учёта контекста жалобы.",
        },
    ]


service_cache: dict[str, object] = {}


def load_service(requested_mode: str | None = None):
    selected_mode = resolve_service_mode(requested_mode)
    cached = service_cache.get(selected_mode)
    if cached is not None:
        return cached

    if selected_mode == "transformers":
        service = TransformersService(TRANSFORMERS_DIR)
    elif selected_mode == "baseline":
        service = BaselineService(BASELINE_ARTIFACT)
    else:
        raise FileNotFoundError("No trained model artifacts found.")

    service_cache[selected_mode] = service
    return service


def get_active_service_payload(requested_mode: str | None = None) -> dict[str, str]:
    selected_mode = resolve_service_mode(requested_mode)
    service = load_service(selected_mode)
    return {
        "active_service_mode": selected_mode,
        "active_model": type(service).__name__,
        "active_model_name": getattr(service, "model_name", "unknown"),
    }


app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.jinja_env.auto_reload = True


@app.get("/")
def index():
    active_payload = get_active_service_payload()
    requested_mode = normalize_service_mode(SERVICE_MODE)
    recommended_mode = resolve_service_mode("auto")
    return render_template(
        "index.html",
        **active_payload,
        requested_service_mode=requested_mode,
        recommended_service_mode=recommended_mode,
        active_service_mode_label=get_mode_label(active_payload["active_service_mode"]),
        recommended_service_mode_label=get_mode_label(recommended_mode),
        model_scores=get_model_scores(),
        model_catalog=get_model_catalog(),
    )


@app.get("/info")
def info():
    active_payload = get_active_service_payload()
    return jsonify(
        {
            "status": "ok",
            "service": "emergency-classifier",
            **active_payload,
            "requested_service_mode": normalize_service_mode(SERVICE_MODE),
            "recommended_service_mode": resolve_service_mode("auto"),
            "model_scores": get_model_scores(),
            "model_catalog": get_model_catalog(),
            "routes": {
                "ui": "/",
                "health": "/health",
                "info": "/info",
                "predict": "/predict",
            },
            "example": {
                "method": "POST",
                "path": "/predict",
                "json": {
                    "text": "У пациента боль в груди и одышка",
                    "model_mode": "auto",
                },
            },
        }
    )


@app.get("/health")
def health():
    active_payload = get_active_service_payload()
    return jsonify(
        {
            "status": "ok",
            **active_payload,
            "requested_service_mode": normalize_service_mode(SERVICE_MODE),
            "recommended_service_mode": resolve_service_mode("auto"),
            "model_scores": get_model_scores(),
        }
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Field 'text' is required."}), 400

    requested_mode = normalize_service_mode(payload.get("model_mode"))
    served_mode = resolve_service_mode(requested_mode)
    service = load_service(served_mode)
    result = service.predict(text)
    result["text"] = text
    result["requested_service_mode"] = requested_mode
    result["served_service_mode"] = served_mode
    result["recommended_service_mode"] = resolve_service_mode("auto")
    result["mode_fallback"] = requested_mode not in {"auto", served_mode}
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
