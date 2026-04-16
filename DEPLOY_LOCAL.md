# Local Deploy

## Train transformers models

```bash
python3 train_transformers.py
```

Artifacts will be saved to `artifacts/transformers_models/`.

## Start local API

```bash
python3 app.py
```

API will listen on `http://127.0.0.1:8000`.

Open the web page at `http://127.0.0.1:8000/`.

## Test prediction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"У пациента сильная боль в груди, одышка и холодный пот"}'
```

If transformers artifacts are not available yet, the API automatically falls back to the local baseline model from `artifacts/emergency_text_classifier.pkl`.
