# LLM in Emergency

Локальный проект для классификации текстовых описаний экстренных состояний пациента.

Система принимает свободный текст жалобы или краткое описание состояния и возвращает:

- `urgency` — уровень срочности
- `injury` — наиболее вероятную категорию состояния

В проекте есть веб-интерфейс для оператора, локальный API и два режима инференса:

- быстрая baseline-модель: `TF-IDF + LogisticRegression`
- более тяжёлая `transformers`-модель: `RuBioRoBERTa`

По текущим сохранённым метрикам baseline-модель работает лучше на данном датасете, поэтому интерфейс по умолчанию рекомендует именно её.

## Что внутри

- `app.py` — Flask-приложение с UI и API
- `train_transformers.py` — обучение `transformers`-моделей для `urgency` и `injury`
- `llm in emergency.ipynb` — ноутбук с baseline-пайплайном
- `output.csv` — исходный датасет
- `templates/index.html` — HTML-шаблон интерфейса
- `static/styles.css` — стили интерфейса
- `static/app.js` — логика UI и вызов `/predict`
- `artifacts/emergency_text_classifier.pkl` — baseline-модель
- `artifacts/metrics.json` — метрики baseline-модели
- `artifacts/transformers_models/metadata.json` — метрики `transformers`-модели
- `PROJECT_TZ.docx` — проектное описание / ТЗ
- `DEPLOY_LOCAL.md` — краткая инструкция по локальному запуску

## Метрики

### Baseline

- `urgency_accuracy`: `0.6842`
- `urgency_f1_weighted`: `0.6542`
- `injury_accuracy`: `0.8289`
- `injury_f1_weighted`: `0.8215`

### Transformers

- backbone: `alexyalunin/RuBioRoBERTa`
- `aggregate_f1_weighted`: `0.4320`

Важно: большие веса `transformers` (`pytorch_model.bin`) в репозиторий не включены, потому что они слишком велики для обычного GitHub-репозитория. В репозитории сохранены только конфигурации, токенизаторы и метаданные.

## Локальный запуск

Минимально нужны Python 3.10+ и установленные библиотеки:

```bash
pip install flask torch transformers scikit-learn pandas
```

Запуск интерфейса:

```bash
python3 app.py
```

После этого интерфейс будет доступен по адресу:

```text
http://127.0.0.1:8000
```

## API

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Предсказание

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "У пациента сильная боль в груди, одышка и холодный пот",
    "model_mode": "auto"
  }'
```

Допустимые режимы:

- `auto`
- `baseline`
- `transformers`

## Обучение

### Переобучить transformers

```bash
python3 train_transformers.py
```

Артефакты будут сохранены в:

```text
artifacts/transformers_models/
```

## Какой режим выбирать

- `auto` — система сама выберет лучший режим по сохранённым метрикам
- `baseline` — быстрее, стабильнее на CPU, сейчас точнее на этом датасете
- `transformers` — тяжелее и медленнее, но архитектурно гибче для дальнейших экспериментов

## Что можно улучшить дальше

- добавить `requirements.txt` или `pyproject.toml`
- вынести настройки в `.env`
- сделать повторяемую оценку через cross-validation
- хранить тяжёлые веса через Git LFS или Hugging Face Hub
- добавить Docker-сборку
- добавить нормальное логирование запросов

## Совместная работа с коллегами

Рекомендуемый рабочий процесс:

1. Один человек пушит в `main` только проверенные изменения.
2. Каждый новый кусок работы делается в отдельной ветке.
3. После завершения ветка отправляется на GitHub.
4. Затем создаётся Pull Request в `main`.
5. Второй человек смотрит изменения, комментирует и подтверждает merge.

Пример рабочего цикла:

```bash
git checkout -b feature/improve-ui
git add .
git commit -m "Improve operator UI"
git push -u origin feature/improve-ui
```

Дальше на GitHub:

- открываешь Pull Request из `feature/improve-ui` в `main`
- коллега делает review
- после согласования PR мержится

## Как поделиться репозиторием с коллегой

Есть два основных варианта.

### Вариант 1. Коллега как collaborator

Подходит, если это ваш общий приватный или публичный рабочий репозиторий.

На GitHub:

1. Открой репозиторий.
2. Зайди в `Settings`.
3. Открой `Collaborators` или `Collaborators and teams`.
4. Нажми `Add people`.
5. Добавь GitHub-аккаунт коллеги.

После этого коллега сможет:

- клонировать репозиторий
- создавать ветки
- пушить свои ветки
- открывать Pull Request

### Вариант 2. Коллега делает fork

Подходит, если не хочешь сразу давать прямой доступ в основной репозиторий.

Тогда коллега:

1. делает `Fork`
2. работает в своей копии
3. открывает Pull Request из fork в ваш `main`

### Что лучше выбрать

- если вы работаете вместе постоянно: лучше `Collaborator + PR`
- если это внешний человек или временная помощь: лучше `Fork + PR`

## Лицензия

Лицензия пока не добавлена отдельно. Если проект планируется для открытой разработки, лучше явно добавить `MIT` или другую подходящую лицензию.
