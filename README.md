# Model Training Module

Модуль обучения ML-моделей для системы автоматизации Service Desk компании **ООО «ПлатФлоу»** (PayFlow).

Задача модуля — научить систему автоматически определять **отдел-получатель** входящего обращения клиента по тексту сообщения. Для этого используются синтетические тикеты и корпоративная база знаний, подготовленные модулем `Dataset_generation`.

---

## Содержание

1. [Место в системе](#место-в-системе)
2. [Архитектура](#архитектура)
3. [Данные](#данные)
4. [Схема базы SQLite](#схема-базы-sqlite)
5. [Скрипты](#скрипты)
6. [ML-пайплайн](#ml-пайплайн)
7. [Выходные артефакты](#выходные-артефакты)
8. [Установка и запуск](#установка-и-запуск)
9. [Структура проекта](#структура-проекта)
10. [Решение проблем](#решение-проблем)

---

## Место в системе

Модуль входит в цепочку подготовки и использования ML-компонентов:

```
Dataset_generation          model-training              inference-сервис
──────────────────          ──────────────              ─────────────────
LLM генерирует:      →     SQLite + обучение     →     маршрутизация тикетов
• тикеты                    классификаторов           поиск по базе знаний
• регламенты KB
```

| Этап | Модуль | Результат |
|------|--------|-----------|
| 1 | `Dataset_generation` | JSON-тикеты, Markdown-регламенты |
| 2 | **model-training** (этот модуль) | `data/payflow.db`, обученные модели |
| 3 | inference-сервис (Telegram / API) | Автоматическая классификация обращений |

Исходные JSON и Markdown после миграции в SQLite **не хранятся** в репозитории — единственный источник данных внутри проекта: **`data/payflow.db`**.

---

## Архитектура

```mermaid
flowchart TB
    subgraph data [Данные]
        DB[(data/payflow.db)]
        T[tickets — 10 000 записей]
        KB[kb_documents — 100 документов]
        DB --> T
        DB --> KB
    end

    subgraph training [Обучение]
        TC[train_classifier.py]
        TV[train_class_vector.py]
        FT[fine_tuning.py]
    end

    subgraph output [Артефакты]
        M[models/dept_classifier.pkl]
        SC[saved_classifiers/]
        SF[saved_finetuned_models/]
        CSV[classifier_benchmark*.csv]
    end

    T --> TC & TV & FT
    TC --> M
    TV --> SC & CSV
    FT --> SF & CSV
    KB -.->|для RAG / inference| INF[inference-сервис]
    M -.-> INF
```

**Классификация департамента** строится по **первому сообщению клиента** в тикете (`client_message`). База знаний (`kb_documents`) используется скриптами обучения классификатора напрямую не участвует, но хранится в той же БД для downstream-модулей (семантический поиск, RAG, подсказки оператору).

---

## Данные

### Объём

| Таблица | Записей | Описание |
|---------|---------|----------|
| `tickets` | 10 000 | Синтетические обращения Service Desk |
| `kb_documents` | 100 | Регламенты, FAQ, скрипты, инструкции |

### Отделы (классы классификатора)

| Отдел | Тикетов |
|-------|---------|
| Техподдержка | 2 194 |
| Аналитика | 2 445 |
| Работа с клиентами | 2 098 |
| Задолженность | 1 677 |
| Продажи | 1 586 |

### Типы документов KB

По 20 документов на каждый отдел (5 отделов × 4 типа):

| `doc_type` | Назначение |
|------------|------------|
| `reglament` | Внутренние регламенты (ГОСТ-оформление) |
| `faq` | Частые вопросы и ответы |
| `script` | Скрипты общения с клиентом |
| `guide` | Пошаговые инструкции |

### Логическое содержимое тикета

Каждый тикет — обращение клиента в Service Desk PayFlow с диалогом и метками:

```json
{
  "ticket_id": "REG-ТП-2024-1058",
  "text": "Описание инцидента для оператора",
  "metadata": {
    "channel": "portal",
    "segment": "Partner",
    "priority": "P3-Средний"
  },
  "labels": {
    "department": "Техподдержка",
    "task_type": "api_error",
    "resolution_hours": 24.0,
    "sla_met": true
  },
  "thread": [
    {
      "role": "client",
      "text": "Здравствуйте, у нас постоянно падает интеграция с ошибкой ERROR_503..."
    },
    {
      "role": "agent",
      "text": "Добрый день! Мы проверили логи в ELK Stack..."
    }
  ]
}
```

Для обучения классификатора берётся **`thread[0].text`** — первое сообщение клиента. Оно сохраняется в колонке `client_message`.

> **Примечание о `ticket_id`:** в исходных данных встречаются повторяющиеся идентификаторы (≈1 045 уникальных на 10 000 записей). В SQLite каждая запись имеет свой автоинкрементный `id`, поэтому все 10 000 примеров сохраняются и участвуют в обучении.

---

## Схема базы SQLite

Файл: **`data/payflow.db`** (~23 MB)

### Таблица `tickets`

| Поле | Тип | Описание |
|------|-----|----------|
| `id` | INTEGER PK | Автоинкремент, уникальный ключ строки |
| `ticket_id` | TEXT | Идентификатор тикета из генератора |
| `department` | TEXT | Целевой отдел (метка классификации) |
| `task_type` | TEXT | Тип задачи (`api_error`, `demo_request`, …) |
| `text` | TEXT | Полное описание инцидента |
| `client_message` | TEXT | Первое сообщение клиента (вход модели) |
| `thread` | TEXT (JSON) | Диалог client/agent |
| `labels` | TEXT (JSON) | Все метки тикета |
| `metadata` | TEXT (JSON) | Канал, сегмент, приоритет |

### Таблица `kb_documents`

| Поле | Тип | Описание |
|------|-----|----------|
| `doc_id` | TEXT PK | Идентификатор документа (имя исходного файла) |
| `department` | TEXT | Отдел-владелец |
| `doc_type` | TEXT | `reglament` / `faq` / `script` / `guide` |
| `title` | TEXT | Заголовок из YAML frontmatter |
| `content` | TEXT | Текст документа без frontmatter |
| `source_file` | TEXT | Имя исходного `.md` файла |

### Полезные SQL-запросы

```bash
sqlite3 data/payflow.db "SELECT department, COUNT(*) FROM tickets GROUP BY department;"
sqlite3 data/payflow.db "SELECT doc_type, COUNT(*) FROM kb_documents GROUP BY doc_type;"
sqlite3 data/payflow.db "SELECT ticket_id, department, substr(client_message,1,80) FROM tickets LIMIT 5;"
```

---

## Скрипты

### `db.py` — слой доступа к данным

Общий модуль для всех скриптов обучения:

| Функция | Назначение |
|---------|------------|
| `init_db()` | Создание таблиц и индексов |
| `import_tickets_from_json()` | Импорт тикетов из папки `data_ds_payflow/` |
| `import_documents_from_md()` | Импорт регламентов из `reglaments_realistic/` |
| `load_classification_samples(augment=…)` | Выборка `{text, label}` для обучения |
| `load_kb_documents()` | Все документы KB |
| `stats()` | Статистика по базе |

### `build_db.py` — сборка базы

Собирает `data/payflow.db` из исходников (если они доступны):

- `data_ds_payflow/*.json` — тикеты
- `reglaments_realistic/*.md` — документы KB

Если база уже существует, а исходников нет — скрипт сообщает, что пересборка не требуется.

```bash
python build_db.py
```

Для пересборки из `Dataset_generation` скопируйте папки в корень `model-training/` и запустите скрипт снова.

---

### `train_classifier.py` — основная модель (рекомендуется)

**Назначение:** получить одну готовую модель для продакшена.

**Алгоритм:**
1. Загрузка 10 000 тикетов из SQLite
2. Аугментация текста (×4): оригинал, «?», «Помогите: …», замена «о»→«а»
3. Векторизация моделью `paraphrase-multilingual-MiniLM-L12-v2`
4. Обучение `LogisticRegression` (class_weight=balanced)
5. Оценка на hold-out 20% и сохранение модели

```bash
python train_classifier.py
```

**Выход:** `models/dept_classifier.pkl`

---

### `train_class_vector.py` — бенчмарк эмбеддингов

**Назначение:** сравнить 10 моделей эмбеддингов **без дообучения** и выбрать лучшую.

**Алгоритм для каждой модели:**
1. Кодирование всех текстов → временная SQLite с векторами
2. `LogisticRegression` на train / оценка на test
3. Метрики: accuracy, macro F1, precision, recall, время обучения и инференса

**Модели в бенчмарке:**

| Модель | Особенности |
|--------|-------------|
| `paraphrase-multilingual-MiniLM-L12-v2` | Базовая, быстрая, 384 dim |
| `multilingual-e5-small` / `e5-base` | E5 family, хорошо для retrieval |
| `paraphrase-multilingual-mpnet-base-v2` | Качество выше, медленнее |
| `rubert-tiny2` / `rubert-tiny-turbo` | Компактные русскоязычные |
| `DeepPavlov/rubert-base-cased` | Полноразмерный RuBERT |
| `BAAI/bge-m3` | Мультиязычный, state-of-the-art |
| `LaBSE` | Language-agnostic BERT |
| `gte-multilingual-base` | Alibaba GTE |

```bash
python train_class_vector.py
```

**Выход:** `saved_classifiers/*.joblib`, `classifier_benchmark.csv`

> Требует интернет при первом запуске — модели скачиваются с HuggingFace. На CPU полный прогон может занять несколько часов.

---

### `fine_tuning.py` — дообучение эмбеддингов

**Назначение:** файн-тюнинг тех же 10 моделей под домен PayFlow и сравнение с базовым бенчмарком.

**Алгоритм для каждой модели:**
1. Fine-tune через `SoftmaxLoss` (3 эпохи, batch=16, lr=2e-5)
2. Поверх дообученных эмбеддингов — `LogisticRegression`
3. Сохранение модели + классификатора

```bash
python fine_tuning.py
```

**Выход:** `saved_finetuned_models/<model>/`, `classifier_benchmark_finetuned.csv`

> Существенно дольше и требовательнее к RAM/GPU. Рекомендуется CUDA.

---

## ML-пайплайн

```
Текст клиента
      │
      ▼
┌─────────────────────────┐
│  SentenceTransformer    │  ← эмбеддинг-модель (MiniLM / RuBERT / …)
│  encode(text) → vector  │
└───────────┬─────────────┘
            │  vector (384–1024 dim)
            ▼
┌─────────────────────────┐
│  LogisticRegression     │  ← классификатор отдела
│  predict → department   │
└───────────┬─────────────┘
            │
            ▼
   Техподдержка / Продажи / …
```

**Почему двухэтапная схема:** эмбеддинг-модель переводит текст в семантическое пространство, а логистическая регрессия — лёгкий и быстрый классификатор поверх готовых векторов. Такой подход хорошо работает при ограниченном объёме данных и позволяет менять эмбеддинг-модель без переобучения всего пайплайна с нуля.

**Аугментация** (только в `train_classifier.py`) имитирует вариативность реальных обращений: вопросительная форма, обращение «Помогите», опечатки.

---

## Выходные артефакты

### `models/dept_classifier.pkl`

Сериализованный словарь (joblib):

```python
{
    "model": LogisticRegression,           # обученный классификатор
    "encoder": LabelEncoder,             # маппинг department → int
    "emb_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
}
```

### `saved_classifiers/<model_name>.joblib`

```python
{"clf": LogisticRegression, "le": LabelEncoder}
```

Эмбеддинг-модель **не включена** — её имя совпадает с именем файла.

### `saved_finetuned_models/<model_name>/`

- Веса дообученной `SentenceTransformer`
- `classifier.joblib` — классификатор поверх fine-tuned эмбеддингов

### CSV-отчёты

| Файл | Колонки |
|------|---------|
| `classifier_benchmark.csv` | model, native_dim, accuracy, macro_f1, training_time_s, … |
| `classifier_benchmark_finetuned.csv` | model, f1, acc, time |

---

## Установка и запуск

### Требования

| Компонент | Версия |
|-----------|--------|
| Python | 3.10+ |
| RAM | ≥ 8 GB (16 GB для fine-tuning) |
| GPU / CUDA | Опционально, ускоряет `fine_tuning.py` |
| Интернет | Нужен при первом запуске (скачивание моделей HuggingFace) |

### Установка

```bash
cd model-training
python -m venv .venv

# Windows PowerShell (если Activate.ps1 заблокирован):
$env:Path = "$PWD\.venv\Scripts;$env:Path"

pip install -r requirements.txt
```

### Рекомендуемый порядок

```bash
# 1. Проверить / собрать базу
python build_db.py

# 2. Обучить основную модель (~5–15 мин на CPU)
python train_classifier.py

# 3. (Опционально) Сравнить эмбеддинги
python train_class_vector.py

# 4. (Опционально) Fine-tuning — долго, нужен GPU
python fine_tuning.py
```

---

## Структура проекта

```
model-training/
├── data/
│   └── payflow.db              # SQLite: тикеты + база знаний
├── db.py                       # слой доступа к данным
├── build_db.py                 # сборка базы из исходников
├── train_classifier.py         # основной классификатор
├── train_class_vector.py       # бенчмарк эмбеддингов
├── fine_tuning.py              # fine-tuning эмбеддингов
├── requirements.txt
├── README.md
│
├── models/                     # создаётся при обучении
│   └── dept_classifier.pkl
├── saved_classifiers/          # создаётся train_class_vector.py
├── saved_finetuned_models/     # создаётся fine_tuning.py
├── classifier_benchmark.csv
└── classifier_benchmark_finetuned.csv
```

---

## Решение проблем

### `❌ База не найдена: data/payflow.db`

Файл базы отсутствует. Восстановите `payflow.db` из резервной копии или пересоберите:

1. Скопируйте `data_ds_payflow/` и `reglaments_realistic/` из `Dataset_generation`
2. `python build_db.py`

### `UnicodeEncodeError` в консоли Windows

```powershell
$env:PYTHONIOENCODING = "utf-8"
python train_classifier.py
```

### Долгая загрузка при первом запуске

`sentence-transformers` скачивает веса моделей (~100 MB – 2 GB каждая). Это нормально — последующие запуски используют кэш HuggingFace.

### Нехватка памяти при `fine_tuning.py`

- Уменьшите список `MODELS` в начале файла (оставьте 1–2 компактные модели)
- Снизьте `BATCH_SIZE` (по умолчанию 16)
- Используйте GPU

### Ошибка CUDA / GPU не найден

Скрипты автоматически переключаются на CPU. Fine-tuning на CPU возможен, но очень медленный.

---

## Связанные модули

| Модуль | Путь | Роль |
|--------|------|------|
| Dataset_generation | `../Dataset_generation/` | Генерация тикетов и регламентов через LLM |
| inference-сервис | — | Использует `dept_classifier.pkl` и `payflow.db` |
