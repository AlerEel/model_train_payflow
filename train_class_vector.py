import os, time, warnings, sqlite3, joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from db import DB_PATH, load_classification_samples, stats

warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "intfloat/multilingual-e5-base",
    "cointegrated/rubert-tiny2",
    "sergeyzh/rubert-tiny-turbo",
    "DeepPavlov/rubert-base-cased",
    "BAAI/bge-m3",
    "sentence-transformers/LaBSE",
    "Alibaba-NLP/gte-multilingual-base"
]

OUTPUT_FILE = "classifier_benchmark.csv"
SAVE_DIR = "saved_classifiers"

def create_model_db(model_name: str, texts: list, labels: list, splits: list):
    db_path = f"emb_db_{model_name.replace('/', '_')}.sqlite"
    if os.path.exists(db_path):
        os.remove(db_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, trust_remote_code=True, device=device)
    native_dim = model.get_sentence_embedding_dimension()

    t0 = time.perf_counter()
    embeddings = model.encode(texts, show_progress_bar=False, batch_size=64)
    vec_time = time.perf_counter() - t0

    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE emb (idx INTEGER, split TEXT, label TEXT, vec BLOB)")
    conn.executemany(
        "INSERT INTO emb VALUES (?, ?, ?, ?)",
        [(i, s, l, e.tobytes()) for i, (e, s, l) in enumerate(zip(embeddings, splits, labels))]
    )
    conn.commit()
    conn.close()

    db_size_mb = os.path.getsize(db_path) / (1024**2)
    return db_path, native_dim, vec_time, db_size_mb

def train_and_eval_from_db(db_path: str, le: LabelEncoder, model_name: str):
    conn = sqlite3.connect(db_path)
    train_data = conn.execute("SELECT vec, label FROM emb WHERE split='train'").fetchall()
    test_data  = conn.execute("SELECT vec, label FROM emb WHERE split='test'").fetchall()
    conn.close()

    X_train = np.stack([np.frombuffer(r[0], dtype=np.float32).copy() for r in train_data])
    X_test  = np.stack([np.frombuffer(r[0], dtype=np.float32).copy() for r in test_data])
    y_train_labels = [r[1] for r in train_data]
    y_test_labels  = [r[1] for r in test_data]

    y_train_enc = le.transform(y_train_labels)
    y_test_enc  = le.transform(y_test_labels)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
    t0 = time.perf_counter()
    clf.fit(X_train, y_train_enc)
    train_time = time.perf_counter() - t0

    preds = clf.predict(X_test)
    acc  = accuracy_score(y_test_enc, preds)
    f1   = f1_score(y_test_enc, preds, average="macro")
    prec = precision_score(y_test_enc, preds, average="macro")
    rec  = recall_score(y_test_enc, preds, average="macro")

    t0 = time.perf_counter()
    for _ in range(100):
        clf.predict(X_test[:1])
    clf_inf_ms = ((time.perf_counter() - t0) / 100) * 1000

    # Сохранение модели и энкодера
    safe_name = model_name.replace("/", "_")
    os.makedirs(SAVE_DIR, exist_ok=True)
    joblib.dump({"clf": clf, "le": le}, os.path.join(SAVE_DIR, f"{safe_name}.joblib"))

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "training_time_s": round(train_time, 3),
        "clf_inference_ms": round(clf_inf_ms, 2)
    }

def main():
    if not DB_PATH.exists():
        print(f"❌ База не найдена: {DB_PATH}. Запустите: python build_db.py")
        return

    print("📥 Загрузка датасета из SQLite...")
    info = stats()
    samples = load_classification_samples()
    if len(samples) < 100:
        print("❌ Мало данных. Запустите: python build_db.py")
        return
    print(f"✅ Тикетов в базе: {info['tickets']}")

    texts = [s["text"] for s in samples]
    labels = [s["label"] for s in samples]
    le = LabelEncoder().fit(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    all_texts = list(X_train) + list(X_test)
    all_labels = list(y_train) + list(y_test)
    splits = ["train"]*len(X_train) + ["test"]*len(X_test)

    print(f"✅ Train: {len(X_train)} | Test: {len(X_test)} | Классов: {len(le.classes_)}")

    results = []
    for m in tqdm(MODELS, desc="Бенчмарк", unit="model"):
        try:
            db_path, dim, vec_time, db_size = create_model_db(m, all_texts, all_labels, splits)
            metrics = train_and_eval_from_db(db_path, le, m)
            
            res = {"model": m.split("/")[-1], "native_dim": dim, "db_size_mb": round(db_size, 2), "vec_time_s": round(vec_time, 2)}
            res.update(metrics)
            results.append(res)
            
            os.remove(db_path)
        except Exception as e:
            print(f"\n❌ Пропуск {m}: {str(e)[:100]}")

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    print("\n" + "="*90)
    print("📊 СВОДНАЯ ТАБЛИЦА")
    print("="*90)
    cols = ["model", "native_dim", "db_size_mb", "accuracy", "macro_f1", "training_time_s", "clf_inference_ms"]
    print(df[cols].to_string(index=False))
    print(f"\n💾 Результаты: {OUTPUT_FILE} | Классификаторы: ./{SAVE_DIR}/")

if __name__ == "__main__":
    main()