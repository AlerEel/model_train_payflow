import os

import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from db import DB_PATH, load_classification_samples, stats

OUTPUT_PATH = "models/dept_classifier.pkl"


def main():
    if not DB_PATH.exists():
        raise SystemExit(f"❌ База не найдена: {DB_PATH}. Запустите: python build_db.py")

    info = stats()
    print(f"📥 Загрузка {info['tickets']} тикетов из SQLite...")
    samples = load_classification_samples(augment=True)
    texts = [s["text"] for s in samples]
    labels = [s["label"] for s in samples]

    print("🧠 Векторизация (один раз)...")
    emb_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    embeddings = emb_model.encode(texts, show_progress_bar=True)

    print("⚙️ Обучение классификатора...")
    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, random_state=42
    )

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    clf = LogisticRegression(max_iter=2000, solver="lbfgs", class_weight="balanced")
    clf.fit(X_train, y_train_enc)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test_enc, preds)
    print(f"\n✅ Точность: {acc * 100:.2f}%")
    print(classification_report(y_test_enc, preds, target_names=le.classes_))

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "encoder": le,
            "emb_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        },
        OUTPUT_PATH,
    )
    print(f"💾 Сохранено в {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
