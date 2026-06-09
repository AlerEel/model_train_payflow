import os, time, shutil, joblib, gc
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer, losses, InputExample
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from db import DB_PATH, load_classification_samples, stats

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
torch.backends.cudnn.benchmark = True  # 🔹 Ускорение на GPU

# 🔹 НАСТРОЙКИ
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
SAVE_DIR = "saved_finetuned_models"
OUTPUT_FILE = "classifier_benchmark_finetuned.csv"
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5

# Полный список (раскомментируй после успеха с rubert-tiny2):
# MODELS = [
#     "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
#     "intfloat/multilingual-e5-small",
#     "cointegrated/rubert-tiny2",
#     "sergeyzh/rubert-tiny-turbo",
# ]

class IEDS(Dataset):  # InputExampleDataset — коротко
    def __init__(self, texts, labels):
        # 🔑 Фикс v2.7.0: дублируем текст для SoftmaxLoss
        self.examples = [InputExample(texts=[t, t], label=int(l)) for t, l in zip(texts, labels)]
    def __len__(self): return len(self.examples)
    def __getitem__(self, i): return self.examples[i]

def train_one_model(model_name, X_tr, y_tr, X_te, y_te, le):
    safe = model_name.replace("/", "_")
    path = os.path.join(SAVE_DIR, safe)
    
    if os.path.exists(path): shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   → Устройство: {device}")
    
    model = SentenceTransformer(model_name).to(device)
    dim = model.get_sentence_embedding_dimension()
    n_cls = len(le.classes_)
    
    y_tr_enc = le.transform(y_tr)
    ds = IEDS(X_tr, y_tr_enc.tolist())
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                        collate_fn=model.smart_batching_collate)
    
    loss_fn = losses.SoftmaxLoss(model=model, sentence_embedding_dimension=dim, num_labels=n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    
    # 🔹 ИСПРАВЛЕННЫЙ ЦИКЛ
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {ep+1}/{EPOCHS}", unit="batch", leave=False)
        ep_loss = 0
        
        for feats, labels in pbar:
            # 🔑 FIX: feats — это список из 2 dicts (для пары текстов)
            # Переносим КАЖДЫЙ словарь на устройство
            feats_device = [{k: v.to(device, non_blocking=True) for k, v in fd.items()} for fd in feats]
            labels = labels.to(device, non_blocking=True)
            
            opt.zero_grad(set_to_none=True)
            # 🔑 FIX: передаём список напрямую, не оборачиваем в [f]
            loss = loss_fn(feats_device, labels)
            loss.backward()
            opt.step()
            
            ep_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        
        avg = ep_loss / len(loader)
        print(f"   → Epoch {ep+1} loss: {avg:.4f}")
        model.save(path)
    
    fit_time = time.perf_counter() - t0
    
    # Оценка (без изменений)
    model.eval()
    with torch.no_grad():
        emb_tr = model.encode(X_tr, batch_size=64, device=device, show_progress_bar=False)
        emb_te = model.encode(X_te, batch_size=64, device=device, show_progress_bar=False)
    
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
    clf.fit(emb_tr, le.transform(y_tr))
    preds = clf.predict(emb_te)
    
    y_te_enc = le.transform(y_te)
    acc = accuracy_score(y_te_enc, preds)
    f1 = f1_score(y_te_enc, preds, average="macro")
    
    joblib.dump({"clf": clf, "le": le}, os.path.join(path, "classifier.joblib"))
    return {"model": model_name.split("/")[-1], "f1": round(f1, 4), "acc": round(acc, 4), "time": round(fit_time, 1)}

def main():
    # 🔹 Глобальная очистка старых моделей
    if os.path.exists(SAVE_DIR):
        print(f"🧹 Очистка {SAVE_DIR}...")
        shutil.rmtree(SAVE_DIR)
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    if not DB_PATH.exists():
        print(f"❌ База не найдена: {DB_PATH}. Запустите: python build_db.py")
        return

    print("📥 Загрузка данных из SQLite...")
    info = stats()
    samples = load_classification_samples()
    if len(samples) < 100:
        print("❌ Мало данных. Запустите: python build_db.py")
        return

    texts = [d["text"] for d in samples]
    labels = [d["label"] for d in samples]
    print(f"✅ Тикетов в базе: {info['tickets']}")
    le = LabelEncoder().fit(labels)
    
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)
    print(f"✅ Train: {len(X_tr)} | Test: {len(X_te)} | Классов: {len(le.classes_)}")
    
    results = []
    for m in MODELS:
        try:
            print(f"\n{'='*60}\n🔹 Модель: {m}\n{'='*60}")
            if torch.cuda.is_available(): torch.cuda.empty_cache(); gc.collect()
            res = train_one_model(m, X_tr, y_tr, X_te, y_te, le)
            results.append(res)
            print(f"✅ {res['model']}: F1={res['f1']}, Acc={res['acc']}, Time={res['time']}с")
        except Exception as e:
            print(f"\n❌ {m}: {e}")
            # 🔹 Не прерываем цикл — пробуем следующую модель
    
    if results:
        df = pd.DataFrame(results)
        df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
        print(f"\n📊 Результаты:\n{df[['model','f1','acc','time']].to_string(index=False)}")
        print(f"💾 Сохранено: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()