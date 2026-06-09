"""Сборка SQLite из итоговых JSON-тикетов и Markdown-документов (если исходники доступны)."""
from pathlib import Path

from db import DB_PATH, import_documents_from_md, import_tickets_from_json, stats

ROOT = Path(__file__).resolve().parent
TICKETS_DIR = ROOT / "data_ds_payflow"
DOCS_DIR = ROOT / "reglaments_realistic"


def main() -> None:
    if DB_PATH.exists() and not TICKETS_DIR.is_dir() and not DOCS_DIR.is_dir():
        info = stats()
        print(f"✅ База уже собрана: {DB_PATH}")
        print(f"   Тикетов: {info['tickets']} | Документов: {info['documents']}")
        return

    if not TICKETS_DIR.is_dir():
        raise SystemExit(
            f"❌ Не найдена папка с тикетами: {TICKETS_DIR}\n"
            "   Скопируйте data_ds_payflow из Dataset_generation или восстановите из резервной копии."
        )
    if not DOCS_DIR.is_dir():
        raise SystemExit(
            f"❌ Не найдена папка с документами: {DOCS_DIR}\n"
            "   Скопируйте reglaments_realistic из Dataset_generation или восстановите из резервной копии."
        )

    print(f"📦 Сборка базы: {DB_PATH}")
    ticket_count = import_tickets_from_json(TICKETS_DIR)
    doc_count = import_documents_from_md(DOCS_DIR)
    info = stats()

    print(f"✅ Тикетов: {ticket_count}")
    print(f"✅ Документов KB: {doc_count}")
    print("📊 Распределение по отделам:")
    for dept, count in info["departments"].items():
        print(f"   • {dept}: {count}")
    print(f"\n💾 Готово: {DB_PATH}")


if __name__ == "__main__":
    main()
