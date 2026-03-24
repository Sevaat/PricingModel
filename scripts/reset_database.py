import sys
from pathlib import Path

from src.config.settings import LOGGING_CONFIG
from src.database.db_manager import DatabaseManager
from src.utils.logger import setup_logging

sys.path.insert(0, str(Path(__file__).parent.parent))


def reset_database():
    """Сброс и пересоздание базы данных"""
    setup_logging(LOGGING_CONFIG)

    print("=" * 60)
    print("СБРОС БАЗЫ ДАННЫХ")
    print("=" * 60)

    confirm = input("Это удалит все данные! Вы уверены? (yes/no): ")
    if confirm.lower() != "yes":
        print("Операция отменена")
        return

    db_manager = DatabaseManager()

    try:
        # Удаляем существующие таблицы
        print("\nУдаление старых таблиц...")
        drop_tables_sql = """
        DROP TABLE IF EXISTS model_performance_logs CASCADE;
        DROP TABLE IF EXISTS predictions CASCADE;
        DROP TABLE IF EXISTS features CASCADE;
        DROP TABLE IF EXISTS models CASCADE;
        DROP TABLE IF EXISTS raw_data CASCADE;
        DROP TABLE IF EXISTS alerts CASCADE;
        """

        db_manager.execute_update(drop_tables_sql)
        print("✓ Старые таблицы удалены")

        # Создаем новые таблицы
        print("\nСоздание новых таблиц...")
        db_manager.create_tables()
        print("✓ Новые таблицы созданы")

        print("\n" + "=" * 60)
        print("База данных успешно сброшена!")

    except Exception as e:
        print(f"\nОшибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    reset_database()
