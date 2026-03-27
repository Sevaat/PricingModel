import sys
from pathlib import Path

from src.config.settings import LOGGING_CONFIG
from src.database.db_manager import DatabaseManager
from src.utils.logger import setup_logging

# Добавление src в путь
sys.path.insert(0, str(Path(__file__).parent.parent))


def init_database():
    """
    Инициализация базы данных

    :return:
    """
    # Настройка логирования
    setup_logging(LOGGING_CONFIG)

    print("Инициализация базы данных...")

    try:
        db_manager = DatabaseManager()
        db_manager.create_tables()
        print("База данных успешно инициализирована")

    except Exception as e:
        print(f"Ошибка инициализации базы данных: {e}")
        sys.exit(1)


if __name__ == "__main__":
    init_database()
