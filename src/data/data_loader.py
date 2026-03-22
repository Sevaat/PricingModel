import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import logging
from datetime import datetime
from ..database.db_manager import DatabaseManager
from ..config.settings import RAW_DATA_DIR

logger = logging.getLogger(__name__)


class DataLoader:
    """Класс для загрузки данных из CSV в базу данных"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для загрузки данных из CSV в базу данных

        :param db_manager:
        """
        self.db_manager = db_manager

    def load_csv(self, file_path: str, batch_size: int = 1000) -> int:
        """
        Загрузка CSV файла в базу данных

        :param file_path: путь к CSV файлу
        :param batch_size: размер пакета для загрузки

        :return: количество загруженных записей
        """
        try:
            # Чтение CSV файла
            df = pd.read_csv(file_path)

            # Проверка наличия обязательных колонок
            required_columns = ['price', 'count', 'company', 'product']
            missing_columns = set(required_columns) - set(df.columns)
            if missing_columns:
                raise ValueError(f"Отсутствуют необходимые столбцы: {missing_columns}")

            # Добавление временной метки
            df['record_date'] = datetime.now()
            df['data_source'] = 'csv'

            # Обработка пропущенных значений
            df['add_cost'] = df.get('add_cost', np.nan)

            # Валидация данных
            self._validate_data(df)

            # Сохранение в базу данных
            total_loaded = 0
            for i in range(0, len(df), batch_size):
                batch = df.iloc[i:i + batch_size]
                self.db_manager.save_dataframe(batch, 'raw_data')
                total_loaded += len(batch)
                logger.info(f"Загружен пакет {i // batch_size + 1}: {len(batch)} записей")

            logger.info(f"Загрузка {total_loaded} записей из {file_path} успешно завершена")
            return total_loaded

        except Exception as e:
            logger.error(f"Не удалось загрузить CSV-файл {file_path}: {e}")
            raise

    def _validate_data(self, df: pd.DataFrame):
        """
        Валидация данных перед загрузкой

        :param df:

        :return:
        """
        # Проверка на отрицательные цены
        negative_prices = df[df['price'] < 0]
        if len(negative_prices) > 0:
            logger.warning(f"Найдено {len(negative_prices)} записей с отрицательной ценой")
            df.loc[df['price'] < 0, 'price'] = df['price'].abs()

        # Проверка на отрицательное количество продаж
        negative_counts = df[df['count'] < 0]
        if len(negative_counts) > 0:
            logger.warning(f"Найдено {len(negative_counts)} записей с отрицательным количеством продаж")
            df.loc[df['count'] < 0, 'count'] = 0

        # Проверка на выбросы (цены > 3 стандартных отклонений)
        if len(df) > 0:
            price_std = df['price'].std()
            price_mean = df['price'].mean()
            outliers = df[abs(df['price'] - price_mean) > 3 * price_std]
            if len(outliers) > 0:
                logger.warning(f"Найдено {len(outliers)} выбросов по цене")

    def load_multiple_csvs(self, directory: Path = None) -> Dict[str, int]:
        """
        Загрузка всех CSV файлов из директории

        :param directory:

        :return:
        """
        if directory is None:
            directory = RAW_DATA_DIR

        results = {}
        csv_files = list(directory.glob('*.csv'))

        if not csv_files:
            logger.warning(f"CSV-файлы не найдены {directory}")
            return results

        for csv_file in csv_files:
            logger.info(f"Загрузка {csv_file.name}...")
            try:
                count = self.load_csv(str(csv_file))
                results[csv_file.name] = count
            except Exception as e:
                logger.error(f"Ошибка загрузки {csv_file.name}: {e}")
                results[csv_file.name] = 0

        return results