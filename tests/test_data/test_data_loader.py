import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, call
from pathlib import Path

from src.data.data_loader import DataLoader


class TestDataLoader:
    """Тесты для DataLoader"""

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        loader = DataLoader(mock_db_manager)
        assert loader.db_manager == mock_db_manager

    def test_load_csv_success(self, mock_db_manager, temp_csv_file, sample_data):
        """Тест успешной загрузки CSV"""
        loader = DataLoader(mock_db_manager)

        # Мокируем save_dataframe
        mock_db_manager.save_dataframe.return_value = None

        # Загрузка
        count = loader.load_csv(temp_csv_file)

        # Проверки
        assert count == len(sample_data)
        assert mock_db_manager.save_dataframe.call_count > 0

        # Проверяем, что вызывался save_dataframe
        call_args = mock_db_manager.save_dataframe.call_args
        assert call_args[0][1] == 'raw_data'

    def test_load_csv_missing_columns(self, mock_db_manager, temp_csv_file):
        """Тест загрузки CSV с отсутствующими колонками"""
        # Создаем CSV без обязательных колонок
        df = pd.DataFrame({'wrong_column': [1, 2, 3]})
        df.to_csv(temp_csv_file, index=False)

        loader = DataLoader(mock_db_manager)

        with pytest.raises(ValueError, match="Отсутствуют необходимые столбцы"):
            loader.load_csv(temp_csv_file)

    def test_validate_data_negative_prices(self, mock_db_manager):
        """Тест валидации отрицательных цен"""
        loader = DataLoader(mock_db_manager)

        df = pd.DataFrame({
            'price': [100, -50, 200],
            'count': [10, 20, 30],
            'company': ['A', 'B', 'C'],
            'product': ['P1', 'P2', 'P3']
        })

        # Должно исправить отрицательные цены
        loader._validate_data(df)

        # Проверяем, что отрицательные цены исправлены
        assert df.loc[1, 'price'] == 50

    def test_validate_data_negative_counts(self, mock_db_manager):
        """Тест валидации отрицательных продаж"""
        loader = DataLoader(mock_db_manager)

        df = pd.DataFrame({
            'price': [100, 150, 200],
            'count': [10, -20, 30],
            'company': ['A', 'B', 'C'],
            'product': ['P1', 'P2', 'P3']
        })

        loader._validate_data(df)

        # Проверяем, что отрицательные продажи обнулены
        assert df.loc[1, 'count'] == 0

    def test_load_multiple_csvs(self, mock_db_manager, temp_csv_file):
        """Тест загрузки нескольких CSV файлов"""
        loader = DataLoader(mock_db_manager)

        # Создаем временную директорию с файлами
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            # Создаем несколько CSV файлов
            files = []
            for i in range(3):
                df = pd.DataFrame({
                    'price': [100, 200],
                    'count': [10, 20],
                    'company': ['A', 'B'],
                    'product': ['P1', 'P2']
                })
                file_path = Path(tmpdir) / f'test_{i}.csv'
                df.to_csv(file_path, index=False)
                files.append(file_path)

            # Мокируем загрузку
            mock_db_manager.save_dataframe.return_value = None

            # Загружаем все
            results = loader.load_multiple_csvs(Path(tmpdir))

            assert len(results) == 3
            for file_name in results:
                assert results[file_name] == 2  # По 2 записи в каждом файле