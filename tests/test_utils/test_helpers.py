import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import os
import dataclasses

from src.utils.helpers import (
    format_currency,
    format_percentage,
    calculate_mape,
    calculate_metrics,
    save_predictions_to_csv,
    load_predictions_from_csv,
    generate_model_hash,
    create_time_features,
    split_time_series,
    safe_divide,
    memory_usage
)


class TestHelpers:
    """Тесты для вспомогательных функций"""

    def test_format_currency(self):
        """Тест форматирования валюты"""
        assert format_currency(1234.56) == "$1,234.56"
        assert format_currency(99.99) == "$99.99"
        assert format_currency(1000) == "$1,000.00"
        assert format_currency(None) == "N/A"
        assert format_currency(1234.56, '€') == "€1,234.56"

    def test_format_percentage(self):
        """Тест форматирования процентов"""
        assert format_percentage(12.345) == "12.3%"
        assert format_percentage(99.99, 2) == "99.99%"
        assert format_percentage(0) == "0.0%"
        assert format_percentage(None) == "N/A"

    def test_calculate_mape(self):
        """Тест расчета MAPE"""
        y_true = np.array([100, 200, 300, 400])
        y_pred = np.array([110, 190, 310, 390])

        mape = calculate_mape(y_true, y_pred)

        # MAPE = (10/100 + 10/200 + 10/300 + 10/400) / 4 * 100 = (0.1 + 0.05 + 0.0333 + 0.025) / 4 * 100 = 5.208%
        assert mape == pytest.approx(5.208, 0.1)

        # Проверка деления на ноль
        y_true_zero = np.array([0, 100, 200])
        y_pred_zero = np.array([10, 90, 210])

        mape_zero = calculate_mape(y_true_zero, y_pred_zero)
        assert not np.isnan(mape_zero)

    def test_calculate_metrics(self):
        """Тест расчета всех метрик"""
        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([105, 195, 305, 395, 505])

        metrics = calculate_metrics(y_true, y_pred)

        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert 'mape' in metrics

        # Правильный расчет:
        # MAE = (5 + 5 + 5 + 5 + 5)/5 = 5
        # RMSE = sqrt((25 + 25 + 25 + 25 + 25)/5) = sqrt(125/5) = sqrt(25) = 5
        assert metrics['mae'] == pytest.approx(5, 0.1)
        assert metrics['rmse'] == pytest.approx(5, 0.1)
        assert metrics['r2'] > 0.99

    def test_save_and_load_predictions(self, sample_predictions):
        """Тест сохранения и загрузки прогнозов"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            file_path = f.name

        try:
            # Сохраняем
            save_predictions_to_csv(sample_predictions, file_path)

            # Загружаем
            loaded_df = load_predictions_from_csv(file_path)

            assert not loaded_df.empty
            assert len(loaded_df) == len(sample_predictions)
            assert 'predicted_price' in loaded_df.columns

        finally:
            if os.path.exists(file_path):
                os.unlink(file_path)

    def test_generate_model_hash(self):
        """Тест генерации хеша модели"""
        # Используем словарь для представления модели
        model = {'param': 42, 'type': 'mock'}
        hash1 = generate_model_hash(model)

        model2 = {'param': 42, 'type': 'mock'}
        hash2 = generate_model_hash(model2)

        assert isinstance(hash1, str)
        assert len(hash1) == 16
        assert hash1 == hash2  # Одинаковые словари дают одинаковый хеш

        # Разные модели дают разные хеши
        model3 = {'param': 100, 'type': 'mock'}
        hash3 = generate_model_hash(model3)
        assert hash1 != hash3

    def test_create_time_features(self):
        """Тест создания временных признаков"""
        dates = pd.date_range('2024-01-01', periods=10, freq='D')

        features = create_time_features(dates)

        assert 'day_of_week' in features.columns
        assert 'month' in features.columns
        assert 'quarter' in features.columns
        assert 'is_weekend' in features.columns
        assert 'day_of_week_sin' in features.columns
        assert 'month_cos' in features.columns

        assert len(features) == len(dates)

    def test_split_time_series(self, sample_features):
        """Тест разделения временного ряда"""
        train, test = split_time_series(sample_features, 'date', test_size=0.2)

        assert len(train) + len(test) == len(sample_features)
        assert len(test) < len(train)

        # Проверяем, что train раньше test
        train_max = train['date'].max()
        test_min = test['date'].min()

        assert train_max <= test_min

    def test_safe_divide(self):
        """Тест безопасного деления"""
        assert safe_divide(10, 2) == 5
        assert safe_divide(10, 0) == 0
        assert safe_divide(10, 0, default=999) == 999
        assert safe_divide(10, np.nan) == 0

    def test_memory_usage(self, sample_data):
        """Тест расчета использования памяти"""
        usage = memory_usage(sample_data)

        assert isinstance(usage, str)
        assert any(unit in usage for unit in ['B', 'KB', 'MB', 'GB'])

        # Проверяем, что значение положительное
        numeric_value = float(usage.split()[0])
        assert numeric_value > 0