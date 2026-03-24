import os
# Импорт тестируемых модулей
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_data():
    """Создание тестовых данных"""
    np.random.seed(42)
    n_samples = 100

    companies = ["Company_A", "Company_B", "Company_C"]
    products = ["Product_1", "Product_2"]

    data = {
        "price": np.random.uniform(50, 200, n_samples),
        "count": np.random.randint(1, 1000, n_samples),
        "add_cost": np.random.uniform(20, 100, n_samples),
        "company": np.random.choice(companies, n_samples),
        "product": np.random.choice(products, n_samples),
        "record_date": [datetime.now() - timedelta(days=i) for i in range(n_samples)],
    }

    df = pd.DataFrame(data)
    df["price"] = df["price"] + np.linspace(0, 20, n_samples)

    return df


@pytest.fixture
def sample_features():
    """Создание тестовых признаков"""
    np.random.seed(42)
    n_samples = 200

    dates = pd.date_range(start="2024-01-01", periods=n_samples, freq="D")
    companies = ["Company_A", "Company_B"]
    products = ["Product_1", "Product_2"]

    data = []
    for company in companies:
        for product in products:
            prev_price = None
            for i, date in enumerate(dates):
                if prev_price is None:
                    current_price = 100 + np.random.randn() * 10
                else:
                    current_price = prev_price + np.random.randn() * 2

                data.append(
                    {
                        "date": date,
                        "company": company,
                        "product": product,
                        "avg_price": current_price,
                        "total_sales": np.random.randint(50, 500),
                        "avg_add_cost": 50 + np.random.randn() * 5,
                        "avg_price_7d": current_price + np.random.randn() * 5,
                        "avg_price_30d": current_price + np.random.randn() * 3,
                        "price_volatility": np.random.uniform(1, 5),
                        "sales_momentum": np.random.uniform(-0.2, 0.2),
                        "price_to_cost_ratio": np.random.uniform(1.5, 3.0),
                        "day_of_week": date.dayofweek,
                        "month": date.month,
                        "quarter": date.quarter,
                    }
                )
                prev_price = current_price

    df = pd.DataFrame(data)

    # Рассчитываем price_change_rate
    df = df.sort_values(["company", "product", "date"])
    df["price_change_rate"] = df.groupby(["company", "product"])["avg_price"].pct_change()
    df["price_change_rate"] = df["price_change_rate"].fillna(0)

    # Создаем целевую переменную
    df["target_price"] = df.groupby(["company", "product"])["avg_price"].shift(-1)
    df = df.dropna()

    return df


@pytest.fixture
def small_sample_features(sample_features):
    """Небольшая выборка для быстрых тестов"""
    return sample_features.head(100)


@pytest.fixture
def mock_db_manager():
    """Мок для DatabaseManager с поддержкой контекстного менеджера"""
    # Создаем мок для курсора
    mock_cursor = MagicMock()
    mock_cursor.fetchone.return_value = (1,)
    mock_cursor.fetchall.return_value = []
    mock_cursor.execute.return_value = None

    # Создаем мок для соединения
    mock_conn = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
    mock_conn.cursor.return_value.__exit__.return_value = None
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.__exit__.return_value = None

    # Создаем мок для DatabaseManager
    mock_db = MagicMock()
    mock_db.get_connection.return_value = mock_conn
    mock_db.execute_query.return_value = pd.DataFrame()
    mock_db.execute_update.return_value = None
    mock_db.save_dataframe.return_value = None

    return mock_db


@pytest.fixture
def temp_csv_file(sample_data):
    """Создание временного CSV файла"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        sample_data.to_csv(f.name, index=False)
        temp_path = f.name

    yield temp_path

    # Очистка
    if os.path.exists(temp_path):
        os.unlink(temp_path)


@pytest.fixture
def sample_model_metrics():
    """Тестовые метрики модели"""
    return {
        "mae": 5.23,
        "rmse": 7.89,
        "r2": 0.85,
        "mape": 8.5,
        "feature_importance": {
            "avg_price_7d": 0.25,
            "price_volatility": 0.18,
            "sales_momentum": 0.15,
            "day_of_week": 0.12,
        },
    }


@pytest.fixture
def sample_predictions():
    """Тестовые прогнозы"""
    np.random.seed(42)
    n_predictions = 50

    return pd.DataFrame(
        {
            "company": np.random.choice(["Company_A", "Company_B"], n_predictions),
            "product": np.random.choice(["Product_1", "Product_2"], n_predictions),
            "date": [datetime.now().date()] * n_predictions,
            "predicted_price": np.random.uniform(80, 120, n_predictions),
            "actual_price": np.random.uniform(78, 122, n_predictions),
            "prediction_date": datetime.now().date(),
            "confidence_lower": np.random.uniform(75, 90, n_predictions),
            "confidence_upper": np.random.uniform(110, 125, n_predictions),
        }
    )


@pytest.fixture
def mock_alert_config():
    """Тестовая конфигурация оповещений"""
    return {"email_enabled": False, "slack_enabled": False, "console_enabled": True}
