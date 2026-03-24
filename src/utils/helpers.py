import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
import json
import hashlib
import pickle
from pathlib import Path


def format_currency(value: float, currency: str = '$') -> str:
    """
    Форматирование валюты

    :param value: числовое значение
    :param currency: символ валюты

    :return: отформатированная строка
    """
    if pd.isna(value):
        return 'N/A'
    return f"{currency}{value:,.2f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Форматирование процентов

    :param value: значение в процентах (0-100)
    :param decimals: количество знаков после запятой

    :return: отформатированная строка
    """
    if pd.isna(value):
        return 'N/A'
    return f"{value:.{decimals}f}%"


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Расчет MAPE (Mean Absolute Percentage Error)

    :param y_true: истинные значения
    :param y_pred: прогнозные значения

    :return: MAPE в процентах
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Расчет всех метрик качества

    :param y_true: истинные значения
    :param y_pred: прогнозные значения

    :return: словарь с метриками
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'r2': r2_score(y_true, y_pred),
        'mape': calculate_mape(y_true, y_pred)
    }


def save_predictions_to_csv(predictions_df: pd.DataFrame,
                            file_path: str,
                            include_metadata: bool = True):
    """
    Сохранение прогнозов в CSV файл

    :param predictions_df: DataFrame с прогнозами
    :param file_path: путь для сохранения
    :param include_metadata: добавить метаданные

    :return:
    """
    if include_metadata:
        # Добавление метаданных в начало файла
        metadata = {
            'created_at': datetime.now().isoformat(),
            'total_predictions': len(predictions_df),
            'companies': predictions_df['company'].nunique(),
            'products': predictions_df['product'].nunique()
        }

        with open(file_path, 'w') as f:
            f.write(f"# Metadata: {json.dumps(metadata)}\n")
            predictions_df.to_csv(f, index=False)
    else:
        predictions_df.to_csv(file_path, index=False)


def load_predictions_from_csv(file_path: str) -> pd.DataFrame:
    """
    Загрузка прогнозов из CSV файла

    :param file_path: путь к файлу

    :return: DataFrame с прогнозами
    """
    with open(file_path, 'r') as f:
        first_line = f.readline()

        if first_line.startswith('# Metadata:'):
            # Пропускаем строку с метаданными
            metadata = json.loads(first_line.replace('# Metadata:', ''))
            df = pd.read_csv(file_path, skiprows=1)
        else:
            df = pd.read_csv(file_path)

    return df


def generate_model_hash(model) -> str:
    """
    Генерация хеша для модели

    :param model: объект модели

    :return: хеш-строка
    """
    model_bytes = pickle.dumps(model)
    return hashlib.sha256(model_bytes).hexdigest()[:16]


def create_time_features(date_series: pd.Series) -> pd.DataFrame:
    """
    Создание временных признаков

    :param date_series: серия с датами

    :return: DataFrame с временными признаками
    """
    # Преобразуем в Series, если передан DatetimeIndex
    if isinstance(date_series, (pd.DatetimeIndex, pd.Index)):
        dates = pd.Series(date_series)
    else:
        dates = pd.to_datetime(date_series)

    return pd.DataFrame({
        'day_of_week': dates.dt.dayofweek,
        'day_of_month': dates.dt.day,
        'month': dates.dt.month,
        'quarter': dates.dt.quarter,
        'week_of_year': dates.dt.isocalendar().week,
        'is_weekend': (dates.dt.dayofweek >= 5).astype(int),
        'is_quarter_end': dates.dt.is_quarter_end.astype(int),
        'is_month_end': dates.dt.is_month_end.astype(int),
        'day_of_week_sin': np.sin(2 * np.pi * dates.dt.dayofweek / 7),
        'day_of_week_cos': np.cos(2 * np.pi * dates.dt.dayofweek / 7),
        'month_sin': np.sin(2 * np.pi * dates.dt.month / 12),
        'month_cos': np.cos(2 * np.pi * dates.dt.month / 12)
    })


def split_time_series(df: pd.DataFrame,
                      date_column: str,
                      test_size: float = 0.2) -> tuple:
    """
    Разделение временного ряда на train/test

    :param df: DataFrame с данными
    :param date_column: колонка с датами
    :param test_size: доля тестовых данных

    :return: (train_df, test_df)
    """
    dates = pd.to_datetime(df[date_column])
    split_date = dates.quantile(1 - test_size)

    train_df = df[dates < split_date]
    test_df = df[dates >= split_date]

    return train_df, test_df


def validate_config(config: Dict[str, Any],
                    required_keys: List[str]) -> List[str]:
    """
    Валидация конфигурации

    :param config: словарь конфигурации
    :param required_keys: список обязательных ключей

    :return: список отсутствующих ключей
    """
    missing = []
    for key in required_keys:
        if key not in config:
            missing.append(key)
    return missing


def chunk_dataframe(df: pd.DataFrame, chunk_size: int) -> List[pd.DataFrame]:
    """
    Разбиение DataFrame на чанки

    :param df: исходный DataFrame
    :param chunk_size: размер чанка

    :return: список чанков
    """
    chunks = []
    for i in range(0, len(df), chunk_size):
        chunks.append(df.iloc[i:i + chunk_size])
    return chunks


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    """
    Безопасное деление (защита от деления на ноль)

    :param a: числитель
    :param b: знаменатель
    :param default: значение по умолчанию

    :return: результат деления или default
    """
    if b == 0 or pd.isna(b):
        return default
    return a / b


def memory_usage(df: pd.DataFrame) -> str:
    """
    Получение использования памяти DataFrame

    :param df: DataFrame

    :return: строка с размером памяти
    """
    size_bytes = df.memory_usage(deep=True).sum()

    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.2f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.2f} MB"
    else:
        return f"{size_bytes / 1024 ** 3:.2f} GB"