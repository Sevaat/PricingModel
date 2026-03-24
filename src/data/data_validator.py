import logging
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


class DataValidator:
    """Класс для валидации данных"""

    def __init__(self):
        """Инициализация класса для валидации данных"""
        self.validation_rules = {
            "price": {"min": 0, "max": None, "allow_null": False},
            "count": {"min": 0, "max": None, "allow_null": False},
            "add_cost": {"min": 0, "max": None, "allow_null": True},
            "company": {"allow_null": False},
            "product": {"allow_null": False},
        }

    def validate_dataframe(self, df: pd.DataFrame) -> Tuple[bool, Dict]:
        """
        Полная валидация DataFrame

        :param df: набор данных DataFrame

        :return: (is_valid, validation_report)
        """
        report = {
            "total_records": len(df),
            "valid_records": 0,
            "invalid_records": 0,
            "errors": [],
            "warnings": [],
            "quality_score": 0.0,
        }

        # Проверка наличия обязательных колонок
        required_cols = ["price", "count", "company", "product"]
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            report["errors"].append(f"Missing columns: {missing_cols}")
            return False, report

        # Проверка каждой записи
        valid_mask = pd.Series([True] * len(df))

        for idx, row in df.iterrows():
            row_errors = []

            # Проверка цены
            if pd.isna(row["price"]):
                row_errors.append("price is null")
                valid_mask.iloc[idx] = False
            elif row["price"] < 0:
                row_errors.append(f"price is negative: {row['price']}")
                valid_mask.iloc[idx] = False
            elif row["price"] == 0:
                report["warnings"].append(f"Row {idx}: price is zero")

            # Проверка количества продаж
            if pd.isna(row["count"]):
                row_errors.append("count is null")
                valid_mask.iloc[idx] = False
            elif row["count"] < 0:
                row_errors.append(f"count is negative: {row['count']}")
                valid_mask.iloc[idx] = False

            # Проверка компании
            if pd.isna(row["company"]) or str(row["company"]).strip() == "":
                row_errors.append("company is empty")
                valid_mask.iloc[idx] = False

            # Проверка продукта
            if pd.isna(row["product"]) or str(row["product"]).strip() == "":
                row_errors.append("product is empty")
                valid_mask.iloc[idx] = False

            if row_errors:
                report["errors"].append(f"Row {idx}: {', '.join(row_errors)}")

        report["valid_records"] = valid_mask.sum()
        report["invalid_records"] = len(df) - report["valid_records"]
        report["quality_score"] = (report["valid_records"] / report["total_records"]) * 100

        # Проверка на выбросы
        outlier_report = self.detect_outliers(df)
        if outlier_report["total_outliers"] > 0:
            report["warnings"].append(f"Found {outlier_report['total_outliers']} price outliers")

        is_valid = report["invalid_records"] == 0

        logger.info(f"Проверка данных завершена: {report['quality_score']:.1f}% качественных данных")

        return is_valid, report

    def detect_outliers(
        self, df: pd.DataFrame, column: str = "price", method: str = "zscore", threshold: float = 3
    ) -> Dict:
        """
        Обнаружение выбросов в данных

        :param df: набор данных DataFrame
        :param column: колонка для анализа
        :param method: метод ('zscore' или 'iqr')
        :param threshold: порог для определения выбросов

        :return: словарь с информацией о выбросах
        """
        data = df[column].dropna()

        if len(data) == 0:
            return {"total_outliers": 0, "outliers": [], "method": method}

        if method == "zscore":
            z_scores = np.abs(stats.zscore(data))
            outlier_mask = z_scores > threshold
        elif method == "iqr":
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outlier_mask = (data < lower_bound) | (data > upper_bound)
        else:
            raise ValueError(f"Неизвестный метод: {method}")

        outliers = data[outlier_mask]

        return {
            "total_outliers": len(outliers),
            "outliers": outliers.index.tolist(),
            "outlier_values": outliers.values.tolist(),
            "method": method,
            "threshold": threshold,
        }

    def check_data_freshness(
        self, df: pd.DataFrame, date_column: str = "record_date", max_age_days: int = 7
    ) -> Tuple[bool, str]:
        """
        Проверка актуальности данных

        :param df: набор данных DataFrame
        :param date_column: имя колонки с датой
        :param max_age_days: максимальный отрезок времени в днях

        :return: (is_fresh, message)
        """
        if date_column not in df.columns:
            return False, f"Столбец дат '{date_column}' не найден"

        latest_date = df[date_column].max()
        if pd.isna(latest_date):
            return False, "Корректных дат не найдено"

        age_days = (datetime.now() - latest_date).days

        if age_days > max_age_days:
            return (
                False,
                f"Данные устарели на {age_days} дней (максимально допустимая продолжительность: {max_age_days})",
            )

        return True, f"Данные актуальны ({age_days} дней назад)"

    def check_completeness(self, df: pd.DataFrame) -> Dict:
        """
        Проверка полноты данных

        :param df: набор данных DataFrame

        :return:
        """
        completeness = {}

        for col in df.columns:
            non_null = df[col].notna().sum()
            completeness[col] = {
                "non_null": non_null,
                "null": len(df) - non_null,
                "completeness_pct": (non_null / len(df)) * 100,
            }

        return completeness

    def get_data_quality_report(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Получение подробного отчета о качестве данных

        :param df: набор данных DataFrame

        :return:
        """
        report = []

        for col in df.columns:
            col_data = df[col]

            report.append(
                {
                    "column": col,
                    "dtype": col_data.dtype,
                    "count": len(col_data),
                    "null_count": col_data.isna().sum(),
                    "null_pct": (col_data.isna().sum() / len(col_data)) * 100,
                    "unique_count": col_data.nunique(),
                    "min": col_data.min() if col_data.dtype in ["float64", "int64"] else None,
                    "max": col_data.max() if col_data.dtype in ["float64", "int64"] else None,
                    "mean": col_data.mean() if col_data.dtype in ["float64", "int64"] else None,
                    "std": col_data.std() if col_data.dtype in ["float64", "int64"] else None,
                }
            )

        return pd.DataFrame(report)
