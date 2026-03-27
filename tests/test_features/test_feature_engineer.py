from datetime import datetime
from unittest.mock import patch

import pandas as pd

from src.features.feature_engineer import FeatureEngineer


class TestFeatureEngineer:
    """Тесты для FeatureEngineer"""

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        engineer = FeatureEngineer(mock_db_manager)
        assert engineer.db_manager == mock_db_manager

    @patch("src.features.feature_engineer.FeatureEngineer._build_full_feature_query")
    def test_create_features(self, mock_query, mock_db_manager, sample_features):
        """Тест создания признаков"""
        # Мокируем запрос к БД для _check_data_availability
        # Создаем DataFrame с данными о доступности
        availability_df = pd.DataFrame(
            {
                "total_records": [len(sample_features)],
                "unique_dates": [sample_features["date"].nunique()],
                "unique_companies": [sample_features["company"].nunique()],
                "unique_products": [sample_features["product"].nunique()],
                "min_date": [sample_features["date"].min()],
                "max_date": [sample_features["date"].max()],
            }
        )

        # Настраиваем мок для execute_query
        # Первый вызов - для _check_data_availability, второй - для основного запроса
        mock_db_manager.execute_query.side_effect = [
            availability_df,  # Для _check_data_availability
            sample_features,  # Для основного запроса
        ]

        mock_query.return_value = "SELECT * FROM test"

        engineer = FeatureEngineer(mock_db_manager)
        features_df = engineer.create_features()

        # Проверяем, что признаки созданы
        assert not features_df.empty
        assert len(features_df) > 0

    def test_build_full_feature_query(self, mock_db_manager):
        """Тест построения SQL запроса"""
        engineer = FeatureEngineer(mock_db_manager)

        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 12, 31)

        query = engineer._build_full_feature_query(start_date, end_date)

        assert "WITH daily_agg AS" in query
        assert start_date.strftime("%Y-%m-%d") in query
        assert end_date.strftime("%Y-%m-%d") in query
        assert "avg_price_7d" in query
        assert "price_volatility" in query

    def test_add_rolling_statistics_pandas(self, mock_db_manager, sample_features):
        """Тест добавления скользящих статистик"""
        engineer = FeatureEngineer(mock_db_manager)

        df = sample_features.copy()
        result = engineer._add_rolling_statistics_pandas(df)

        assert "sales_ma_7d" in result.columns
        assert "price_std_30d" in result.columns

        # Проверяем, что значения рассчитаны
        assert not result["sales_ma_7d"].isna().all()

    def _add_lag_features_pandas(self, mock_db_manager, sample_features):
        """Тест добавления лаговых признаков"""
        engineer = FeatureEngineer(mock_db_manager)

        df = sample_features.copy()
        result = engineer._add_lag_features_pandas(df)

        assert "price_lag_1d" in result.columns
        assert "price_lag_7d" in result.columns
        assert "sales_lag_1d" in result.columns

        # Проверяем, что лаги корректны
        grouped = result.groupby(["company", "product"])
        for name, group in grouped:
            assert group["price_lag_1d"].iloc[1] == group["avg_price"].iloc[0]

    def test_add_interaction_features(self, mock_db_manager, sample_features):
        """Тест добавления интерактивных признаков"""
        engineer = FeatureEngineer(mock_db_manager)

        df = sample_features.copy()
        result = engineer._add_interaction_features(df)

        assert "price_per_sale" in result.columns
        assert "cost_efficiency" in result.columns
        assert "price_momentum" in result.columns

        # Проверяем, что значения положительные
        assert (result["price_per_sale"] > 0).all()
