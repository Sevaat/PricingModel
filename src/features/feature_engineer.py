import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List
import logging
from ..database.db_manager import DatabaseManager
from ..config.settings import TRAINING_CONFIG

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Класс для создания признаков"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для создания признаков

        :param db_manager:
        """
        self.db_manager = db_manager
        self.feature_columns = None

    def create_features(self, start_date: Optional[datetime] = None,
                        end_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Создание признаков для прогнозирования

        :param start_date: начальная дата
        :param end_date: конечная дата

        :return: DataFrame с созданными признаками
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=TRAINING_CONFIG['feature_lookback_days'])

        query = self._build_feature_query(start_date, end_date)
        df = self.db_manager.execute_query(query)

        if df.empty:
            logger.warning("Данные для создания объекта отсутствуют")
            return df

        # Добавление временных признаков
        df['date'] = pd.to_datetime(df['date'])
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_month'] = df['date'].dt.day
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        df['is_weekend'] = (df['date'].dt.dayofweek >= 5).astype(int)

        # Добавление циклических признаков для времени
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Добавление скользящих статистик
        df = self._add_rolling_statistics(df)

        # Добавление лаговых признаков
        df = self._add_lag_features(df)

        # Добавление отношений и интеракций
        df = self._add_interaction_features(df)

        # Создание целевой переменной
        df['target_price'] = df.groupby(['company', 'product'])['avg_price'].shift(-1)

        # Удаление строк с NaN
        df = df.dropna()

        # Сохранение списка признаков
        self.feature_columns = [col for col in df.columns if col not in
                                ['date', 'company', 'product', 'target_price']]

        # Сохранение в базу данных
        self.db_manager.save_dataframe(df, 'features')

        logger.info(f"Создано {len(df)} записей объектов с {len(self.feature_columns)} признаками")
        return df

    def _build_feature_query(self, start_date: datetime, end_date: datetime) -> str:
        """
        Построение SQL запроса для агрегации данных

        :param start_date:
        :param end_date:

        :return:
        """
        return f"""
        WITH daily_agg AS (
            SELECT 
                DATE(record_date) as date,
                company,
                product,
                AVG(price) as avg_price,
                SUM(count) as total_sales,
                AVG(add_cost) as avg_add_cost,
                COUNT(*) as records_count,
                STDDEV(price) as price_std
            FROM raw_data
            WHERE record_date BETWEEN '{start_date}' AND '{end_date}'
            GROUP BY DATE(record_date), company, product
        )
        SELECT 
            date,
            company,
            product,
            avg_price,
            total_sales,
            avg_add_cost,
            price_std,
            -- Скользящие средние
            AVG(avg_price) OVER (
                PARTITION BY company, product 
                ORDER BY date 
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) as avg_price_7d,
            AVG(avg_price) OVER (
                PARTITION BY company, product 
                ORDER BY date 
                ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) as avg_price_30d,
            -- Волатильность
            STDDEV(avg_price) OVER (
                PARTITION BY company, product 
                ORDER BY date 
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) as price_volatility,
            -- Моментум продаж
            (total_sales - LAG(total_sales, 7) OVER (
                PARTITION BY company, product 
                ORDER BY date
            )) / NULLIF(LAG(total_sales, 7) OVER (
                PARTITION BY company, product 
                ORDER BY date
            ), 0) as sales_momentum,
            -- Отношение цены к затратам
            avg_price / NULLIF(avg_add_cost, 0) as price_to_cost_ratio,
            -- Изменение цены
            (avg_price - LAG(avg_price, 1) OVER (
                PARTITION BY company, product ORDER BY date
            )) / NULLIF(LAG(avg_price, 1) OVER (
                PARTITION BY company, product ORDER BY date
            ), 0) as price_change_rate
        FROM daily_agg
        """

    def _add_rolling_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление скользящих статистик

        :param df:

        :return:
        """
        for window in [7, 14, 30]:
            # Скользящее среднее продаж
            df[f'sales_ma_{window}d'] = df.groupby(['company', 'product'])['total_sales'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            # Скользящее стандартное отклонение цены
            df[f'price_std_{window}d'] = df.groupby(['company', 'product'])['avg_price'].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )

        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление лаговых признаков

        :param df:

        :return:
        """
        for lag in [1, 3, 7, 14]:
            df[f'price_lag_{lag}d'] = df.groupby(['company', 'product'])['avg_price'].shift(lag)
            df[f'sales_lag_{lag}d'] = df.groupby(['company', 'product'])['total_sales'].shift(lag)

        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление признаков взаимодействия

        :param df:

        :return:
        """
        # Цена на единицу продаж
        df['price_per_sale'] = df['avg_price'] / df['total_sales'].clip(lower=1)

        # Эффективность затрат
        df['cost_efficiency'] = df['total_sales'] / df['avg_add_cost'].clip(lower=0.01)

        # Ценовой импульс
        df['price_momentum'] = df['price_change_rate'].rolling(window=7, min_periods=1).mean()

        return df