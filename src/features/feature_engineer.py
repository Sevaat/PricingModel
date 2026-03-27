import logging
from datetime import datetime, timedelta
from typing import List, Optional

import numpy as np
import pandas as pd

from src.config.settings import TRAINING_CONFIG
from src.database.db_manager import DatabaseManager

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Класс для создания признаков"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для создания признаков

        :param db_manager: менеджер базы данных
        """
        self.db_manager = db_manager
        self.feature_columns = None

    def create_features(
        self, start_date: Optional[datetime] = None, end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Создание признаков для прогнозирования

        :param start_date: начальная дата
        :param end_date: конечная дата
        :return: DataFrame с созданными признаками
        """
        if end_date is None:
            end_date = datetime.now()
        if start_date is None:
            start_date = end_date - timedelta(days=TRAINING_CONFIG["feature_lookback_days"])

        logger.info(f"Создание признаков за период: {start_date.date()} - {end_date.date()}")

        # Преобразуем даты в строки для SQL
        start_date_str = start_date.strftime("%Y-%m-%d")
        end_date_str = end_date.strftime("%Y-%m-%d")

        # Проверяем наличие данных за указанный период
        data_check = self._check_data_availability(start_date_str, end_date_str)

        if data_check["total_records"] == 0:
            logger.warning("Нет данных для создания признаков")
            return pd.DataFrame()

        logger.info(
            f"Найдено записей: {data_check['total_records']}, " f"уникальных дат: {data_check['unique_dates']}"
        )

        # Для данных с одной датой используем специальный метод
        if data_check["unique_dates"] == 1:
            logger.info("Обнаружены данные только за один день. Использую метод для однодневных данных.")
            return self._create_single_day_features(start_date_str, end_date_str)

        # Для данных с несколькими датами используем полный метод
        elif data_check["unique_dates"] < 7:
            logger.info(f"Всего {data_check['unique_dates']} дней данных. Использую упрощенный метод.")
            return self._create_simple_features(start_date_str, end_date_str)

        # Для данных с достаточным количеством дат используем полный метод
        else:
            logger.info("Достаточно данных для создания полноценных временных признаков.")
            return self._create_full_features(start_date_str, end_date_str)

    def _check_data_availability(self, start_date_str: str, end_date_str: str) -> dict:
        """
        Проверка наличия данных для создания признаков
        """
        try:
            query = f"""
            SELECT
                COUNT(*) as total_records,
                COUNT(DISTINCT DATE(record_date)) as unique_dates,
                COUNT(DISTINCT company) as unique_companies,
                COUNT(DISTINCT product) as unique_products,
                MIN(DATE(record_date)) as min_date,
                MAX(DATE(record_date)) as max_date
            FROM raw_data
            WHERE DATE(record_date) BETWEEN '{start_date_str}' AND '{end_date_str}'
              AND company IS NOT NULL AND company != ''
              AND product IS NOT NULL AND product != ''
              AND price IS NOT NULL
              AND count IS NOT NULL
            """

            result = self.db_manager.execute_query(query)

            # Проверяем, что результат не пустой и имеет нужные колонки
            if not result.empty and "total_records" in result.columns:
                return {
                    "total_records": int(result.iloc[0]["total_records"]),
                    "unique_dates": int(result.iloc[0]["unique_dates"]),
                    "unique_companies": int(result.iloc[0]["unique_companies"]),
                    "unique_products": int(result.iloc[0]["unique_products"]),
                    "min_date": result.iloc[0]["min_date"],
                    "max_date": result.iloc[0]["max_date"],
                }
            else:
                # Возвращаем значения по умолчанию
                return {
                    "total_records": 0,
                    "unique_dates": 0,
                    "unique_companies": 0,
                    "unique_products": 0,
                    "min_date": None,
                    "max_date": None,
                }

        except Exception as e:
            logger.error(f"Ошибка при проверке данных: {e}")
            # Возвращаем значения по умолчанию при ошибке
            return {
                "total_records": 0,
                "unique_dates": 0,
                "unique_companies": 0,
                "unique_products": 0,
                "min_date": None,
                "max_date": None,
            }

    def _create_single_day_features(self, start_date_str: str, end_date_str: str) -> pd.DataFrame:
        """
        Создание признаков для данных за один день

        :param start_date_str: начальная дата
        :param end_date_str: конечная дата
        :return: DataFrame с признаками
        """
        query = f"""
        SELECT
            DATE(record_date) as date,
            company,
            product,
            AVG(price) as avg_price,
            SUM(count) as total_sales,
            AVG(add_cost) as avg_add_cost,
            COUNT(*) as records_count,
            STDDEV(price) as price_volatility,
            MIN(price) as min_price,
            MAX(price) as max_price,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price) as median_price
        FROM raw_data
        WHERE DATE(record_date) BETWEEN '{start_date_str}' AND '{end_date_str}'
          AND company IS NOT NULL AND company != ''
          AND product IS NOT NULL AND product != ''
          AND price IS NOT NULL
          AND count IS NOT NULL
        GROUP BY DATE(record_date), company, product
        """

        df = self.db_manager.execute_query(query)

        if df.empty:
            logger.error("Не удалось создать признаки для однодневных данных")
            return df

        logger.info(f"Создано {len(df)} записей для однодневных данных")

        # Добавляем временные признаки
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter
        df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

        # Циклические признаки
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # Для однодневных данных используем текущие значения вместо скользящих средних
        df["avg_price_7d"] = df["avg_price"]
        df["avg_price_30d"] = df["avg_price"]
        df["price_volatility"] = df["price_volatility"].fillna(0)
        df["sales_momentum"] = 0  # Нет предыдущих данных для расчета момента
        df["price_to_cost_ratio"] = df["avg_price"] / df["avg_add_cost"].clip(lower=0.01)
        df["price_change_rate"] = 0  # Нет предыдущих данных для расчета изменения
        df["price_lag_1d"] = df["avg_price"]
        df["price_lag_7d"] = df["avg_price"]
        df["sales_lag_1d"] = df["total_sales"]

        # Добавляем статистики по продукту
        df["price_range"] = df["max_price"] - df["min_price"]
        df["price_variation_coef"] = df["price_volatility"] / df["avg_price"].clip(lower=0.01)
        df["price_to_median_ratio"] = df["avg_price"] / df["median_price"].clip(lower=0.01)

        # Добавляем признаки взаимодействия
        df["price_per_sale"] = df["avg_price"] / df["total_sales"].clip(lower=1)
        df["cost_efficiency"] = df["total_sales"] / df["avg_add_cost"].clip(lower=0.01)
        df["sales_value"] = df["total_sales"] * df["avg_price"]

        # Доля в общих продажах компании
        df["company_sales_share"] = df.groupby(["company"])["total_sales"].transform(
            lambda x: x / x.sum() if x.sum() > 0 else 0
        )

        # Доля в общих продажах продукта
        df["product_sales_share"] = df.groupby(["product"])["total_sales"].transform(
            lambda x: x / x.sum() if x.sum() > 0 else 0
        )

        # Создаем целевую переменную (для прогнозирования используем текущую цену)
        # В реальном сценарии с одним днем данных мы не можем предсказывать будущее,
        # но для обучения модели используем текущую цену как цель
        df["target_price"] = df["avg_price"]

        # Сохраняем список признаков (исключая вспомогательные колонки)
        exclude_cols = ["date", "company", "product", "target_price", "min_price", "max_price", "median_price"]
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]

        # Сохраняем в базу данных
        try:
            self.db_manager.save_dataframe(df, "features")
            logger.info(f"Создано {len(df)} записей признаков для однодневных данных")
            logger.info(f"Количество признаков: {len(self.feature_columns)}")
            logger.info(f"Признаки: {self.feature_columns[:10]}...")  # Показываем первые 10
        except Exception as e:
            logger.error(f"Ошибка при сохранении признаков в БД: {e}")

        return df

    def _create_simple_features(self, start_date_str: str, end_date_str: str) -> pd.DataFrame:
        """
        Создание упрощенных признаков для случая с малым количеством данных (2-6 дней)

        :param start_date_str: начальная дата
        :param end_date_str: конечная дата
        :return: DataFrame с упрощенными признаками
        """
        query = f"""
        SELECT
            DATE(record_date) as date,
            company,
            product,
            AVG(price) as avg_price,
            SUM(count) as total_sales,
            AVG(add_cost) as avg_add_cost,
            COUNT(*) as records_count,
            STDDEV(price) as price_volatility,
            MIN(price) as min_price,
            MAX(price) as max_price
        FROM raw_data
        WHERE DATE(record_date) BETWEEN '{start_date_str}' AND '{end_date_str}'
          AND company IS NOT NULL AND company != ''
          AND product IS NOT NULL AND product != ''
          AND price IS NOT NULL
          AND count IS NOT NULL
        GROUP BY DATE(record_date), company, product
        ORDER BY company, product, date
        """

        df = self.db_manager.execute_query(query)

        if df.empty:
            logger.error("Не удалось создать упрощенные признаки")
            return df

        logger.info(f"Создано {len(df)} записей для упрощенных признаков")

        # Добавляем временные признаки
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.dayofweek
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter
        df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

        # Циклические признаки
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # Добавляем лаги (если есть несколько дней)
        df = self._add_lag_features_pandas(df)

        # Заполняем отсутствующие значения
        df["avg_price_7d"] = df.groupby(["company", "product"])["avg_price"].transform(
            lambda x: x.rolling(window=min(7, len(x)), min_periods=1).mean()
        )
        df["avg_price_30d"] = df["avg_price_7d"]  # Для малого количества дней используем то же значение
        df["price_volatility"] = df["price_volatility"].fillna(0)
        df["sales_momentum"] = df.groupby(["company", "product"])["total_sales"].transform(
            lambda x: x.pct_change(periods=1).fillna(0)
        )
        df["price_to_cost_ratio"] = df["avg_price"] / df["avg_add_cost"].clip(lower=0.01)
        df["price_change_rate"] = df.groupby(["company", "product"])["avg_price"].transform(
            lambda x: x.pct_change(periods=1).fillna(0)
        )

        # Добавляем статистики
        df["price_range"] = df["max_price"] - df["min_price"]
        df["price_variation_coef"] = df["price_volatility"] / df["avg_price"].clip(lower=0.01)
        df["price_per_sale"] = df["avg_price"] / df["total_sales"].clip(lower=1)
        df["cost_efficiency"] = df["total_sales"] / df["avg_add_cost"].clip(lower=0.01)
        df["sales_value"] = df["total_sales"] * df["avg_price"]

        # Создаем целевую переменную (цена на следующий день)
        df["target_price"] = df.groupby(["company", "product"])["avg_price"].shift(-1)

        # Удаляем строки с NaN в целевой переменной
        df = df.dropna(subset=["target_price"])

        # Сохраняем список признаков
        exclude_cols = ["date", "company", "product", "target_price", "min_price", "max_price"]
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]

        # Сохраняем в базу данных
        try:
            self.db_manager.save_dataframe(df, "features")
            logger.info(f"Создано {len(df)} записей упрощенных признаков")
        except Exception as e:
            logger.error(f"Ошибка при сохранении упрощенных признаков: {e}")

        return df

    def _create_full_features(self, start_date_str: str, end_date_str: str) -> pd.DataFrame:
        """
        Создание полных признаков с временными рядами (7+ дней данных)

        :param start_date_str: начальная дата
        :param end_date_str: конечная дата
        :return: DataFrame с признаками
        """
        query = self._build_full_feature_query(start_date_str, end_date_str)
        df = self.db_manager.execute_query(query)

        if df.empty:
            logger.warning("SQL запрос вернул пустой результат")
            return df

        logger.info(f"Получено {len(df)} записей после агрегации")

        # Добавление временных признаков
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_month"] = df["date"].dt.day
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter
        df["week_of_year"] = df["date"].dt.isocalendar().week
        df["is_quarter_end"] = df["date"].dt.is_quarter_end.astype(int)
        df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
        df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

        # Добавление циклических признаков для времени
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # Добавление скользящих статистик (pandas версия для надежности)
        df = self._add_rolling_statistics_pandas(df)

        # Добавление лаговых признаков
        df = self._add_lag_features_pandas(df)

        # Добавление отношений и интеракций
        df = self._add_interaction_features(df)

        # Создание целевой переменной (цена на следующий день)
        df["target_price"] = df.groupby(["company", "product"])["avg_price"].shift(-1)

        # Удаление строк с NaN (которые образовались из-за лагов и сдвигов)
        initial_rows = len(df)
        df = df.dropna()
        logger.info(f"Удалено {initial_rows - len(df)} строк с пропущенными значениями")

        if df.empty:
            logger.warning("После удаления NaN не осталось записей")
            return df

        # Сохранение списка признаков
        self.feature_columns = [col for col in df.columns if col not in ["date", "company", "product", "target_price"]]

        # Сохранение в базу данных
        try:
            self.db_manager.save_dataframe(df, "features")
            logger.info(f"Создано {len(df)} записей объектов с {len(self.feature_columns)} признаками")
        except Exception as e:
            logger.error(f"Ошибка при сохранении признаков в БД: {e}")

        return df

    def _build_full_feature_query(self, start_date_str: str, end_date_str: str) -> str:
        """
        Построение SQL запроса для полных признаков с временными рядами

        :param start_date_str: начальная дата
        :param end_date_str: конечная дата
        :return: SQL запрос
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
                COALESCE(STDDEV(price), 0) as price_std
            FROM raw_data
            WHERE DATE(record_date) BETWEEN '{start_date_str}' AND '{end_date_str}'
              AND company IS NOT NULL AND company != ''
              AND product IS NOT NULL AND product != ''
              AND price IS NOT NULL
              AND count IS NOT NULL
            GROUP BY DATE(record_date), company, product
        )
        SELECT
            date,
            company,
            product,
            avg_price,
            total_sales,
            avg_add_cost,
            price_std as price_volatility,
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
            -- Моментум продаж
            CASE
                WHEN LAG(total_sales, 7) OVER (
                    PARTITION BY company, product
                    ORDER BY date
                ) > 0
                THEN (total_sales - LAG(total_sales, 7) OVER (
                    PARTITION BY company, product
                    ORDER BY date
                )) / NULLIF(LAG(total_sales, 7) OVER (
                    PARTITION BY company, product
                    ORDER BY date
                ), 0)
                ELSE 0
            END as sales_momentum,
            -- Отношение цены к затратам
            avg_price / NULLIF(avg_add_cost, 0) as price_to_cost_ratio,
            -- Изменение цены
            CASE
                WHEN LAG(avg_price, 1) OVER (
                    PARTITION BY company, product ORDER BY date
                ) > 0
                THEN (avg_price - LAG(avg_price, 1) OVER (
                    PARTITION BY company, product ORDER BY date
                )) / NULLIF(LAG(avg_price, 1) OVER (
                    PARTITION BY company, product ORDER BY date
                ), 0)
                ELSE 0
            END as price_change_rate
        FROM daily_agg
        ORDER BY company, product, date
        """

    def _add_rolling_statistics_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление скользящих статистик с помощью pandas

        :param df: DataFrame с данными
        :return: DataFrame с добавленными признаками
        """
        for window in [7, 14, 30]:
            # Скользящее среднее продаж
            df[f"sales_ma_{window}d"] = df.groupby(["company", "product"])["total_sales"].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            # Скользящее стандартное отклонение цены
            df[f"price_std_{window}d"] = df.groupby(["company", "product"])["avg_price"].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
            )

        return df

    def _add_lag_features_pandas(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление лаговых признаков с помощью pandas

        :param df: DataFrame с данными
        :return: DataFrame с добавленными признаками
        """
        for lag in [1, 3, 7, 14]:
            df[f"price_lag_{lag}d"] = df.groupby(["company", "product"])["avg_price"].shift(lag)
            df[f"sales_lag_{lag}d"] = df.groupby(["company", "product"])["total_sales"].shift(lag)

        return df

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавление признаков взаимодействия

        :param df: DataFrame с данными
        :return: DataFrame с добавленными признаками
        """
        # Цена на единицу продаж
        df["price_per_sale"] = df["avg_price"] / df["total_sales"].clip(lower=1)

        # Эффективность затрат
        df["cost_efficiency"] = df["total_sales"] / df["avg_add_cost"].clip(lower=0.01)

        # Ценовой импульс (скользящее среднее изменения цены)
        if "price_change_rate" in df.columns:
            df["price_momentum"] = df.groupby(["company", "product"])["price_change_rate"].transform(
                lambda x: x.rolling(window=7, min_periods=1).mean()
            )
        else:
            df["price_momentum"] = 0

        # Объем продаж на цену
        df["sales_value"] = df["total_sales"] * df["avg_price"]

        # Доля в общих продажах компании
        df["company_sales_share"] = df.groupby(["company", "date"])["total_sales"].transform(
            lambda x: x / x.sum() if x.sum() > 0 else 0
        )

        return df

    def get_feature_names(self) -> List[str]:
        """
        Получение списка признаков

        :return: список названий признаков
        """
        if self.feature_columns is None:
            logger.warning("Признаки еще не созданы")
            return []
        return self.feature_columns

    def get_feature_summary(self) -> pd.DataFrame:
        """
        Получение сводки по признакам

        :return: DataFrame со сводкой
        """
        if self.feature_columns is None:
            logger.warning("Признаки еще не созданы")
            return pd.DataFrame()

        # Получаем последние созданные признаки из базы
        query = """
        SELECT * FROM features
        ORDER BY date DESC
        LIMIT 1000
        """

        df = self.db_manager.execute_query(query)

        if df.empty:
            return pd.DataFrame()

        # Создаем сводку
        summary = []
        for col in self.feature_columns:
            if col in df.columns:
                summary.append(
                    {
                        "feature": col,
                        "dtype": df[col].dtype,
                        "non_null": df[col].notna().sum(),
                        "null_pct": (df[col].isna().sum() / len(df)) * 100,
                        "mean": df[col].mean() if pd.api.types.is_numeric_dtype(df[col]) else None,
                        "std": df[col].std() if pd.api.types.is_numeric_dtype(df[col]) else None,
                        "min": df[col].min() if pd.api.types.is_numeric_dtype(df[col]) else None,
                        "max": df[col].max() if pd.api.types.is_numeric_dtype(df[col]) else None,
                    }
                )

        return pd.DataFrame(summary)
