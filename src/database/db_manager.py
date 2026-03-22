import psycopg2
import pandas as pd
from sqlalchemy import create_engine, text
from typing import Optional, Dict, Any, List
from contextlib import contextmanager
import logging
from ..config.settings import DB_CONFIG

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Класс для управления подключением к базе данных"""

    def __init__(self, db_config: Dict[str, Any] = None):
        """
        Инициализация класса для управления подключением к базе данных

        :param db_config: конфигурации подключения к базе данных
        """
        self.db_config = db_config or DB_CONFIG
        self._engine = None

    @property
    def engine(self):
        """
        Ленивое создание SQLAlchemy engine

        :return:
        """
        if self._engine is None:
            self._engine = create_engine(
                f"postgresql://{self.db_config['user']}:{self.db_config['password']}"
                f"@{self.db_config['host']}:{self.db_config['port']}/{self.db_config['database']}"
            )
        return self._engine

    @contextmanager
    def get_connection(self):
        """
        Контекстный менеджер для подключения к БД

        :return:
        """
        conn = None
        try:
            conn = psycopg2.connect(**self.db_config)
            yield conn
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Ошибка базы данных: {e}")
            raise
        finally:
            if conn:
                conn.close()

    def execute_query(self, query: str, params: tuple = None) -> Optional[pd.DataFrame]:
        """
        Выполнение SQL запроса и возврат результата как DataFrame

        :param query:
        :param params:

        :return: результат как DataFrame
        """
        try:
            with self.get_connection() as conn:
                if params:
                    return pd.read_sql(query, conn, params=params)
                else:
                    return pd.read_sql(query, conn)
        except Exception as e:
            logger.error(f"Выполнение запроса завершилось с ошибкой: {e}")
            raise

    def execute_update(self, query: str, params: tuple = None) -> int:
        """
        Выполнение UPDATE/INSERT/DELETE запроса

        :param query:
        :param params:

        :return:
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, params)
                    return cursor.rowcount
        except Exception as e:
            logger.error(f"Выполнение обновления завершилось с ошибкой: {e}")
            raise

    def create_tables(self):
        """
        Создание всех необходимых таблиц

        :return:
        """
        create_tables_sql = """
        -- Таблица для исходных данных
        CREATE TABLE IF NOT EXISTS raw_data (
            id SERIAL PRIMARY KEY,
            price DECIMAL(10, 2) NOT NULL,
            count INTEGER NOT NULL,
            add_cost DECIMAL(10, 2),
            company VARCHAR(255),
            product VARCHAR(255),
            record_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            data_source VARCHAR(50) DEFAULT 'csv',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- Таблица для признаков
        CREATE TABLE IF NOT EXISTS features (
            id SERIAL PRIMARY KEY,
            date DATE NOT NULL,
            company VARCHAR(255),
            product VARCHAR(255),
            avg_price DECIMAL(10, 2),
            total_sales INTEGER,
            avg_add_cost DECIMAL(10, 2),
            avg_price_7d DECIMAL(10, 2),
            avg_price_30d DECIMAL(10, 2),
            price_volatility DECIMAL(10, 4),
            sales_momentum DECIMAL(10, 4),
            price_to_cost_ratio DECIMAL(10, 4),
            price_lag_1d DECIMAL(10, 2),
            price_lag_7d DECIMAL(10, 2),
            sales_lag_1d INTEGER,
            day_of_week INTEGER,
            month INTEGER,
            quarter INTEGER,
            week_of_year INTEGER,
            is_quarter_end INTEGER,
            target_price DECIMAL(10, 2),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- Таблица для моделей
        CREATE TABLE IF NOT EXISTS models (
            id SERIAL PRIMARY KEY,
            model_name VARCHAR(100),
            model_type VARCHAR(50),
            model_parameters JSONB,
            model_metrics JSONB,
            feature_importance JSONB,
            training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            training_data_start_date DATE,
            training_data_end_date DATE,
            model_blob BYTEA,
            is_active BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- Таблица для прогнозов
        CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY,
            model_id INTEGER REFERENCES models(id),
            company VARCHAR(255),
            product VARCHAR(255),
            predicted_price DECIMAL(10, 2),
            actual_price DECIMAL(10, 2),
            confidence_lower DECIMAL(10, 2),
            confidence_upper DECIMAL(10, 2),
            prediction_date DATE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- Таблица для мониторинга
        CREATE TABLE IF NOT EXISTS model_performance_logs (
            id SERIAL PRIMARY KEY,
            model_id INTEGER REFERENCES models(id),
            check_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            mae DECIMAL(10, 4),
            rmse DECIMAL(10, 4),
            r2_score DECIMAL(5, 4),
            mape DECIMAL(10, 2),
            predictions_count INTEGER,
            alert_triggered BOOLEAN DEFAULT FALSE,
            alert_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        -- Индексы для оптимизации
        CREATE INDEX IF NOT EXISTS idx_raw_data_date ON raw_data(record_date);
        CREATE INDEX IF NOT EXISTS idx_raw_data_company_product ON raw_data(company, product);
        CREATE INDEX IF NOT EXISTS idx_features_date ON features(date);
        CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions(prediction_date);
        """

        with self.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(create_tables_sql)
                logger.info("Таблицы базы данных успешно созданы")

    def save_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = 'append'):
        """
        Сохранение DataFrame в таблицу

        :param df:
        :param table_name:
        :param if_exists:

        :return:
        """
        try:
            df.to_sql(table_name, self.engine, if_exists=if_exists, index=False)
            logger.info(f"Saved {len(df)} rows to {table_name}")
        except Exception as e:
            logger.error(f"Не удалось сохранить датафрейм в {table_name}: {e}")
            raise

    def get_latest_data(self, days_back: int = 30) -> pd.DataFrame:
        """
        Получение последних данных

        :param days_back:

        :return:
        """
        query = f"""
        SELECT * FROM raw_data 
        WHERE record_date >= CURRENT_DATE - INTERVAL '{days_back} days'
        ORDER BY record_date DESC
        """
        return self.execute_query(query)