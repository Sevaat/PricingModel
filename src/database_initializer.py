import logging
import os

import psycopg2
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

# ключи подключения к БД
DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USERNAME"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
}


def init_database() -> None:
    """Инициализация базы данных: создание таблиц"""

    create_tables_sql = """
    -- Создаем таблицу для исходных данных
    CREATE TABLE IF NOT EXISTS raw_data (
        id SERIAL PRIMARY KEY,
        price DECIMAL(10, 2) NOT NULL,
        count INTEGER NOT NULL,
        add_cost DECIMAL(10, 2),
        company VARCHAR(255),
        product VARCHAR(255),
        record_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        data_source VARCHAR(50) DEFAULT 'csv'
    );

    -- Таблица для агрегированных данных и фич
    CREATE TABLE IF NOT EXISTS features (
        id SERIAL PRIMARY KEY,
        product_id VARCHAR(255),
        company VARCHAR(255),
        avg_price_7d DECIMAL(10, 2),
        avg_price_30d DECIMAL(10, 2),
        price_volatility DECIMAL(10, 4),
        sales_momentum DECIMAL(10, 4),
        total_sales_7d INTEGER,
        avg_add_cost DECIMAL(10, 2),
        price_to_cost_ratio DECIMAL(10, 4),
        feature_date DATE,
        target_price DECIMAL(10, 2),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Таблица для обученных моделей
    CREATE TABLE IF NOT EXISTS models (
        id SERIAL PRIMARY KEY,
        model_name VARCHAR(100),
        model_type VARCHAR(50),
        model_parameters JSONB,
        model_metrics JSONB,
        training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        training_data_end_date DATE,
        model_blob BYTEA,
        is_active BOOLEAN DEFAULT FALSE
    );

    -- Таблица для прогнозов
    CREATE TABLE IF NOT EXISTS predictions (
        id SERIAL PRIMARY KEY,
        model_id INTEGER REFERENCES models(id),
        product_id VARCHAR(255),
        company VARCHAR(255),
        predicted_price DECIMAL(10, 2),
        actual_price DECIMAL(10, 2),
        prediction_date DATE,
        confidence_lower DECIMAL(10, 2),
        confidence_upper DECIMAL(10, 2),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Индексы для производительности
    CREATE INDEX IF NOT EXISTS idx_raw_data_date ON raw_data(record_date);
    CREATE INDEX IF NOT EXISTS idx_features_date ON features(feature_date);
    CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions(prediction_date);
    """

    conn = None
    cursor = None

    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()

        cursor.execute(create_tables_sql)
        conn.commit()

        logger.info("Таблицы базы данных успешно созданы.")

    except Exception as e:
        logger.error(f"Ошибка при создании таблиц: {e}")
        if conn:
            conn.rollback()

    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()
