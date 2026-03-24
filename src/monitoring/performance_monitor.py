import logging
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config.settings import MONITORING_CONFIG
from src.database.db_manager import DatabaseManager

logger = logging.getLogger(__name__)


class PerformanceMonitor:
    """Класс для мониторинга производительности модели"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для мониторинга производительности модели

        :param db_manager:
        """
        self.db_manager = db_manager

    def log_prediction_performance(self, model_id: int, predictions_df: pd.DataFrame):
        """
        Логирование производительности прогнозов

        :param model_id:
        :param predictions_df:

        :return:
        """
        # Получение фактических цен
        query = """
        SELECT date, company, product, avg_price as actual_price
        FROM features
        WHERE date >= CURRENT_DATE - INTERVAL '30 days'
        """

        actual_df = self.db_manager.execute_query(query)

        if actual_df.empty:
            logger.warning("Фактические цены для сравнения отсутствуют")
            return

        # Объединение прогнозов с фактическими значениями
        # Переименовываем колонку actual_price в actual_price для ясности
        actual_df = actual_df.rename(columns={"actual_price": "actual_price_value"})

        merged = predictions_df.merge(actual_df, on=["company", "product", "date"], how="left")

        # Расчет метрик - используем переименованную колонку
        valid_predictions = merged.dropna(subset=["actual_price_value"])

        if len(valid_predictions) > 0:
            metrics = {
                "mae": np.mean(np.abs(valid_predictions["predicted_price"] - valid_predictions["actual_price_value"])),
                "mape": np.mean(
                    np.abs(
                        (valid_predictions["predicted_price"] - valid_predictions["actual_price_value"])
                        / valid_predictions["actual_price_value"]
                    )
                )
                * 100,
                "predictions_count": len(valid_predictions),
            }

            # Сохранение в БД
            query = """
            INSERT INTO model_performance_logs
            (model_id, mae, mape, predictions_count, check_date)
            VALUES (%s, %s, %s, %s, %s)
            """

            self.db_manager.execute_update(
                query, (model_id, metrics["mae"], metrics["mape"], metrics["predictions_count"], datetime.now())
            )

            # Проверка порогов
            if metrics["mape"] > MONITORING_CONFIG["mape_threshold"]:
                logger.warning(f"MAPE {metrics['mape']:.2f}% превышает пороговое значение \
    {MONITORING_CONFIG['mape_threshold']}%")
                self._trigger_alert(model_id, metrics)

            logger.info(f"Зафиксированы метрики: {metrics}")

    def log_training_performance(self, metrics: Dict[str, Any]):
        """
        Логирование метрик обучения

        :param metrics:

        :return:
        """
        # Сохранение в БД (уже делается в PricePredictor)
        pass

    def _trigger_alert(self, model_id: int, metrics: Dict[str, Any]):
        """
        Триггер для алерта о снижении качества

        :param model_id:
        :param metrics:

        :return:
        """
        alert_query = """
        UPDATE model_performance_logs
        SET alert_triggered = TRUE,
            alert_message = %s
        WHERE model_id = %s AND check_date = CURRENT_DATE
        """

        message = f"Обнаружено снижение производительности.: MAPE={metrics['mape']:.2f}%"
        self.db_manager.execute_update(alert_query, (message, model_id))

        # Здесь можно добавить отправку email или уведомления
        logger.warning(f"ВНИМАНИЕ: {message}")

    def get_model_performance_summary(self, days_back: int = 30) -> pd.DataFrame:
        """
        Получение сводки производительности модели

        :param days_back:

        :return:
        """
        query = f"""
        SELECT
            m.model_name,
            m.model_type,
            m.training_date,
            m.model_metrics->>'r2' as r2_score,
            m.model_metrics->>'mae' as mae,
            COUNT(p.id) as total_predictions,
            AVG(l.mape) as avg_mape
        FROM models m
        LEFT JOIN predictions p ON m.id = p.model_id
        LEFT JOIN model_performance_logs l ON m.id = l.model_id
        WHERE m.training_date >= CURRENT_DATE - INTERVAL '{days_back} days'
        GROUP BY m.id, m.model_name, m.model_type, m.training_date, m.model_metrics
        ORDER BY m.training_date DESC
        """

        return self.db_manager.execute_query(query)
