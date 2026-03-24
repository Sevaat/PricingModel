import pandas as pd
import json
from typing import Dict, Any, Optional, List
from datetime import datetime
import logging
from sqlalchemy import and_

from ..database.db_manager import DatabaseManager
from ..database.models import Model, ModelPerformanceLog

logger = logging.getLogger(__name__)


class ModelManager:
    """Класс для управления версиями моделей"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для управления версиями моделей

        :param db_manager:
        """
        self.db_manager = db_manager

    def get_active_model(self) -> Optional[Dict]:
        """
        Получение активной модели

        :return:
        """
        query = """
        SELECT id, model_name, model_type, model_metrics, training_date
        FROM models 
        WHERE is_active = TRUE 
        ORDER BY training_date DESC LIMIT 1
        """

        result = self.db_manager.execute_query(query)

        if not result.empty:
            model = result.iloc[0].to_dict()
            # Парсим model_metrics из JSON строки в словарь
            if 'model_metrics' in model and isinstance(model['model_metrics'], str):
                try:
                    model['model_metrics'] = json.loads(model['model_metrics'])
                except json.JSONDecodeError:
                    logger.warning(f"Не удалось распарсить model_metrics: {model['model_metrics']}")
            return model

        return None

    def get_model_history(self, model_type: Optional[str] = None,
                         limit: int = 10) -> pd.DataFrame:
        """
        Получение истории моделей

        :param model_type:
        :param limit:

        :return:
        """
        query = """
        SELECT id, model_name, model_type, model_metrics, 
               training_date, is_active
        FROM models
        """

        if model_type:
            query += f" WHERE model_type = '{model_type}'"

        query += f" ORDER BY training_date DESC LIMIT {limit}"

        return self.db_manager.execute_query(query)

    def compare_models(self, model_ids: List[int]) -> pd.DataFrame:
        """
        Сравнение нескольких моделей

        :param model_ids: список ID моделей для сравнения

        :return:
        """
        comparison = []

        for model_id in model_ids:
            query = f"""
            SELECT id, model_name, model_type, model_metrics, training_date
            FROM models WHERE id = {model_id}
            """

            model = self.db_manager.execute_query(query)

            if not model.empty:
                metrics = model.iloc[0]['model_metrics']
                if isinstance(metrics, str):
                    metrics = json.loads(metrics)

                comparison.append({
                    'model_id': model_id,
                    'model_name': model.iloc[0]['model_name'],
                    'model_type': model.iloc[0]['model_type'],
                    'training_date': model.iloc[0]['training_date'],
                    'mae': metrics.get('mae'),
                    'rmse': metrics.get('rmse'),
                    'r2': metrics.get('r2'),
                    'mape': metrics.get('mape')
                })

        return pd.DataFrame(comparison)

    def activate_model(self, model_id: int) -> bool:
        """
        Активация модели

        :param model_id:

        :return:
        """
        try:
            # Деактивация всех моделей
            self.db_manager.execute_update("UPDATE models SET is_active = FALSE")

            # Активация выбранной модели
            query = "UPDATE models SET is_active = TRUE WHERE id = %s"
            self.db_manager.execute_update(query, (model_id,))

            logger.info(f"Модель {model_id} успешно активирована")
            return True

        except Exception as e:
            logger.error(f"Ошибка активации модели: {e}")
            return False

    def archive_model(self, model_id: int) -> bool:
        """
        Архивирование модели (деактивация)

        :param model_id:

        :return:
        """
        try:
            query = "UPDATE models SET is_active = FALSE WHERE id = %s"
            self.db_manager.execute_update(query, (model_id,))

            logger.info(f"Модель {model_id} архивирована")
            return True

        except Exception as e:
            logger.error(f"Ошибка архивации модели: {e}")
            return False

    def get_model_performance_trend(self, model_id: int,
                                   days_back: int = 30) -> pd.DataFrame:
        """
        Получение тренда производительности модели

        :param model_id:
        :param days_back:

        :return:
        """
        query = f"""
        SELECT check_date, mae, rmse, r2_score, mape, predictions_count
        FROM model_performance_logs
        WHERE model_id = {model_id}
        AND check_date >= CURRENT_DATE - INTERVAL '{days_back} days'
        ORDER BY check_date
        """

        return self.db_manager.execute_query(query)

    def get_best_model_by_metric(self, metric: str = 'r2') -> Optional[Dict]:
        """
        Получение лучшей модели по метрике

        :param metric:

        :return:
        """
        query = f"""
        SELECT id, model_name, model_type, model_metrics, training_date
        FROM models
        WHERE model_metrics->>'{metric}' IS NOT NULL
        ORDER BY (model_metrics->>'{metric}')::float DESC
        LIMIT 1
        """

        result = self.db_manager.execute_query(query)

        if not result.empty:
            return result.iloc[0].to_dict()

        return None

    def delete_old_models(self, days_old: int = 180) -> int:
        """
        Удаление старых неактивных моделей

        :param days_old:

        :return:
        """
        query = f"""
        DELETE FROM models 
        WHERE is_active = FALSE 
        AND training_date < CURRENT_DATE - INTERVAL '{days_old} days'
        RETURNING id
        """

        result = self.db_manager.execute_query(query)
        deleted_count = len(result) if not result.empty else 0

        logger.info(f"Удалены старые модели {deleted_count}")

        return deleted_count