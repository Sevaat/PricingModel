import pandas as pd
import logging
from typing import Dict, Any, Optional
from datetime import datetime, timedelta

from ..database.db_manager import DatabaseManager
from ..features.feature_engineer import FeatureEngineer
from ..models.price_predictor import PricePredictor
from ..prediction.predictor import PredictionEngine
from ..monitoring.performance_monitor import PerformanceMonitor
from ..config.settings import PREDICTION_CONFIG

logger = logging.getLogger(__name__)


class PredictionPipeline:
    """Пайплайн для прогнозирования цен"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса пайплайна для прогнозирования цен

        :param db_manager:
        """
        self.db_manager = db_manager
        self.feature_engineer = FeatureEngineer(db_manager)
        self.predictor = PricePredictor(db_manager)
        self.prediction_engine = PredictionEngine(db_manager, self.predictor)
        self.monitor = PerformanceMonitor(db_manager)

    def run(self, days_ahead: Optional[int] = None,
            with_confidence: bool = True) -> Dict[str, Any]:
        """
        Запуск пайплайна прогнозирования

        :param days_ahead: количество дней для прогноза
        :param with_confidence: включить доверительные интервалы

        :return: результат выполнения
        """
        logger.info("Запуск конвейера прогнозирования")

        try:
            # Шаг 1: Загрузка последних данных
            logger.info("Шаг 1: Загрузка последних данных")
            features_df = self._get_latest_features()

            if features_df.empty:
                return {'status': 'failed', 'reason': 'no_data'}

            # Шаг 2: Загрузка модели
            logger.info("Шаг 2: Загрузка модели")
            if not self.predictor.load_model():
                return {'status': 'failed', 'reason': 'no_model'}

            # Шаг 3: Создание прогнозов
            logger.info("Шаг 3: Формирование прогнозов")
            if with_confidence:
                predictions_df = self.prediction_engine.predict_with_confidence(features_df)
            else:
                predictions = self.predictor.predict(features_df)
                predictions_df = self._create_predictions_df(features_df, predictions)

            # Шаг 4: Сохранение прогнозов
            logger.info("Шаг 4: Сохранение прогнозов")
            saved_count = self.prediction_engine.save_predictions(predictions_df)

            # Шаг 5: Мониторинг качества
            logger.info("Шаг 5: Контроль качества")
            active_model = self._get_active_model()
            if active_model:
                self.monitor.log_prediction_performance(
                    active_model['id'],
                    predictions_df
                )

            logger.info(f"Конвейер прогнозирования завершен: сохранено {saved_count} прогнозов")

            return {
                'status': 'success',
                'predictions_count': saved_count,
                'predictions_df': predictions_df
            }

        except Exception as e:
            logger.error(f"Конвейер прогнозирования завершился с ошибкой: {e}")
            return {'status': 'failed', 'reason': str(e)}

    def _get_latest_features(self) -> pd.DataFrame:
        """
        Получение последних данных для прогнозирования

        :return:
        """
        query = """
        SELECT * FROM features 
        WHERE date >= CURRENT_DATE - INTERVAL '30 days'
        ORDER BY date DESC
        """

        return self.db_manager.execute_query(query)

    def _create_predictions_df(self, features_df: pd.DataFrame,
                               predictions: pd.Series) -> pd.DataFrame:
        """
        Создание DataFrame с прогнозами

        :param features_df:
        :param predictions:
        :return:
        """
        predictions_df = features_df[['company', 'product', 'date', 'avg_price']].copy()
        predictions_df['predicted_price'] = predictions
        predictions_df['prediction_date'] = datetime.now().date()

        return predictions_df

    def _get_active_model(self) -> Optional[Dict]:
        """
        Получение активной модели

        :return:
        """
        query = """
        SELECT id FROM models 
        WHERE is_active = TRUE 
        ORDER BY training_date DESC LIMIT 1
        """

        result = self.db_manager.execute_query(query)

        if not result.empty:
            return {'id': result.iloc[0]['id']}

        return None