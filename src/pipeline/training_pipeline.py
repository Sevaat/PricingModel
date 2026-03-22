import logging
from datetime import datetime
from typing import Optional, Dict, Any
import pandas as pd
from ..database.db_manager import DatabaseManager
from ..data.data_loader import DataLoader
from ..features.feature_engineer import FeatureEngineer
from ..models.price_predictor import PricePredictor
from ..monitoring.performance_monitor import PerformanceMonitor
from ..config.settings import TRAINING_CONFIG

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """Пайплайн для обучения модели"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для обучения модели

        :param db_manager:
        """
        self.db_manager = db_manager
        self.data_loader = DataLoader(db_manager)
        self.feature_engineer = FeatureEngineer(db_manager)
        self.predictor = PricePredictor(db_manager)
        self.monitor = PerformanceMonitor(db_manager)

    def run(self, csv_path: Optional[str] = None,
            model_type: str = 'random_forest',
            force_retrain: bool = False) -> Dict[str, Any]:
        """
        Запуск полного пайплайна обучения

        :param csv_path: путь к CSV файлу (опционально)
        :param model_type: тип модели
        :param force_retrain: принудительное переобучение

        :return: метрики обученной модели
        """
        logger.info("=" * 60)
        logger.info("Запуск процесса обучения")
        logger.info("=" * 60)

        try:
            # Шаг 1: Загрузка данных
            if csv_path:
                logger.info(f"Шаг 1: Загрузка данных из {csv_path}")
                records_count = self.data_loader.load_csv(csv_path)
                logger.info(f"Загружено {records_count} записей")

            # Шаг 2: Проверка достаточности данных
            logger.info("Шаг 2: Проверка достаточности данных")
            data_count = self._check_data_availability()
            if data_count < TRAINING_CONFIG['min_samples_for_training']:
                logger.warning(f"Недостаточно данных: {data_count} записей найдено")
                return {'status': 'failed', 'reason': 'insufficient'}

            # Шаг 3: Создание признаков
            logger.info("Шаг 3: Создание признаков")
            features_df = self.feature_engineer.create_features()

            if features_df.empty:
                logger.error("Признаки не созданы")
                return {'status': 'failed', 'reason': 'no_features'}

            logger.info(f"Создано {len(features_df)} признаков записей")

            # Шаг 4: Обучение модели
            logger.info(f"Шаг 4: Тренировка модели {model_type}")
            metrics = self.predictor.train(features_df, model_type)

            # Шаг 5: Сохранение метрик
            logger.info("Шаг 5: Сохранение метрик")
            self.monitor.log_training_performance(metrics)

            logger.info("=" * 60)
            logger.info(f"Обучение успешно завершено")
            logger.info(f"Метрики модели: MAE={metrics['mae']:.2f}, "
                       f"RMSE={metrics['rmse']:.2f}, R²={metrics['r2']:.4f}")
            logger.info("=" * 60)

            return {'status': 'success', 'metrics': metrics}

        except Exception as e:
            logger.error(f"Процесс обучения завершился с ошибкой: {e}")
            return {'status': 'failed', 'reason': str(e)}

    def _check_data_availability(self) -> int:
        """
        Проверка наличия данных в базе

        :return:
        """
        query = "SELECT COUNT(*) as count FROM raw_data"
        result = self.db_manager.execute_query(query)
        return result.iloc[0]['count'] if not result.empty else 0