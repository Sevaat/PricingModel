import sys
import time
import schedule
import logging
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database.db_manager import DatabaseManager
from src.pipeline.training_pipeline import TrainingPipeline
from src.pipeline.prediction_pipeline import PredictionPipeline
from src.monitoring.performance_monitor import PerformanceMonitor
from src.monitoring.alert_system import AlertSystem
from src.utils.logger import setup_logging
from src.config.settings import LOGGING_CONFIG, TRAINING_CONFIG, MONITORING_CONFIG

# Настройка логирования
setup_logging(LOGGING_CONFIG)
logger = logging.getLogger(__name__)


class TaskScheduler:
    """Класс для управления планировщиком задач"""

    def __init__(self):
        """Инициализация класса для управления планировщиком задач"""
        self.db_manager = DatabaseManager()
        self.training_pipeline = TrainingPipeline(self.db_manager)
        self.prediction_pipeline = PredictionPipeline(self.db_manager)
        self.monitor = PerformanceMonitor(self.db_manager)
        self.alert_system = AlertSystem(self.db_manager)

    def retrain_model(self):
        """
        Переобучение модели

        :return:
        """
        try:
            logger.info("=" * 60)
            logger.info("Начало планового переобучения модели")
            logger.info("=" * 60)

            result = self.training_pipeline.run(
                model_type=TRAINING_CONFIG.get('default_model', 'random_forest'),
                force_retrain=True
            )

            if result['status'] == 'success':
                logger.info(f"Модель успешно переобучена. R²: {result['metrics']['r2']:.4f}")
                self.alert_system.send_notification(
                    "Успех переобучения модели",
                    f"Модель успешно переобучена с R²={result['metrics']['r2']:.4f}"
                )
            else:
                logger.error(f"Переобучение модели не удалось: {result.get('reason')}")
                self.alert_system.send_alert(
                    "Переобучение модели не удалось",
                    f"Переподготовка не удалась: {result.get('reason')}"
                )

        except Exception as e:
            logger.error(f"Ошибка во время запланированного переобучения: {e}")
            self.alert_system.send_alert("Ошибка переобучения модели", str(e))

    def make_daily_predictions(self):
        """
        Ежедневное прогнозирование

        :return:
        """
        try:
            logger.info("Начальные ежедневные прогнозы")

            result = self.prediction_pipeline.run()

            if result['status'] == 'success':
                logger.info(f"Ежедневные прогнозы завершены: {result['predictions_count']} прогнозы")

                # Проверка качества прогнозов
                self.monitor.check_prediction_quality()
            else:
                logger.error(f"Ежедневные прогнозы не оправдались: {result.get('reason')}")

        except Exception as e:
            logger.error(f"Ошибка при ежедневных прогнозах: {e}")

    def check_model_drift(self):
        """
        Проверка дрейфа модели

        :return:
        """
        try:
            logger.info("Проверка дрейфа модели")

            # Получение последней активной модели
            query = """
            SELECT id, model_metrics->>'r2' as baseline_r2
            FROM models 
            WHERE is_active = TRUE 
            ORDER BY training_date DESC LIMIT 1
            """

            result = self.db_manager.execute_query(query)
            if result.empty:
                logger.warning("Активная модель не найдена")
                return

            model_id = result.iloc[0]['id']
            baseline_r2 = float(result.iloc[0]['baseline_r2']) if result.iloc[0]['baseline_r2'] else 0

            # Получение текущей производительности
            current_perf = self.monitor.get_current_performance(model_id)

            if current_perf:
                degradation = baseline_r2 - current_perf['r2']

                if degradation > MONITORING_CONFIG.get('drift_threshold', 0.1):
                    logger.warning(f"Обнаружен дрейф модели! Снижение R²: {degradation:.4f}")
                    self.alert_system.send_alert(
                        "Обнаружен дрейф модели",
                        f"Производительность модели снизилась из-за {degradation:.2%}"
                    )

        except Exception as e:
            logger.error(f"Проверка ошибок дрейфа модели: {e}")

    def cleanup_old_data(self):
        """
        Очистка старых данных

        :return:
        """
        try:
            logger.info("Очистка устаревших данных")

            # Удаление старых логов (старше 90 дней)
            cleanup_query = """
            DELETE FROM model_performance_logs 
            WHERE created_at < CURRENT_DATE - INTERVAL '90 days'
            """

            deleted_count = self.db_manager.execute_update(cleanup_query)
            if deleted_count > 0:
                logger.info(f"Удалено {deleted_count} устаревших журналов производительности")

        except Exception as e:
            logger.error(f"Ошибка во время очистки: {e}")

    def run(self):
        """
        Запуск планировщика

        :return:
        """
        # Расписание задач
        schedule.every(TRAINING_CONFIG['retraining_interval_hours']).hours.do(self.retrain_model)
        schedule.every().day.at("01:00").do(self.make_daily_predictions)
        schedule.every().day.at("03:00").do(self.check_model_drift)
        schedule.every().sunday.at("04:00").do(self.cleanup_old_data)

        logger.info("Планировщик задач запущен")
        logger.info(f"   - Переподготовка: каждые {TRAINING_CONFIG['retraining_interval_hours']} часов")
        logger.info("   - Ежедневные прогнозы: 01:00")
        logger.info("   - Проверка дрейфа модели: 03:00")
        logger.info("   - Очистка: воскресенье 04:00")

        try:
            while True:
                schedule.run_pending()
                time.sleep(60)  # Проверка каждую минуту

        except KeyboardInterrupt:
            logger.info("Планировщик остановлен пользователем")
        except Exception as e:
            logger.error(f"Ошибка планировщика: {e}")
            raise


def main():
    """
    Основная функция

    :return:
    """
    print("=" * 60)
    print("ПЛАНИРОВЩИК ЗАДАЧ ПРОГНОЗИРОВАНИЯ ЦЕН")
    print("=" * 60)
    print("Нажмите Ctrl+C для остановки")
    print("=" * 60)

    scheduler = TaskScheduler()

    # Опционально: запуск немедленного переобучения при старте
    if len(sys.argv) > 1 and sys.argv[1] == '--retrain-now':
        print("\nНемедленное проведение переподготовки...")
        scheduler.retrain_model()

    scheduler.run()


if __name__ == "__main__":
    main()