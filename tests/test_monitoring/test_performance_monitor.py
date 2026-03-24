from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.monitoring.performance_monitor import PerformanceMonitor


class TestPerformanceMonitor:
    """Тесты для PerformanceMonitor"""

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        monitor = PerformanceMonitor(mock_db_manager)
        assert monitor.db_manager == mock_db_manager

    def test_log_prediction_performance_success(self, mock_db_manager, sample_predictions):
        """Тест успешного логирования производительности прогнозов"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Убеждаемся, что в sample_predictions есть колонка 'date'
        if "date" not in sample_predictions.columns:
            sample_predictions = sample_predictions.copy()
            sample_predictions["date"] = sample_predictions["prediction_date"]

        # Создаем фактические данные
        actual_df = pd.DataFrame(
            {
                "date": sample_predictions["date"],
                "company": sample_predictions["company"],
                "product": sample_predictions["product"],
                "actual_price": sample_predictions["predicted_price"] * (1 + np.random.randn(50) * 0.05),
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        monitor.log_prediction_performance(model_id=1, predictions_df=sample_predictions)

        assert mock_db_manager.execute_query.call_count >= 1
        # В методе может быть два execute_update (INSERT и UPDATE alert)
        assert mock_db_manager.execute_update.call_count >= 1

    def test_log_prediction_performance_no_actual_data(self, mock_db_manager, sample_predictions):
        """Тест логирования производительности без фактических данных"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Возвращаем пустой DataFrame
        mock_db_manager.execute_query.return_value = pd.DataFrame()

        monitor.log_prediction_performance(model_id=1, predictions_df=sample_predictions)

        # Проверяем, что execute_update не вызывался
        mock_db_manager.execute_update.assert_not_called()

    def test_log_prediction_performance_empty_predictions(self, mock_db_manager):
        """Тест логирования производительности с пустыми прогнозами"""
        monitor = PerformanceMonitor(mock_db_manager)

        empty_predictions = pd.DataFrame()

        monitor.log_prediction_performance(model_id=1, predictions_df=empty_predictions)

        # Проверяем, что execute_update не вызывался
        mock_db_manager.execute_update.assert_not_called()

    def test_log_prediction_performance_with_mape_threshold(self, mock_db_manager, sample_predictions):
        """Тест проверки порога MAPE"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Создаем фактические данные с большой ошибкой
        actual_df = pd.DataFrame(
            {
                "date": sample_predictions["prediction_date"],
                "company": sample_predictions["company"],
                "product": sample_predictions["product"],
                "actual_price": sample_predictions["predicted_price"] * 2,  # 100% ошибка
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        # Мокируем MONITORING_CONFIG
        with patch("src.monitoring.performance_monitor.MONITORING_CONFIG", {"mape_threshold": 10.0}):
            with patch.object(monitor, "_trigger_alert") as mock_alert:
                monitor.log_prediction_performance(model_id=1, predictions_df=sample_predictions)

                # Проверяем, что алерт был вызван
                mock_alert.assert_called_once()

                # Проверяем, что переданные метрики содержат высокую MAPE
                call_args = mock_alert.call_args[0]
                assert call_args[0] == 1  # model_id
                assert call_args[1]["mape"] > 10  # MAPE выше порога

    def test_log_prediction_performance_mape_calculation(self, mock_db_manager):
        """Тест точности расчета MAPE"""
        monitor = PerformanceMonitor(mock_db_manager)

        test_date = datetime.now().date()
        predictions_df = pd.DataFrame(
            {
                "company": ["A", "B", "C"],
                "product": ["P1", "P2", "P3"],
                "date": [test_date] * 3,
                "predicted_price": [100, 200, 300],
            }
        )

        actual_df = pd.DataFrame(
            {
                "date": [test_date] * 3,
                "company": ["A", "B", "C"],
                "product": ["P1", "P2", "P3"],
                "actual_price": [110, 190, 310],
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        monitor.log_prediction_performance(model_id=1, predictions_df=predictions_df)

        # Проверяем расчет MAPE
        # Берем первый вызов execute_update (INSERT)
        call_args = mock_db_manager.execute_update.call_args_list[0][0]
        _, params = call_args
        mape = params[2]  # MAPE в процентах

        # Ожидаемая MAPE: (10/100 + 10/200 + 10/300) / 3 * 100 = 6.11%
        expected_mape = (10 / 100 + 10 / 200 + 10 / 300) / 3 * 100
        assert mape == pytest.approx(expected_mape, abs=0.5)

    def test_trigger_alert(self, mock_db_manager):
        """Тест триггера алерта"""
        monitor = PerformanceMonitor(mock_db_manager)

        metrics = {"mae": 15.5, "mape": 25.3, "predictions_count": 100}

        mock_db_manager.execute_update.return_value = 1

        monitor._trigger_alert(model_id=1, metrics=metrics)

        # Проверяем, что execute_update был вызван
        mock_db_manager.execute_update.assert_called_once()

        # Проверяем параметры запроса
        call_args = mock_db_manager.execute_update.call_args[0]
        assert "UPDATE model_performance_logs" in call_args[0]
        assert "alert_triggered = TRUE" in call_args[0]
        assert "alert_message = %s" in call_args[0]

        # Проверяем сообщение
        assert "Обнаружено снижение производительности" in call_args[1][0]
        assert "MAPE=25.30%" in call_args[1][0]
        assert call_args[1][1] == 1  # model_id

    def test_get_model_performance_summary(self, mock_db_manager):
        """Тест получения сводки производительности"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Создаем тестовые данные
        summary_df = pd.DataFrame(
            {
                "model_name": ["rf_model", "gb_model", "xgb_model"],
                "model_type": ["random_forest", "gradient_boosting", "xgboost"],
                "training_date": [datetime.now() - timedelta(days=i) for i in range(3)],
                "r2_score": [0.85, 0.82, 0.88],
                "mae": [5.2, 5.8, 4.9],
                "total_predictions": [100, 95, 98],
                "avg_mape": [8.5, 9.2, 7.8],
            }
        )

        mock_db_manager.execute_query.return_value = summary_df

        result = monitor.get_model_performance_summary(days_back=30)

        # Проверяем, что запрос был выполнен
        mock_db_manager.execute_query.assert_called_once()

        # Проверяем результат
        assert not result.empty
        assert len(result) == 3
        assert "model_name" in result.columns
        assert "model_type" in result.columns
        assert "r2_score" in result.columns
        assert "avg_mape" in result.columns

        # Проверяем, что запрос содержит правильный интервал
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "INTERVAL '30 days'" in call_args

    def test_get_model_performance_summary_empty(self, mock_db_manager):
        """Тест получения пустой сводки производительности"""
        monitor = PerformanceMonitor(mock_db_manager)

        mock_db_manager.execute_query.return_value = pd.DataFrame()

        result = monitor.get_model_performance_summary()

        assert result.empty

    def test_log_prediction_performance_multiple_models(self, mock_db_manager):
        """Тест логирования производительности для нескольких моделей"""
        monitor = PerformanceMonitor(mock_db_manager)

        test_date = datetime.now().date()

        # Создаем фактические данные
        actual_df = pd.DataFrame(
            {
                "date": [test_date] * 10,
                "company": ["A"] * 10,
                "product": ["P1"] * 10,
                "actual_price": np.random.uniform(80, 120, 10),
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        # Логируем для разных моделей
        for model_id in [1, 2, 3]:
            predictions_df = pd.DataFrame(
                {
                    "company": ["A"] * 10,
                    "product": ["P1"] * 10,
                    "date": [test_date] * 10,
                    "predicted_price": np.random.uniform(80, 120, 10),
                }
            )
            monitor.log_prediction_performance(model_id=model_id, predictions_df=predictions_df)

        # В методе log_prediction_performance может быть два execute_update:
        # 1. INSERT в model_performance_logs
        # 2. UPDATE alert (если превышен порог)
        # Поэтому проверяем, что было вызвано 3 * 2 = 6 раз
        assert mock_db_manager.execute_update.call_count == 6

    def test_log_prediction_performance_with_partial_match(self, mock_db_manager):
        """Тест логирования с частичным совпадением прогнозов и фактических данных"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Прогнозы для 5 продуктов
        predictions_df = pd.DataFrame(
            {
                "company": ["A", "A", "B", "B", "C"],
                "product": ["P1", "P2", "P1", "P2", "P1"],
                "date": [datetime.now().date()] * 5,
                "predicted_price": [100, 150, 200, 250, 300],
            }
        )

        # Фактические данные только для 3 продуктов
        actual_df = pd.DataFrame(
            {
                "date": [datetime.now().date()] * 3,
                "company": ["A", "A", "B"],
                "product": ["P1", "P2", "P1"],
                "actual_price": [105, 148, 195],
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        monitor.log_prediction_performance(model_id=1, predictions_df=predictions_df)

        # Проверяем, что сохраненные метрики используют только совпавшие записи
        call_args = mock_db_manager.execute_update.call_args[0]
        _, params = call_args
        predictions_count = params[3]

        # Должно быть только 3 совпавшие записи
        assert predictions_count == 3

    def test_log_prediction_performance_with_nan_values(self, mock_db_manager):
        """Тест логирования с NaN значениями в прогнозах"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Прогнозы с NaN
        predictions_df = pd.DataFrame(
            {
                "company": ["A", "B", "C"],
                "product": ["P1", "P2", "P3"],
                "date": [datetime.now().date()] * 3,
                "predicted_price": [100, np.nan, 300],
            }
        )

        actual_df = pd.DataFrame(
            {
                "date": [datetime.now().date()] * 2,
                "company": ["A", "C"],
                "product": ["P1", "P3"],
                "actual_price": [105, 295],
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        # Должно работать без ошибок
        monitor.log_prediction_performance(model_id=1, predictions_df=predictions_df)

        # Проверяем, что execute_update был вызван
        mock_db_manager.execute_update.assert_called_once()

        # Проверяем, что NaN пропущены
        call_args = mock_db_manager.execute_update.call_args[0]
        _, params = call_args
        predictions_count = params[3]
        assert predictions_count == 2  # Только A и C

    def test_log_training_performance(self, mock_db_manager):
        """Тест логирования производительности обучения"""
        monitor = PerformanceMonitor(mock_db_manager)

        metrics = {"mae": 5.23, "rmse": 7.89, "r2": 0.85, "mape": 8.5}

        # Просто проверяем, что метод не падает
        monitor.log_training_performance(metrics)
        # Метод pass, поэтому ничего не проверяем

    def test_performance_summary_with_date_filter(self, mock_db_manager):
        """Тест сводки производительности с фильтром по дате"""
        monitor = PerformanceMonitor(mock_db_manager)

        summary_df = pd.DataFrame(
            {"model_name": ["model1"], "training_date": [datetime.now() - timedelta(days=15)], "r2_score": [0.85]}
        )

        mock_db_manager.execute_query.return_value = summary_df

        result = monitor.get_model_performance_summary(days_back=30)

        # Проверяем, что запрос использует правильный интервал
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "INTERVAL '30 days'" in call_args

        # Проверяем, что модель с датой 15 дней назад включена
        assert not result.empty

    def test_performance_summary_excludes_old_models(self, mock_db_manager):
        """Тест исключения старых моделей из сводки"""
        monitor = PerformanceMonitor(mock_db_manager)

        summary_df = pd.DataFrame(
            {
                "model_name": ["old_model", "new_model"],
                "training_date": [datetime.now() - timedelta(days=60), datetime.now() - timedelta(days=5)],
                "r2_score": [0.75, 0.88],
            }
        )

        mock_db_manager.execute_query.return_value = summary_df

        result = monitor.get_model_performance_summary(days_back=30)

        # Обе модели могут быть возвращены из мока, но в реальном запросе
        # старая модель была бы исключена из-за WHERE условия
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "WHERE m.training_date >= CURRENT_DATE - INTERVAL '30 days'" in call_args

    def test_alert_triggered_flag(self, mock_db_manager):
        """Тест установки флага alert_triggered"""
        monitor = PerformanceMonitor(mock_db_manager)

        metrics = {"mae": 20.0, "mape": 30.0, "predictions_count": 50}

        mock_db_manager.execute_update.return_value = 1

        monitor._trigger_alert(model_id=1, metrics=metrics)

        # Проверяем, что UPDATE устанавливает alert_triggered = TRUE
        call_args = mock_db_manager.execute_update.call_args[0]
        assert "alert_triggered = TRUE" in call_args[0]

    @patch("src.monitoring.performance_monitor.logger")
    def test_warning_logging_on_threshold_exceeded(self, mock_logger, mock_db_manager, sample_predictions):
        """Тест логирования предупреждения при превышении порога"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Убеждаемся, что есть колонка 'date'
        if "date" not in sample_predictions.columns:
            sample_predictions["date"] = sample_predictions["prediction_date"]

        # Создаем фактические данные с большой ошибкой
        actual_df = pd.DataFrame(
            {
                "date": sample_predictions["date"],
                "company": sample_predictions["company"],
                "product": sample_predictions["product"],
                "actual_price": sample_predictions["predicted_price"] * 2,
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        with patch("src.monitoring.performance_monitor.MONITORING_CONFIG", {"mape_threshold": 10.0}):
            monitor.log_prediction_performance(model_id=1, predictions_df=sample_predictions)

            # Проверяем, что было залогировано предупреждение
            mock_logger.warning.assert_called()
            warning_message = mock_logger.warning.call_args[0][0]
            assert "MAPE" in warning_message

    def test_mae_calculation_accuracy(self, mock_db_manager):
        """Тест точности расчета MAE"""
        monitor = PerformanceMonitor(mock_db_manager)

        test_date = datetime.now().date()
        predictions_df = pd.DataFrame(
            {
                "company": ["A", "B", "C"],
                "product": ["P1", "P2", "P3"],
                "date": [test_date] * 3,
                "predicted_price": [100, 200, 300],
            }
        )

        actual_df = pd.DataFrame(
            {
                "date": [test_date] * 3,
                "company": ["A", "B", "C"],
                "product": ["P1", "P2", "P3"],
                "actual_price": [110, 190, 310],
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        monitor.log_prediction_performance(model_id=1, predictions_df=predictions_df)

        # Проверяем расчет MAE
        call_args = mock_db_manager.execute_update.call_args_list[0][0]
        _, params = call_args
        mae = params[1]  # MAE

        expected_mae = (10 + 10 + 10) / 3
        assert mae == pytest.approx(expected_mae, abs=0.01)

    def test_multiple_performance_logs_for_same_model(self, mock_db_manager):
        """Тест множественных логов производительности для одной модели"""
        monitor = PerformanceMonitor(mock_db_manager)

        test_date = datetime.now().date()
        actual_df = pd.DataFrame(
            {
                "date": [test_date] * 5,
                "company": ["A"] * 5,
                "product": ["P1"] * 5,
                "actual_price": [100, 110, 105, 108, 112],
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        # Логируем производительность несколько раз
        for i in range(3):
            predictions_df = pd.DataFrame(
                {
                    "company": ["A"] * 5,
                    "product": ["P1"] * 5,
                    "date": [test_date] * 5,
                    "predicted_price": [100 + i * 2] * 5,
                }
            )
            monitor.log_prediction_performance(model_id=1, predictions_df=predictions_df)

        # Должно быть 3 вызова INSERT + возможно вызовы UPDATE если превышен порог
        assert mock_db_manager.execute_update.call_count >= 3


class TestPerformanceMonitorIntegration:
    """Интеграционные тесты для PerformanceMonitor"""

    def test_full_monitoring_workflow(self, mock_db_manager, sample_predictions):
        """Тест полного workflow мониторинга"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Шаг 1: Логируем производительность
        actual_df = pd.DataFrame(
            {
                "date": sample_predictions["prediction_date"],
                "company": sample_predictions["company"],
                "product": sample_predictions["product"],
                "actual_price": sample_predictions["predicted_price"] * 0.95,
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        monitor.log_prediction_performance(model_id=1, predictions_df=sample_predictions)

        # Шаг 2: Получаем сводку производительности
        summary_df = pd.DataFrame(
            {
                "model_name": ["test_model"],
                "model_type": ["random_forest"],
                "training_date": [datetime.now()],
                "r2_score": [0.85],  # Число, а не строка
                "mae": [5.2],
                "total_predictions": [50],
                "avg_mape": [8.5],
            }
        )

        mock_db_manager.execute_query.return_value = summary_df

        summary = monitor.get_model_performance_summary()

        assert not summary.empty
        assert summary.iloc[0]["model_name"] == "test_model"
        # Сравниваем как числа, а не как строки
        assert summary.iloc[0]["r2_score"] == 0.85

    def test_monitoring_with_alert_workflow(self, mock_db_manager, sample_predictions):
        """Тест workflow с алертом"""
        monitor = PerformanceMonitor(mock_db_manager)

        # Шаг 1: Создаем плохие прогнозы
        bad_predictions = sample_predictions.copy()
        bad_predictions["predicted_price"] = bad_predictions["predicted_price"] * 2

        # Шаг 2: Фактические данные с нормальными ценами
        actual_df = pd.DataFrame(
            {
                "date": bad_predictions["prediction_date"],
                "company": bad_predictions["company"],
                "product": bad_predictions["product"],
                "actual_price": bad_predictions["predicted_price"] / 2,
            }
        )

        mock_db_manager.execute_query.return_value = actual_df
        mock_db_manager.execute_update.return_value = 1

        with patch("src.monitoring.performance_monitor.MONITORING_CONFIG", {"mape_threshold": 10.0}):
            with patch.object(monitor, "_trigger_alert") as mock_alert:
                monitor.log_prediction_performance(model_id=1, predictions_df=bad_predictions)

                # Проверяем, что алерт был вызван
                mock_alert.assert_called_once()

                # Проверяем, что в алерте переданы правильные метрики
                call_args = mock_alert.call_args[0]
                assert call_args[0] == 1
                assert call_args[1]["mape"] > 10
