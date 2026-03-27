import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.models.model_manager import ModelManager


class TestModelManager:
    """Тесты для ModelManager"""

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        manager = ModelManager(mock_db_manager)
        assert manager.db_manager == mock_db_manager

    def test_get_active_model(self, mock_db_manager):
        """Тест получения активной модели"""
        manager = ModelManager(mock_db_manager)

        # Создаем тестовые данные активной модели
        active_model = pd.DataFrame(
            {
                "id": [1],
                "model_name": ["random_forest_price_predictor"],
                "model_type": ["random_forest"],
                "model_metrics": [json.dumps({"mae": 5.23, "r2": 0.85})],
                "training_date": [datetime.now()],
            }
        )

        mock_db_manager.execute_query.return_value = active_model

        result = manager.get_active_model()

        assert result is not None
        assert result["id"] == 1
        assert result["model_name"] == "random_forest_price_predictor"
        assert result["model_type"] == "random_forest"

        # Проверяем, что запрос был выполнен
        mock_db_manager.execute_query.assert_called_once()

    def test_get_active_model_none(self, mock_db_manager):
        """Тест получения активной модели, когда нет моделей"""
        manager = ModelManager(mock_db_manager)

        # Пустой результат
        mock_db_manager.execute_query.return_value = pd.DataFrame()

        result = manager.get_active_model()

        assert result is None

    def test_get_model_history(self, mock_db_manager):
        """Тест получения истории моделей"""
        manager = ModelManager(mock_db_manager)

        # Создаем тестовые данные
        history_df = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "model_name": ["model1", "model2", "model3"],
                "model_type": ["random_forest", "gradient_boosting", "xgboost"],
                "model_metrics": [json.dumps({}) for _ in range(3)],
                "training_date": [datetime.now() - timedelta(days=i) for i in range(3)],
                "is_active": [True, False, False],
            }
        )

        mock_db_manager.execute_query.return_value = history_df

        result = manager.get_model_history(model_type="random_forest", limit=5)

        assert not result.empty
        assert len(result) == 3
        assert "model_name" in result.columns
        assert "model_type" in result.columns

        # Проверяем, что запрос содержит фильтр по типу
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "WHERE model_type = 'random_forest'" in call_args
        assert "LIMIT 5" in call_args

    def test_compare_models(self, mock_db_manager):
        """Тест сравнения моделей"""
        manager = ModelManager(mock_db_manager)

        # Создаем тестовые данные для двух моделей
        model1_data = pd.DataFrame(
            {
                "id": [1],
                "model_name": ["model_1"],
                "model_type": ["random_forest"],
                "model_metrics": [json.dumps({"mae": 5.2, "rmse": 7.8, "r2": 0.85, "mape": 8.5})],
                "training_date": [datetime.now()],
            }
        )

        model2_data = pd.DataFrame(
            {
                "id": [2],
                "model_name": ["model_2"],
                "model_type": ["gradient_boosting"],
                "model_metrics": [json.dumps({"mae": 4.9, "rmse": 7.2, "r2": 0.88, "mape": 7.8})],
                "training_date": [datetime.now()],
            }
        )

        # Мокируем execute_query для возврата разных данных
        mock_db_manager.execute_query.side_effect = [model1_data, model2_data]

        result = manager.compare_models([1, 2])

        assert not result.empty
        assert len(result) == 2
        assert "model_id" in result.columns
        assert "mae" in result.columns
        assert "r2" in result.columns

        # Проверяем значения
        assert result.iloc[0]["model_id"] == 1
        assert result.iloc[1]["model_id"] == 2
        assert result.iloc[0]["r2"] == 0.85
        assert result.iloc[1]["r2"] == 0.88

    def test_activate_model(self, mock_db_manager):
        """Тест активации модели"""
        manager = ModelManager(mock_db_manager)

        # Мокируем execute_update
        mock_db_manager.execute_update.return_value = 1

        result = manager.activate_model(model_id=5)

        assert result is True

        # Проверяем, что были выполнены два UPDATE запроса
        assert mock_db_manager.execute_update.call_count == 2

        # Первый запрос - деактивация всех моделей
        first_call = mock_db_manager.execute_update.call_args_list[0]
        assert "UPDATE models SET is_active = FALSE" in first_call[0][0]

        # Второй запрос - активация выбранной модели
        second_call = mock_db_manager.execute_update.call_args_list[1]
        assert "UPDATE models SET is_active = TRUE" in second_call[0][0]
        assert second_call[0][1][0] == 5

    def test_activate_model_failure(self, mock_db_manager):
        """Тест активации модели при ошибке"""
        manager = ModelManager(mock_db_manager)

        # Мокируем ошибку
        mock_db_manager.execute_update.side_effect = Exception("Database error")

        result = manager.activate_model(model_id=5)

        assert result is False

    def test_archive_model(self, mock_db_manager):
        """Тест архивирования модели"""
        manager = ModelManager(mock_db_manager)

        mock_db_manager.execute_update.return_value = 1

        result = manager.archive_model(model_id=3)

        assert result is True

        # Проверяем запрос
        call_args = mock_db_manager.execute_update.call_args
        assert "UPDATE models SET is_active = FALSE" in call_args[0][0]
        assert call_args[0][1][0] == 3

    def test_get_model_performance_trend(self, mock_db_manager):
        """Тест получения тренда производительности"""
        manager = ModelManager(mock_db_manager)

        # Создаем тестовые данные
        trend_df = pd.DataFrame(
            {
                "check_date": pd.date_range(start="2024-01-01", periods=10, freq="D"),
                "mae": np.random.uniform(4, 6, 10),
                "rmse": np.random.uniform(6, 8, 10),
                "r2_score": np.random.uniform(0.8, 0.9, 10),
                "mape": np.random.uniform(7, 9, 10),
                "predictions_count": np.random.randint(10, 50, 10),
            }
        )

        mock_db_manager.execute_query.return_value = trend_df

        result = manager.get_model_performance_trend(model_id=1, days_back=30)

        assert not result.empty
        assert len(result) == 10
        assert "check_date" in result.columns
        assert "mae" in result.columns
        assert "r2_score" in result.columns

        # Проверяем, что запрос содержит фильтр по model_id
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "WHERE model_id = 1" in call_args
        assert "INTERVAL '30 days'" in call_args

    def test_get_best_model_by_metric(self, mock_db_manager):
        """Тест получения лучшей модели по метрике"""
        manager = ModelManager(mock_db_manager)

        # Создаем тестовые данные
        best_model = pd.DataFrame(
            {
                "id": [3],
                "model_name": ["best_model"],
                "model_type": ["xgboost"],
                "model_metrics": [json.dumps({"mae": 4.5, "rmse": 6.8, "r2": 0.92, "mape": 7.2})],
                "training_date": [datetime.now()],
            }
        )

        mock_db_manager.execute_query.return_value = best_model

        result = manager.get_best_model_by_metric(metric="r2")

        assert result is not None
        assert result["id"] == 3
        assert result["model_name"] == "best_model"
        assert result["model_type"] == "xgboost"

        # Проверяем, что запрос сортирует по r2
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "ORDER BY (model_metrics->>'r2')::float DESC" in call_args

    def test_get_best_model_no_models(self, mock_db_manager):
        """Тест получения лучшей модели, когда нет моделей"""
        manager = ModelManager(mock_db_manager)

        mock_db_manager.execute_query.return_value = pd.DataFrame()

        result = manager.get_best_model_by_metric()

        assert result is None

    def test_delete_old_models(self, mock_db_manager):
        """Тест удаления старых моделей"""
        manager = ModelManager(mock_db_manager)

        # Создаем тестовые данные с ID удаленных моделей
        deleted_ids = pd.DataFrame({"id": [1, 2, 3]})
        mock_db_manager.execute_query.return_value = deleted_ids

        deleted_count = manager.delete_old_models(days_old=180)

        assert deleted_count == 3

        # Проверяем запрос
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "DELETE FROM models" in call_args
        assert "is_active = FALSE" in call_args
        assert "INTERVAL '180 days'" in call_args

    def test_delete_old_models_none(self, mock_db_manager):
        """Тест удаления старых моделей, когда нет подходящих"""
        manager = ModelManager(mock_db_manager)

        mock_db_manager.execute_query.return_value = pd.DataFrame()

        deleted_count = manager.delete_old_models()

        assert deleted_count == 0

    def test_model_activation_workflow(self, mock_db_manager):
        """Тест полного workflow активации модели"""
        manager = ModelManager(mock_db_manager)

        # Шаг 1: Активация модели
        mock_db_manager.execute_update.side_effect = [1, 1]  # Два успешных обновления
        activation_result = manager.activate_model(model_id=5)
        assert activation_result is True

        # Проверяем, что execute_update был вызван дважды
        assert mock_db_manager.execute_update.call_count == 2

        # Проверяем первый вызов (деактивация всех моделей)
        first_call_args = mock_db_manager.execute_update.call_args_list[0]
        assert first_call_args[0][0] == "UPDATE models SET is_active = FALSE"

        # Проверяем второй вызов (активация выбранной модели)
        second_call_args = mock_db_manager.execute_update.call_args_list[1]
        assert second_call_args[0][0] == "UPDATE models SET is_active = TRUE WHERE id = %s"
        assert second_call_args[0][1] == (5,)

        # Шаг 2: Настраиваем мок для execute_query, чтобы он возвращал DataFrame
        active_model_df = pd.DataFrame(
            {
                "id": [5],
                "model_name": ["test_model"],
                "model_type": ["random_forest"],
                "model_metrics": [json.dumps({"r2": 0.85, "mae": 10.5, "rmse": 15.2})],
                "training_date": [datetime.now()],
            }
        )
        mock_db_manager.execute_query.return_value = active_model_df

        # Получаем активную модель
        result = manager.get_active_model()
        assert result is not None
        assert isinstance(result, dict)  # Метод возвращает словарь
        assert result["id"] == 5
        assert result["model_name"] == "test_model"
        assert result["model_type"] == "random_forest"

        # Проверяем метрики
        metrics = result["model_metrics"]
        assert isinstance(metrics, dict)
        assert metrics["r2"] == 0.85
        assert metrics["mae"] == 10.5
        assert metrics["rmse"] == 15.2

    def test_compare_models_with_different_metrics(self, mock_db_manager):
        """Тест сравнения моделей с разными метриками"""
        manager = ModelManager(mock_db_manager)

        # Модель с высоким R2
        model_high_r2 = pd.DataFrame(
            {
                "id": [1],
                "model_name": ["high_r2_model"],
                "model_type": ["xgboost"],
                "model_metrics": [json.dumps({"mae": 4.2, "rmse": 6.5, "r2": 0.91, "mape": 7.1})],
                "training_date": [datetime.now()],
            }
        )

        # Модель с низким R2
        model_low_r2 = pd.DataFrame(
            {
                "id": [2],
                "model_name": ["low_r2_model"],
                "model_type": ["linear_regression"],
                "model_metrics": [json.dumps({"mae": 8.5, "rmse": 12.3, "r2": 0.65, "mape": 14.2})],
                "training_date": [datetime.now()],
            }
        )

        mock_db_manager.execute_query.side_effect = [model_high_r2, model_low_r2]

        result = manager.compare_models([1, 2])

        assert len(result) == 2
        assert result.iloc[0]["r2"] == 0.91
        assert result.iloc[1]["r2"] == 0.65
        assert result.iloc[0]["mae"] < result.iloc[1]["mae"]

    def test_get_model_history_with_filters(self, mock_db_manager):
        """Тест получения истории моделей с фильтрами"""
        manager = ModelManager(mock_db_manager)

        history_df = pd.DataFrame(
            {
                "id": [1, 2],
                "model_name": ["model_1", "model_2"],
                "model_type": ["random_forest", "gradient_boosting"],
                "model_metrics": [json.dumps({}), json.dumps({})],
                "training_date": [datetime.now(), datetime.now() - timedelta(days=1)],
                "is_active": [True, False],
            }
        )

        mock_db_manager.execute_query.return_value = history_df

        # Тест с фильтром по типу
        result = manager.get_model_history(model_type="random_forest")
        assert not result.empty

        # Тест с лимитом
        result = manager.get_model_history(limit=1)
        assert len(result) == 2  # Так как мок возвращает 2 записи

        # Проверяем, что запрос содержит правильные условия
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "ORDER BY training_date DESC" in call_args
