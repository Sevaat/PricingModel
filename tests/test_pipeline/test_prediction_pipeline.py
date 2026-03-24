import pytest
import pandas as pd
from unittest.mock import Mock, patch, call

from src.pipeline.training_pipeline import TrainingPipeline


class TestTrainingPipeline:
    """Тесты для TrainingPipeline"""

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        pipeline = TrainingPipeline(mock_db_manager)
        assert pipeline.db_manager == mock_db_manager
        assert pipeline.data_loader is not None
        assert pipeline.feature_engineer is not None
        assert pipeline.predictor is not None

    @patch('src.pipeline.training_pipeline.TrainingPipeline._check_data_availability')
    def test_run_success(self, mock_check, mock_db_manager, sample_features, temp_csv_file):
        """Тест успешного выполнения пайплайна"""
        mock_check.return_value = 100  # Достаточно данных

        pipeline = TrainingPipeline(mock_db_manager)

        # Мокируем компоненты
        pipeline.data_loader.load_csv = Mock(return_value=100)
        pipeline.feature_engineer.create_features = Mock(return_value=sample_features)
        pipeline.predictor.train = Mock(return_value={'mae': 5, 'rmse': 7, 'r2': 0.85})

        result = pipeline.run(csv_path=temp_csv_file)

        assert result['status'] == 'success'
        assert 'metrics' in result
        assert result['metrics']['r2'] == 0.85

        # Проверяем вызовы
        pipeline.data_loader.load_csv.assert_called_once_with(temp_csv_file)
        pipeline.feature_engineer.create_features.assert_called_once()
        pipeline.predictor.train.assert_called_once()

    @patch('src.pipeline.training_pipeline.TrainingPipeline._check_data_availability')
    def test_run_insufficient_data(self, mock_check, mock_db_manager):
        """Тест с недостаточным количеством данных"""
        mock_check.return_value = 50  # Недостаточно данных

        pipeline = TrainingPipeline(mock_db_manager)

        result = pipeline.run()

        assert result['status'] == 'failed'
        # Проверяем, что reason содержит 'insufficient' (может быть 'insufficient' или 'insufficient_data')
        assert 'insufficient' in result['reason'].lower()

    def test_run_no_features(self, mock_db_manager):
        """Тест с отсутствием признаков"""
        pipeline = TrainingPipeline(mock_db_manager)

        with patch.object(pipeline, '_check_data_availability', return_value=100):
            # Мокируем create_features для возврата пустого DataFrame
            pipeline.feature_engineer.create_features = Mock(return_value=pd.DataFrame())

            result = pipeline.run()

            assert result['status'] == 'failed'
            assert result['reason'] == 'no_features'

    def test_check_data_availability(self, mock_db_manager):
        """Тест проверки доступности данных"""
        pipeline = TrainingPipeline(mock_db_manager)

        # Мокируем запрос к БД
        mock_df = pd.DataFrame({'count': [150]})
        mock_db_manager.execute_query.return_value = mock_df

        count = pipeline._check_data_availability()

        assert count == 150