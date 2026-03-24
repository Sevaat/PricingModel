import pytest
import pandas as pd
import numpy as np
import pickle
from unittest.mock import patch, MagicMock

# Импорт тестируемого модуля
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.price_predictor import PricePredictor


class TestPricePredictor:

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        predictor = PricePredictor(mock_db_manager)
        assert predictor.db_manager == mock_db_manager
        assert predictor.model is None
        assert predictor.feature_columns is None

    def test_prepare_data(self, mock_db_manager, sample_features):
        """Тест подготовки данных"""
        predictor = PricePredictor(mock_db_manager)
        X, y, feature_cols = predictor.prepare_data(sample_features)

        assert isinstance(X, np.ndarray)
        assert isinstance(y, pd.Series)
        assert len(feature_cols) > 0
        assert len(X) == len(y)

    def test_train_model(self, mock_db_manager, sample_features):
        """Тест обучения модели"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model'):
            metrics = predictor.train(sample_features, model_type='random_forest')

        assert predictor.model is not None
        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics

    def test_save_model(self, mock_db_manager, sample_features, sample_model_metrics):
        """Тест сохранения модели"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model') as mock_save:
            metrics = predictor.train(sample_features)
            mock_save.assert_called_once()

            assert 'mae' in metrics
            assert 'rmse' in metrics
            assert 'r2' in metrics

    def test_load_model(self, mock_db_manager):
        """Тест загрузки модели"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем реальную модель
        real_model = RandomForestRegressor(n_estimators=10, random_state=42)
        X = np.random.rand(100, 5)
        y = np.random.rand(100)
        real_model.fit(X, y)

        # Создаем компоненты в новом формате
        model_components = {
            'model': real_model,
            'scaler': StandardScaler(),  # Теперь импортирован
            'feature_columns': ['feature1', 'feature2'],
            'label_encoders': {}
        }

        # Сериализуем
        model_blob = pickle.dumps(model_components)

        # Создаем DataFrame с данными модели
        mock_df = pd.DataFrame({
            'model_blob': [model_blob]
        })

        # Мокируем запрос к БД
        mock_db_manager.execute_query.return_value = mock_df

        # Загружаем модель
        result = predictor.load_model(model_id=1)
        assert result == True
        assert predictor.model is not None
        assert isinstance(predictor.model, RandomForestRegressor)

    def test_predict(self, mock_db_manager, sample_features):
        """Тест прогнозирования"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model'):
            predictor.train(sample_features, model_type='random_forest')

        # Создаем копию данных для прогноза
        features_for_pred = sample_features.copy()
        if 'target_price' in features_for_pred.columns:
            features_for_pred = features_for_pred.drop('target_price', axis=1)

        # Делаем прогноз
        predictions = predictor.predict(features_for_pred)

        assert len(predictions) == len(features_for_pred)
        assert isinstance(predictions, np.ndarray)
        assert not np.isnan(predictions).any()

    def test_calculate_metrics(self, mock_db_manager):
        """Тест расчета метрик"""
        predictor = PricePredictor(mock_db_manager)

        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 1.9, 3.2, 3.8, 5.1])

        metrics = predictor._calculate_metrics(y_true, y_pred)

        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert 'mape' in metrics