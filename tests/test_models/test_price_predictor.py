import pytest
import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import logging

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.price_predictor import PricePredictor

logger = logging.getLogger(__name__)


class TestPricePredictor:

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        predictor = PricePredictor(mock_db_manager)
        assert predictor.db_manager == mock_db_manager
        assert predictor.model is None
        assert predictor.feature_columns is None
        assert isinstance(predictor.scaler, StandardScaler)
        assert predictor.label_encoders == {}

    def test_prepare_data_with_categorical(self, mock_db_manager, small_sample_features):
        """Тест подготовки данных с категориальными признаками"""
        predictor = PricePredictor(mock_db_manager)
        X, y, feature_cols = predictor.prepare_data(small_sample_features, for_prediction=False)

        assert isinstance(X, np.ndarray)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)
        assert len(X) == len(small_sample_features)
        assert 'company_encoded' in feature_cols or 'company' not in feature_cols
        assert 'product_encoded' in feature_cols or 'product' not in feature_cols

    def test_prepare_data_without_categorical(self, mock_db_manager):
        """Тест подготовки данных без категориальных признаков"""
        df = pd.DataFrame({
            'avg_price': [100, 101, 102],
            'target_price': [101, 102, 103]
        })

        predictor = PricePredictor(mock_db_manager)
        X, y, feature_cols = predictor.prepare_data(df, for_prediction=False)

        assert len(X) == 3
        assert len(y) == 3
        assert 'avg_price' in feature_cols

    def test_prepare_data_for_prediction(self, mock_db_manager, small_sample_features):
        """Тест подготовки данных для прогнозирования"""
        predictor = PricePredictor(mock_db_manager)

        # Сначала обучаем модель
        with patch.object(predictor, '_save_model'):
            predictor.train(small_sample_features)

        # Подготавливаем данные для прогноза
        features_for_pred = small_sample_features.copy()
        if 'target_price' in features_for_pred.columns:
            features_for_pred = features_for_pred.drop('target_price', axis=1)

        X, y, feature_cols = predictor.prepare_data(features_for_pred, for_prediction=True)

        assert isinstance(X, np.ndarray)
        assert y is None
        assert len(X) == len(features_for_pred)
        assert len(feature_cols) == len(predictor.feature_columns)

    def test_create_model(self, mock_db_manager):
        """Тест создания модели"""
        predictor = PricePredictor(mock_db_manager)

        # Random Forest
        model_rf = predictor._create_model('random_forest')
        assert model_rf is not None
        assert hasattr(model_rf, 'fit')

        # Gradient Boosting
        model_gb = predictor._create_model('gradient_boosting')
        assert model_gb is not None

        # XGBoost
        model_xgb = predictor._create_model('xgboost')
        assert model_xgb is not None

        # LightGBM
        model_lgb = predictor._create_model('lightgbm')
        assert model_lgb is not None

        # Unknown model
        with pytest.raises(ValueError, match="Unknown model type"):
            predictor._create_model('unknown_model')

    def test_calculate_metrics_perfect_predictions(self, mock_db_manager):
        """Тест расчета метрик с идеальными предсказаниями"""
        predictor = PricePredictor(mock_db_manager)

        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([100, 200, 300, 400, 500])

        metrics = predictor._calculate_metrics(y_true, y_pred)

        assert metrics['mae'] == 0
        assert metrics['rmse'] == 0
        assert metrics['r2'] == 1.0
        assert metrics['mape'] == 0

    def test_calculate_metrics_with_errors(self, mock_db_manager):
        """Тест расчета метрик с ошибками"""
        predictor = PricePredictor(mock_db_manager)

        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 310])

        metrics = predictor._calculate_metrics(y_true, y_pred)

        assert metrics['mae'] == pytest.approx(10, 0.1)
        assert metrics['rmse'] == pytest.approx(10.954, 0.1)
        assert metrics['r2'] < 1.0
        # MAPE = (|110-100|/100 + |190-200|/200 + |310-300|/300) / 3 * 100 = 6.11%
        assert metrics['mape'] == pytest.approx(6.11, 0.1)

    def test_train_model_with_random_forest(self, mock_db_manager, small_sample_features):
        """Тест обучения модели Random Forest"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model') as mock_save:
            metrics = predictor.train(small_sample_features, model_type='random_forest')

            assert predictor.model is not None
            assert 'mae' in metrics
            assert 'rmse' in metrics
            assert 'r2' in metrics
            assert 'mape' in metrics
            assert 'feature_importance' in metrics
            mock_save.assert_called_once()

    def test_train_model_with_gradient_boosting(self, mock_db_manager, small_sample_features):
        """Тест обучения модели Gradient Boosting"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model'):
            metrics = predictor.train(small_sample_features, model_type='gradient_boosting')

            assert predictor.model is not None
            assert 'mae' in metrics
            assert 'r2' in metrics

    def test_train_model_with_minimal_data(self, mock_db_manager):
        """Тест обучения модели с минимальным количеством данных"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем минимальные данные (нужно минимум 2 строки для train/test split)
        minimal_df = pd.DataFrame({
            'date': [datetime.now(), datetime.now() - timedelta(days=1)],
            'company': ['A', 'A'],
            'product': ['P', 'P'],
            'avg_price': [100, 102],
            'avg_price_7d': [100, 102],
            'avg_price_30d': [100, 102],
            'price_volatility': [5, 5],
            'sales_momentum': [0.1, 0.1],
            'total_sales': [100, 105],
            'avg_add_cost': [50, 50],
            'price_to_cost_ratio': [2, 2.04],
            'day_of_week': [1, 2],
            'month': [1, 1],
            'quarter': [1, 1],
            'target_price': [102, 104]
        })

        with patch.object(predictor, '_save_model') as mock_save:
            metrics = predictor.train(minimal_df)
            assert metrics is not None
            assert 'mae' in metrics
            mock_save.assert_called_once()

    def test_save_model_with_full_data(self, mock_db_manager, small_sample_features):
        """Тест сохранения модели со всеми компонентами"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model') as mock_save:
            predictor.train(small_sample_features)
            mock_save.assert_called_once()

    def test_load_model_by_id(self, mock_db_manager):
        """Тест загрузки модели по ID"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем реальную модель
        real_model = RandomForestRegressor(n_estimators=10, random_state=42)
        X = np.random.randn(10, 5)
        y = np.random.randn(10)
        real_model.fit(X, y)

        # Сериализуем с помощью pickle
        model_blob = pickle.dumps(real_model)

        # Создаем DataFrame с данными модели
        mock_df = pd.DataFrame({
            'model_blob': [model_blob]
        })
        mock_db_manager.execute_query.return_value = mock_df

        # Загружаем модель
        result = predictor.load_model(model_id=1)

        assert result is True
        assert predictor.model is not None
        assert hasattr(predictor.model, 'predict')

    def test_load_model_active(self, mock_db_manager):
        """Тест загрузки активной модели"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем реальную модель
        real_model = RandomForestRegressor(n_estimators=10, random_state=42)
        X = np.random.randn(10, 5)
        y = np.random.randn(10)
        real_model.fit(X, y)

        # Сериализуем с помощью pickle
        model_blob = pickle.dumps(real_model)

        # Создаем DataFrame с данными модели
        mock_df = pd.DataFrame({
            'model_blob': [model_blob]
        })
        mock_db_manager.execute_query.return_value = mock_df

        # Загружаем активную модель (без ID)
        result = predictor.load_model()

        assert result is True
        assert predictor.model is not None

    def test_load_model_no_model(self, mock_db_manager):
        """Тест загрузки модели когда нет модели"""
        predictor = PricePredictor(mock_db_manager)

        mock_db_manager.execute_query.return_value = pd.DataFrame()

        result = predictor.load_model(model_id=999)

        assert result is False
        assert predictor.model is None

    def test_predict_after_training(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования после обучения"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model'):
            predictor.train(small_sample_features)

        # Создаем копию данных для прогноза (без target_price)
        features_for_pred = small_sample_features.copy()
        if 'target_price' in features_for_pred.columns:
            features_for_pred = features_for_pred.drop('target_price', axis=1)

        predictions = predictor.predict(features_for_pred)

        assert len(predictions) == len(features_for_pred)
        assert isinstance(predictions, np.ndarray)
        assert not np.isnan(predictions).any()
        assert all(predictions > 0)  # Цены должны быть положительными

    def test_predict_without_training(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования без обученной модели (должна загрузиться)"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем и обучаем реальную модель
        X_train = small_sample_features[['avg_price', 'total_sales']].values[:100]
        y_train = small_sample_features['target_price'].values[:100]

        real_model = RandomForestRegressor(n_estimators=10, random_state=42)
        real_model.fit(X_train, y_train)

        # Сериализуем модель
        model_blob = pickle.dumps(real_model)
        mock_df = pd.DataFrame({'model_blob': [model_blob]})
        mock_db_manager.execute_query.return_value = mock_df

        # Обучаем scaler
        predictor.scaler.fit(X_train)
        predictor.feature_columns = ['avg_price', 'total_sales']

        # Создаем данные для прогноза
        features_for_pred = small_sample_features[['avg_price', 'total_sales']].head(50)

        predictions = predictor.predict(features_for_pred)

        assert len(predictions) == 50
        assert isinstance(predictions, np.ndarray)
        assert not np.isnan(predictions).any()

    def test_feature_importance_extraction(self, mock_db_manager, small_sample_features):
        """Тест извлечения важности признаков"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model'):
            metrics = predictor.train(small_sample_features)

        assert 'feature_importance' in metrics
        assert isinstance(metrics['feature_importance'], dict)
        assert len(metrics['feature_importance']) > 0

        # Проверяем, что важности признаков - это числа
        for importance in metrics['feature_importance'].values():
            assert isinstance(importance, float)

    def test_scaler_persistence(self, mock_db_manager, small_sample_features):
        """Тест сохранения и восстановления scaler"""
        predictor = PricePredictor(mock_db_manager)

        # Обучаем модель
        with patch.object(predictor, '_save_model'):
            predictor.train(small_sample_features)

        # Сохраняем параметры scaler
        scaler_mean = predictor.scaler.mean_.copy()
        scaler_scale = predictor.scaler.scale_.copy()
        feature_columns = predictor.feature_columns.copy()

        # Создаем новый предиктор
        new_predictor = PricePredictor(mock_db_manager)

        # Восстанавливаем scaler
        new_predictor.scaler.mean_ = scaler_mean
        new_predictor.scaler.scale_ = scaler_scale
        new_predictor.feature_columns = feature_columns

        # Также нужно восстановить энкодеры, если они есть
        if 'company' in predictor.label_encoders:
            new_predictor.label_encoders['company'] = predictor.label_encoders['company']
        if 'product' in predictor.label_encoders:
            new_predictor.label_encoders['product'] = predictor.label_encoders['product']

        # Подготавливаем данные для предсказания
        features_for_pred = small_sample_features.head(50)
        if 'target_price' in features_for_pred.columns:
            features_for_pred = features_for_pred.drop('target_price', axis=1)

        X, _, _ = new_predictor.prepare_data(features_for_pred, for_prediction=True)
        assert X is not None
        assert X.shape[1] == len(feature_columns)

    def test_label_encoder_persistence(self, mock_db_manager, small_sample_features):
        """Тест сохранения и восстановления label encoder"""
        predictor = PricePredictor(mock_db_manager)

        # Обучаем модель
        with patch.object(predictor, '_save_model'):
            predictor.train(small_sample_features)

        # Сохраняем энкодеры и scaler
        company_encoder = predictor.label_encoders.get('company')
        product_encoder = predictor.label_encoders.get('product')

        # Создаем новый предиктор
        new_predictor = PricePredictor(mock_db_manager)
        if company_encoder:
            new_predictor.label_encoders['company'] = company_encoder
        if product_encoder:
            new_predictor.label_encoders['product'] = product_encoder

        # Важно: также нужно восстановить scaler и feature_columns
        new_predictor.scaler.mean_ = predictor.scaler.mean_.copy()
        new_predictor.scaler.scale_ = predictor.scaler.scale_.copy()
        new_predictor.feature_columns = predictor.feature_columns.copy()

        # Подготавливаем данные
        features_for_pred = small_sample_features.head(50)
        if 'target_price' in features_for_pred.columns:
            features_for_pred = features_for_pred.drop('target_price', axis=1)

        # Теперь должно работать
        X, _, _ = new_predictor.prepare_data(features_for_pred, for_prediction=True)
        assert X is not None
        assert X.shape[1] == len(predictor.feature_columns)

    def test_train_model_with_invalid_data(self, mock_db_manager):
        """Тест обучения модели с некорректными данными"""
        predictor = PricePredictor(mock_db_manager)

        # DataFrame без target_price
        invalid_df = pd.DataFrame({
            'avg_price': [100, 101, 102],
            'company': ['A', 'B', 'C']
        })

        with pytest.raises(ValueError, match="Для обучения необходима колонка target_price"):
            predictor.train(invalid_df)

    def test_model_performance_consistency(self, mock_db_manager, small_sample_features):
        """Тест консистентности производительности модели"""
        predictor = PricePredictor(mock_db_manager)

        with patch.object(predictor, '_save_model'):
            metrics1 = predictor.train(small_sample_features, model_type='random_forest')
            metrics2 = predictor.train(small_sample_features, model_type='random_forest')

        # Метрики должны быть близкими
        assert abs(metrics1['r2'] - metrics2['r2']) < 0.1
        assert abs(metrics1['mae'] - metrics2['mae']) < 2.0

    def test_save_model_with_components(self, mock_db_manager, small_sample_features):
        """Тест сохранения всех компонентов модели"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем мок для get_connection
        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        # Первый вызов - INSERT, возвращает ID
        mock_cursor.fetchone.return_value = (1,)
        mock_conn.cursor.return_value.__enter__.return_value = mock_cursor
        mock_db_manager.get_connection.return_value.__enter__.return_value = mock_conn

        # Добавляем тестовые энкодеры
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        le.fit(['A', 'B', 'C'])
        predictor.label_encoders['company'] = le
        predictor.scaler.mean_ = np.array([1.0, 2.0, 3.0])
        predictor.scaler.scale_ = np.array([0.5, 0.5, 0.5])
        predictor.feature_columns = ['col1', 'col2', 'col3']
        predictor.model = RandomForestRegressor(n_estimators=10)

        # Вызываем _save_model
        predictor._save_model(
            'random_forest',
            {'mae': 5.0, 'r2': 0.85},
            datetime.now()
        )

        # Проверяем, что execute был вызван дважды (INSERT и UPDATE)
        assert mock_cursor.execute.call_count == 2

        # Проверяем первый вызов (INSERT)
        first_call_args = mock_cursor.execute.call_args_list[0][0][0]
        assert "INSERT INTO models" in first_call_args

        # Проверяем второй вызов (UPDATE)
        second_call_args = mock_cursor.execute.call_args_list[1][0][0]
        assert "UPDATE models SET is_active = FALSE" in second_call_args

    def test_save_model_serialization_error(self, mock_db_manager):
        """Тест ошибки сериализации модели"""
        predictor = PricePredictor(mock_db_manager)

        # Создаем объект, который нельзя сериализовать
        class UnserializableModel:
            pass

        predictor.model = UnserializableModel()

        # Должна быть ошибка при сохранении
        with pytest.raises(Exception):
            predictor._save_model(
                'random_forest',
                {'mae': 5.0},
                datetime.now()
            )

    def test_predict_with_missing_columns(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с отсутствующими колонками"""
        from sklearn.preprocessing import StandardScaler

        predictor = PricePredictor(mock_db_manager)

        # Сохраняем feature_columns
        predictor.feature_columns = ['avg_price', 'total_sales']

        # Мокируем загрузку модели
        mock_model = RandomForestRegressor(n_estimators=10, random_state=42)
        X_train = small_sample_features[['avg_price', 'total_sales']].values[:100]
        y_train = small_sample_features['target_price'].values[:100]
        mock_model.fit(X_train, y_train)

        # Обучаем scaler
        scaler = StandardScaler()
        scaler.fit(X_train)

        # Создаем компоненты модели в новом формате
        model_components = {
            'model': mock_model,
            'scaler': scaler,  # Используем обученный scaler
            'feature_columns': ['avg_price', 'total_sales'],
            'label_encoders': {}
        }

        model_blob = pickle.dumps(model_components)
        mock_df = pd.DataFrame({'model_blob': [model_blob]})
        mock_db_manager.execute_query.return_value = mock_df

        # Загружаем модель
        predictor.load_model()

        # Удаляем важную колонку
        features_for_pred = small_sample_features.copy()
        if 'target_price' in features_for_pred.columns:
            features_for_pred = features_for_pred.drop('target_price', axis=1)
        features_for_pred = features_for_pred.drop('avg_price', axis=1)

        # Теперь модель должна добавить недостающие колонки со значением 0
        # и выполнить прогноз без ошибки
        try:
            predictions = predictor.predict(features_for_pred)
            assert len(predictions) == len(features_for_pred)
            print(f"Прогноз выполнен успешно, получено {len(predictions)} предсказаний")
        except Exception as e:
            pytest.fail(f"Прогноз не должен падать с ошибкой: {e}")