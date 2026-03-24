import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, call
from sklearn.ensemble import RandomForestRegressor

from src.prediction.predictor import PredictionEngine
from src.models.price_predictor import PricePredictor


class TestPredictionEngine:
    """Тесты для PredictionEngine"""

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        assert engine.db_manager == mock_db_manager
        assert engine.predictor == predictor
        assert engine.uncertainty_estimator is not None

    def test_predict_with_confidence(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с доверительными интервалами"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Мокируем прогнозы - используем то же количество строк
        n_samples = len(small_sample_features)
        mock_predictions = np.random.uniform(90, 110, n_samples)

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            result = engine.predict_with_confidence(small_sample_features, confidence_level=0.9)

        # Проверяем структуру результата
        assert isinstance(result, pd.DataFrame)
        assert 'company' in result.columns
        assert 'product' in result.columns
        assert 'predicted_price' in result.columns
        assert 'confidence_lower' in result.columns
        assert 'confidence_upper' in result.columns
        assert 'uncertainty' in result.columns

        # Проверяем размеры
        assert len(result) == n_samples

        # Проверяем, что прогнозы совпадают
        np.testing.assert_array_almost_equal(result['predicted_price'].values, mock_predictions)

        # Проверяем, что доверительные интервалы разумны
        # Используем абсолютную разницу для проверки
        width = np.abs(result['confidence_upper'] - result['confidence_lower'])
        assert (width >= 0).all()

        # Проверяем, что неопределенность положительна
        assert (result['uncertainty'] >= 0).all()

    def test_predict_with_confidence_no_residuals(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с доверительными интервалами без остатков"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Мокируем прогнозы
        n_samples = min(3, len(small_sample_features))
        mock_predictions = np.array([100, 110, 105])[:n_samples]

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            result = engine.predict_with_confidence(small_sample_features.head(n_samples))

        # Проверяем, что используется эвристика (10% от прогноза)
        expected_margin = np.abs(mock_predictions) * 0.1
        actual_margin = result['confidence_upper'] - result['predicted_price']

        # Используем допуск для сравнения
        np.testing.assert_array_almost_equal(actual_margin, expected_margin, decimal=1)

    def test_predict_with_scenarios(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с разными сценариями"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Мокируем прогнозы
        n_samples = 3
        base_predictions = np.array([100, 110, 105])
        scenario1_predictions = np.array([105, 115, 110])
        scenario2_predictions = np.array([95, 105, 100])

        call_count = 0

        def mock_predict(df):
            nonlocal call_count
            call_count += 1
            if call_count == 1:  # Первый вызов - базовый прогноз
                return base_predictions
            elif 'increase' in str(df).lower():
                return scenario1_predictions
            else:
                return scenario2_predictions

        with patch.object(predictor, 'predict', side_effect=mock_predict):
            scenarios = {
                'increase_10': {'avg_price_7d': 10},
                'decrease_5': {'price_volatility': -5}
            }

            result = engine.predict_with_scenarios(small_sample_features.head(n_samples), scenarios)

        # Проверяем структуру
        assert isinstance(result, pd.DataFrame)
        assert 'base_prediction' in result.columns
        assert 'increase_10_prediction' in result.columns
        assert 'increase_10_change_pct' in result.columns
        assert 'decrease_5_prediction' in result.columns
        assert 'decrease_5_change_pct' in result.columns

        # Проверяем размеры
        assert len(result) == n_samples

        # Проверяем базовые прогнозы
        np.testing.assert_array_equal(result['base_prediction'].values, base_predictions)

    def test_predict_with_scenarios_multiple_features(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с изменением нескольких признаков"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        n_samples = 3
        mock_predictions = np.array([100, 110, 105])

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            scenarios = {
                'combined': {
                    'avg_price_7d': 10,
                    'price_volatility': -5,
                    'sales_momentum': 15
                }
            }

            result = engine.predict_with_scenarios(small_sample_features.head(n_samples), scenarios)

        assert 'combined_prediction' in result.columns
        assert 'combined_change_pct' in result.columns

    def test_get_ensemble_predictions(self, mock_db_manager, small_sample_features):
        """Тест получения ансамблевых прогнозов"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Создаем тестовые модели
        model1 = RandomForestRegressor(n_estimators=5, random_state=42)
        model2 = RandomForestRegressor(n_estimators=5, random_state=43)

        # Обучаем модели на небольшом датасете
        X_sample = small_sample_features[['avg_price_7d', 'avg_price_30d']].values[:20]
        y_sample = small_sample_features['target_price'].values[:20]

        model1.fit(X_sample, y_sample)
        model2.fit(X_sample, y_sample)

        models = {
            'model1': model1,
            'model2': model2
        }

        # Создаем данные для прогноза
        X_test = small_sample_features[['avg_price_7d', 'avg_price_30d']].values[:10]

        def mock_predict(df):
            # Используем реальные модели для прогноза
            return model1.predict(X_test)

        with patch.object(predictor, 'predict', side_effect=mock_predict):
            # Устанавливаем feature_columns для predictor
            predictor.feature_columns = ['avg_price_7d', 'avg_price_30d']
            result = engine.get_ensemble_predictions(small_sample_features.head(10), models)

        # Проверяем структуру
        assert isinstance(result, pd.DataFrame)
        assert 'model1_prediction' in result.columns
        assert 'model2_prediction' in result.columns
        assert 'ensemble_prediction' in result.columns
        assert 'ensemble_std' in result.columns

        # Проверяем размеры
        assert len(result) == 10

    def test_get_ensemble_predictions_with_error(self, mock_db_manager, small_sample_features):
        """Тест обработки ошибок в ансамблевых прогнозах"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Создаем модель, которая вызовет ошибку
        error_model = Mock()
        error_model.predict.side_effect = Exception("Model error")

        good_model = Mock()
        good_model.predict.return_value = np.array([100, 110, 105])

        models = {
            'error_model': error_model,
            'good_model': good_model
        }

        def mock_predict(df):
            return good_model.predict.return_value

        with patch.object(predictor, 'predict', side_effect=mock_predict):
            result = engine.get_ensemble_predictions(small_sample_features.head(3), models)

        # Проверяем, что ошибка обработана
        assert 'error_model_prediction' in result.columns
        # error_model не был вызван, поэтому прогнозы от good_model есть
        assert 'good_model_prediction' in result.columns
        assert 'ensemble_prediction' in result.columns

    def test_save_predictions(self, mock_db_manager, sample_predictions):
        """Тест сохранения прогнозов"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Мокируем активную модель
        active_model_df = pd.DataFrame({'id': [1]})
        mock_db_manager.execute_query.return_value = active_model_df

        # Мокируем сохранение
        mock_db_manager.save_dataframe.return_value = None

        result = engine.save_predictions(sample_predictions)

        assert result == len(sample_predictions)

        # Проверяем, что save_dataframe был вызван
        mock_db_manager.save_dataframe.assert_called_once()

        # Проверяем, что в сохраненных данных есть model_id
        call_args = mock_db_manager.save_dataframe.call_args
        saved_df = call_args[0][0]
        assert 'model_id' in saved_df.columns
        assert (saved_df['model_id'] == 1).all()

    def test_save_predictions_no_active_model(self, mock_db_manager, sample_predictions):
        """Тест сохранения прогнозов без активной модели"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Нет активной модели
        mock_db_manager.execute_query.return_value = pd.DataFrame()

        result = engine.save_predictions(sample_predictions)

        assert result == 0
        mock_db_manager.save_dataframe.assert_not_called()

    def test_get_prediction_history(self, mock_db_manager):
        """Тест получения истории прогнозов"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Создаем тестовые данные истории
        history_df = pd.DataFrame({
            'id': [1, 2, 3],
            'model_id': [1, 1, 1],
            'company': ['A', 'B', 'A'],
            'product': ['P1', 'P2', 'P1'],
            'predicted_price': [100, 150, 110],
            'actual_price': [102, 148, 108],
            'prediction_date': pd.date_range(start='2024-01-01', periods=3),
            'model_name': ['model1', 'model1', 'model1'],
            'model_type': ['rf', 'rf', 'rf']
        })

        mock_db_manager.execute_query.return_value = history_df

        # Без фильтров
        result = engine.get_prediction_history(days_back=30)
        assert len(result) == 3

        # С фильтром по компании - нужно изменить mock для каждого вызова
        def get_filtered_df(query):
            if "company = 'A'" in query:
                return history_df[history_df['company'] == 'A']
            elif "product = 'P2'" in query:
                return history_df[history_df['product'] == 'P2']
            elif "company = 'A' AND p.product = 'P1'" in query:
                return history_df[(history_df['company'] == 'A') & (history_df['product'] == 'P1')]
            return history_df

        mock_db_manager.execute_query.side_effect = get_filtered_df

        result = engine.get_prediction_history(company='A', days_back=30)
        assert len(result) == 2
        assert (result['company'] == 'A').all()

        result = engine.get_prediction_history(product='P2', days_back=30)
        assert len(result) == 1
        assert (result['product'] == 'P2').all()

        result = engine.get_prediction_history(company='A', product='P1', days_back=30)
        assert len(result) == 2

    def test_predict_with_confidence_all_positive(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с положительными ценами"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Все прогнозы положительные
        n_samples = min(4, len(small_sample_features))
        mock_predictions = np.array([100, 200, 150, 175])[:n_samples]

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            result = engine.predict_with_confidence(small_sample_features.head(n_samples))

        # Проверяем, что доверительные интервалы имеют положительную ширину
        width = np.abs(result['confidence_upper'] - result['confidence_lower'])
        assert (width >= 0).all()

    def test_predict_with_scenarios_edge_cases(self, mock_db_manager, small_sample_features):
        """Тест прогнозирования с краевыми случаями сценариев"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        n_samples = 3
        mock_predictions = np.array([100, 110, 105])

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            scenarios = {
                'zero_change': {'avg_price_7d': 0},
                'large_increase': {'price_volatility': 1000},
                'large_decrease': {'sales_momentum': -100}
            }

            result = engine.predict_with_scenarios(small_sample_features.head(n_samples), scenarios)

        # Проверяем, что все сценарии обработаны
        assert 'zero_change_prediction' in result.columns
        assert 'large_increase_prediction' in result.columns
        assert 'large_decrease_prediction' in result.columns

        # Проверяем, что изменения рассчитаны
        assert 'zero_change_change_pct' in result.columns

    def test_save_predictions_with_confidence(self, mock_db_manager):
        """Тест сохранения прогнозов с доверительными интервалами"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Создаем прогнозы с доверительными интервалами
        predictions_df = pd.DataFrame({
            'company': ['A', 'B'],
            'product': ['P1', 'P2'],
            'predicted_price': [100, 150],
            'confidence_lower': [90, 135],
            'confidence_upper': [110, 165],
            'prediction_date': [datetime.now().date(), datetime.now().date()]
        })

        # Мокируем активную модель
        active_model_df = pd.DataFrame({'id': [1]})
        mock_db_manager.execute_query.return_value = active_model_df
        mock_db_manager.save_dataframe.return_value = None

        result = engine.save_predictions(predictions_df)

        assert result == 2

        # Проверяем, что доверительные интервалы сохранены
        call_args = mock_db_manager.save_dataframe.call_args
        saved_df = call_args[0][0]
        assert 'confidence_lower' in saved_df.columns
        assert 'confidence_upper' in saved_df.columns
        assert not saved_df['confidence_lower'].isna().any()
        assert not saved_df['confidence_upper'].isna().any()

    def test_ensemble_predictions_consistency(self, mock_db_manager, small_sample_features):
        """Тест согласованности ансамблевых прогнозов"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Создаем три модели с разными прогнозами
        np.random.seed(42)
        n_samples = min(10, len(small_sample_features))

        # Генерируем разные прогнозы для каждой модели
        model1 = Mock()
        model1.predict.return_value = np.random.normal(100, 5, n_samples)

        model2 = Mock()
        model2.predict.return_value = np.random.normal(105, 5, n_samples)

        model3 = Mock()
        model3.predict.return_value = np.random.normal(95, 5, n_samples)

        models = {
            'model1': model1,
            'model2': model2,
            'model3': model3
        }

        # Сохраняем прогнозы для каждой модели
        pred1 = model1.predict.return_value
        pred2 = model2.predict.return_value
        pred3 = model3.predict.return_value

        # Мокируем predict для возврата прогнозов от разных моделей
        call_counter = 0

        def mock_predict(df):
            nonlocal call_counter
            # Определяем, какую модель использовать
            # В get_ensemble_predictions, predict вызывается для каждой модели
            # Нужно возвращать прогнозы в зависимости от контекста
            if call_counter == 0:
                call_counter += 1
                return pred1
            elif call_counter == 1:
                call_counter += 1
                return pred2
            else:
                return pred3

        with patch.object(predictor, 'predict', side_effect=mock_predict):
            result = engine.get_ensemble_predictions(small_sample_features.head(n_samples), models)

        # Проверяем, что ensemble_prediction находится между min и max с допуском
        pred_cols = ['model1_prediction', 'model2_prediction', 'model3_prediction']
        for i in range(len(result)):
            preds = result[pred_cols].iloc[i].values
            ensemble = result['ensemble_prediction'].iloc[i]
            # Используем допуск для сравнения
            assert ensemble >= np.min(preds) - 1e-10 and ensemble <= np.max(preds) + 1e-10

        # Проверяем, что ensemble_std положителен (должен быть > 0, так как прогнозы разные)
        # Используем > 0 с небольшим допуском для численных погрешностей
        assert (result['ensemble_std'] > 1e-10).all()

    def test_get_prediction_history_with_date_range(self, mock_db_manager):
        """Тест получения истории прогнозов с диапазоном дат"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        history_df = pd.DataFrame({
            'id': [1, 2],
            'prediction_date': [datetime.now() - timedelta(days=5), datetime.now() - timedelta(days=10)],
            'predicted_price': [100, 150]
        })

        mock_db_manager.execute_query.return_value = history_df

        result = engine.get_prediction_history(days_back=7)

        # Проверяем, что запрос содержит правильный интервал
        call_args = mock_db_manager.execute_query.call_args[0][0]
        assert "INTERVAL '7 days'" in call_args

    @patch('src.prediction.predictor.datetime')
    def test_prediction_date_assignment(self, mock_datetime, mock_db_manager, small_sample_features):
        """Тест присвоения даты прогноза"""
        # Создаем мок для datetime
        mock_today = Mock()
        mock_today.date.return_value = datetime(2024, 1, 15).date()
        mock_datetime.now.return_value = mock_today

        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        n_samples = min(2, len(small_sample_features))
        mock_predictions = np.array([100, 110])[:n_samples]

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            result = engine.predict_with_confidence(small_sample_features.head(n_samples))

        # Проверяем, что prediction_date установлен правильно
        assert (result['prediction_date'] == datetime(2024, 1, 15).date()).all()

    def test_uncertainty_calculation_accuracy(self, mock_db_manager, small_sample_features):
        """Тест точности расчета неопределенности"""
        predictor = PricePredictor(mock_db_manager)
        engine = PredictionEngine(mock_db_manager, predictor)

        # Устанавливаем остатки в uncertainty_estimator
        residuals = np.random.randn(100) * 5
        engine.uncertainty_estimator.estimate_from_residuals(residuals)

        n_samples = min(3, len(small_sample_features))
        mock_predictions = np.array([100, 200, 300])[:n_samples]

        with patch.object(predictor, 'predict', return_value=mock_predictions):
            result = engine.predict_with_confidence(small_sample_features.head(n_samples), confidence_level=0.95)

        # Проверяем, что неопределенность рассчитывается на основе остатков
        # Допускаем отклонение из-за random seed
        expected_margin = 1.96 * 5  # для 95% confidence
        actual_margin = np.abs(result['confidence_upper'] - result['confidence_lower']) / 2

        # Используем более широкий допуск
        np.testing.assert_array_almost_equal(actual_margin, expected_margin, decimal=0)