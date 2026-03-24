import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.models.ensemble_predictor import EnsemblePredictor


@pytest.fixture
def mock_db_manager():
    """Мок для DatabaseManager"""
    from unittest.mock import MagicMock

    mock_db = MagicMock()
    mock_db.get_connection = MagicMock()
    mock_db.execute_query = MagicMock()
    mock_db.execute_update = MagicMock()
    mock_db.save_dataframe = MagicMock()

    return mock_db


@pytest.fixture
def sample_features():
    """Создание тестовых признаков"""
    np.random.seed(42)
    n_samples = 200

    dates = pd.date_range(start='2024-01-01', periods=n_samples, freq='D')
    companies = ['Company_A', 'Company_B']
    products = ['Product_1', 'Product_2']

    data = []
    for company in companies:
        for product in products:
            prev_price = None
            for i, date in enumerate(dates):
                if prev_price is None:
                    current_price = 100 + np.random.randn() * 10
                else:
                    current_price = prev_price + np.random.randn() * 2

                data.append({
                    'date': date,
                    'company': company,
                    'product': product,
                    'avg_price': current_price,
                    'total_sales': np.random.randint(50, 500),
                    'avg_add_cost': 50 + np.random.randn() * 5,
                    'avg_price_7d': current_price + np.random.randn() * 5,
                    'avg_price_30d': current_price + np.random.randn() * 3,
                    'price_volatility': np.random.uniform(1, 5),
                    'sales_momentum': np.random.uniform(-0.2, 0.2),
                    'price_to_cost_ratio': np.random.uniform(1.5, 3.0),
                    'day_of_week': date.dayofweek,
                    'month': date.month,
                    'quarter': date.quarter,
                })
                prev_price = current_price

    df = pd.DataFrame(data)

    # Рассчитываем price_change_rate
    df = df.sort_values(['company', 'product', 'date'])
    df['price_change_rate'] = df.groupby(['company', 'product'])['avg_price'].pct_change()
    df['price_change_rate'] = df['price_change_rate'].fillna(0)

    # Создаем целевую переменную
    df['target_price'] = df.groupby(['company', 'product'])['avg_price'].shift(-1)
    df = df.dropna()

    return df


class TestEnsemblePredictor:

    def test_init(self, mock_db_manager):
        """Тест инициализации"""
        ensemble = EnsemblePredictor(mock_db_manager)
        assert ensemble.db_manager == mock_db_manager
        assert ensemble.ensemble_model is None
        assert ensemble.base_models == {}

    def test_create_voting_ensemble(self, mock_db_manager):
        """Тест создания voting ensemble"""
        ensemble = EnsemblePredictor(mock_db_manager)

        # Создаем реальные модели, а не моки
        model1 = RandomForestRegressor(n_estimators=10, random_state=42)
        model2 = LinearRegression()

        models = {
            'rf': model1,
            'lr': model2
        }

        result = ensemble.create_voting_ensemble(models, weights=[0.6, 0.4])

        assert result is not None
        assert ensemble.ensemble_model is not None

        # Проверяем, что создан объект VotingRegressor
        from sklearn.ensemble import VotingRegressor
        assert isinstance(ensemble.ensemble_model, VotingRegressor)

        # Проверяем, что модели сохранены
        assert len(ensemble.ensemble_model.estimators) == 2

    def test_create_stacking_ensemble(self, mock_db_manager):
        """Тест создания stacking ensemble"""
        ensemble = EnsemblePredictor(mock_db_manager)

        # Создаем реальные модели
        base_models = {
            'rf': RandomForestRegressor(n_estimators=10, random_state=42),
            'lr': LinearRegression()
        }

        meta_model = RandomForestRegressor(n_estimators=10, random_state=42)

        result = ensemble.create_stacking_ensemble(base_models, meta_model)

        assert result is not None
        assert ensemble.ensemble_model is not None

        # Проверяем, что создан объект StackingRegressor
        from sklearn.ensemble import StackingRegressor
        assert isinstance(ensemble.ensemble_model, StackingRegressor)

    def test_train_ensemble(self, mock_db_manager, sample_features):
        """Тест обучения ансамбля"""
        ensemble = EnsemblePredictor(mock_db_manager)

        # Используем небольшую выборку для быстрого обучения
        small_sample = sample_features.head(100)

        # Патчим унаследованный метод _save_model
        with patch.object(ensemble, '_save_model') as mock_save:
            metrics = ensemble.train_ensemble(
                small_sample,
                ensemble_type='voting'
            )

            # Проверяем, что метод сохранения был вызван
            mock_save.assert_called_once()

        assert ensemble.ensemble_model is not None
        assert 'rmse' in metrics
        assert 'r2' in metrics

    def test_predict_with_weights(self, mock_db_manager, sample_features):
        """Тест прогнозирования с весами"""
        ensemble = EnsemblePredictor(mock_db_manager)

        # Создаем обученные модели
        X_train = sample_features[['avg_price', 'total_sales']].values[:100]
        y_train = sample_features['target_price'].values[:100]

        # Обучаем реальные модели
        rf_model = RandomForestRegressor(n_estimators=10, random_state=42)
        gb_model = RandomForestRegressor(n_estimators=10, random_state=42)

        rf_model.fit(X_train, y_train)
        gb_model.fit(X_train, y_train)

        ensemble.base_models = {
            'rf': rf_model,
            'gb': gb_model
        }

        # Создаем тестовые данные
        X_test = sample_features[['avg_price', 'total_sales']].values[:50]

        # Прогноз с весами
        weights = {'rf': 0.6, 'gb': 0.4}
        predictions = ensemble.predict_with_weights(X_test, weights)

        assert len(predictions) == len(X_test)
        assert isinstance(predictions, np.ndarray)
        assert not np.isnan(predictions).any()

        # Проверяем, что веса работают
        rf_pred = rf_model.predict(X_test)
        gb_pred = gb_model.predict(X_test)
        expected = rf_pred * 0.6 + gb_pred * 0.4
        np.testing.assert_array_almost_equal(predictions, expected)

    def test_get_model_agreement(self, mock_db_manager, sample_features):
        """Тест согласованности моделей"""
        ensemble = EnsemblePredictor(mock_db_manager)

        # Создаем обученные модели
        X_train = sample_features[['avg_price', 'total_sales']].values[:100]
        y_train = sample_features['target_price'].values[:100]

        # Обучаем разные модели для разнообразия
        model1 = RandomForestRegressor(n_estimators=5, random_state=42, max_depth=5)
        model2 = RandomForestRegressor(n_estimators=5, random_state=43, max_depth=10)
        model3 = RandomForestRegressor(n_estimators=5, random_state=44, max_depth=15)

        model1.fit(X_train, y_train)
        model2.fit(X_train, y_train)
        model3.fit(X_train, y_train)

        ensemble.base_models = {
            'model1': model1,
            'model2': model2,
            'model3': model3
        }

        X_test = sample_features[['avg_price', 'total_sales']].values[:50]

        # Получаем согласованность моделей
        agreement_df = ensemble.get_model_agreement(X_test)

        assert isinstance(agreement_df, pd.DataFrame)
        assert len(agreement_df) == len(X_test)

        # Проверяем, что есть колонки для каждой модели
        for model_name in ensemble.base_models.keys():
            assert model_name in agreement_df.columns

        # Проверяем, что есть колонка со средним
        assert 'mean' in agreement_df.columns
        assert 'std' in agreement_df.columns