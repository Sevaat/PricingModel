import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import logging

from .price_predictor import PricePredictor
from ..config.settings import MODEL_CONFIG

logger = logging.getLogger(__name__)


class EnsemblePredictor(PricePredictor):
    """Класс для ансамблевого прогнозирования"""

    def __init__(self, db_manager):
        """
        Инициализация класса для ансамблевого прогнозирования

        :param db_manager:
        """
        super().__init__(db_manager)
        self.ensemble_model = None
        self.base_models = {}

    def create_voting_ensemble(self, models: Dict[str, Any], weights: Optional[List[float]] = None):
        """
        Создание Voting Ensemble

        :param models: словарь моделей {'name': model_object}
        :param weights: веса для каждой модели

        :return:
        """
        estimators = [(name, model) for name, model in models.items()]

        self.ensemble_model = VotingRegressor(
            estimators=estimators,
            weights=weights
        )

        logger.info(f"Создан ансамбль голосования с моделями {len(models)}")
        return self.ensemble_model

    def create_stacking_ensemble(self, base_models: Dict[str, Any],
                                 meta_model: Any = None):
        """
        Создание Stacking Ensemble

        :param base_models: базовые модели
        :param meta_model: мета-модель (по умолчанию Ridge)

        :return:
        """
        if meta_model is None:
            meta_model = Ridge()

        estimators = [(name, model) for name, model in base_models.items()]

        self.ensemble_model = StackingRegressor(
            estimators=estimators,
            final_estimator=meta_model,
            cv=5
        )

        logger.info(f"Создан ансамбль стекинга с базовыми моделями {len(base_models)}")
        return self.ensemble_model

    def train_ensemble(self, features_df: pd.DataFrame,
                       ensemble_type: str = 'voting') -> Dict[str, Any]:
        """
        Обучение ансамблевой модели

        :param features_df: DataFrame с признаками
        :param ensemble_type: тип ансамбля ('voting' или 'stacking')
        :return:
        """
        try:
            # Подготовка данных
            X, y, feature_cols = self.prepare_data(features_df)

            # Разделение на train/test
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Создание базовых моделей
            base_models = self._create_base_models()

            # Создание ансамбля
            if ensemble_type == 'voting':
                self.ensemble_model = self.create_voting_ensemble(
                    base_models,
                    weights=[0.3, 0.3, 0.2, 0.2]  # Веса для RF, GB, XGB, LGB
                )
            else:
                self.ensemble_model = self.create_stacking_ensemble(base_models)

            # Обучение
            self.ensemble_model.fit(X_train, y_train)

            # Оценка
            y_pred = self.ensemble_model.predict(X_test)
            metrics = self._calculate_metrics(y_test, y_pred)

            # Сохранение модели
            self.model = self.ensemble_model
            self._save_model(f"{ensemble_type}_ensemble", metrics, features_df['date'].max())

            logger.info(f"Ансамблевая модель успешно обучена. Метрики: {metrics}")

            return metrics

        except Exception as e:
            logger.error(f"Ошибка при обучении ансамблевой модели: {e}")
            raise

    def _create_base_models(self):
        """
        Создание базовых моделей для ансамбля

        :return:
        """
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        from xgboost import XGBRegressor
        from lightgbm import LGBMRegressor

        models = {
            'rf': RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
            ),
            'gb': GradientBoostingRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
            ),
            'xgb': XGBRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
            ),
            'lgb': LGBMRegressor(
                n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
            )
        }

        return models

    def predict_with_weights(self, X: np.ndarray, weights: Dict[str, float]) -> np.ndarray:
        """
        Прогнозирование с пользовательскими весами для каждой модели

        :param X: матрица признаков
        :param weights: веса для каждой модели

        :return:
        """
        if not self.base_models:
            self.base_models = self._create_base_models()

        predictions = []
        for name, model in self.base_models.items():
            if name in weights:
                pred = model.predict(X) * weights[name]
                predictions.append(pred)

        return np.sum(predictions, axis=0)

    def get_model_agreement(self, X: np.ndarray) -> pd.DataFrame:
        """
        Получение согласованности прогнозов между моделями

        :param X: матрица признаков

        :return: DataFrame с прогнозами всех моделей
        """
        if not self.base_models:
            self.base_models = self._create_base_models()

        results = {}
        for name, model in self.base_models.items():
            results[name] = model.predict(X)

        df = pd.DataFrame(results)
        df['mean'] = df.mean(axis=1)
        df['std'] = df.std(axis=1)
        df['consensus'] = df['std'] < df['mean'].std()  # Высокая согласованность

        return df