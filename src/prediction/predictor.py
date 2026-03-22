import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import logging
from scipy import stats

from ..database.db_manager import DatabaseManager
from ..models.price_predictor import PricePredictor
from .uncertainty import UncertaintyEstimator

logger = logging.getLogger(__name__)


class PredictionEngine:
    """Движок для прогнозирования цен"""

    def __init__(self, db_manager: DatabaseManager, predictor: PricePredictor):
        """
        Инициализация класса движка для прогнозирования цен

        :param db_manager:
        :param predictor:
        """
        self.db_manager = db_manager
        self.predictor = predictor
        self.uncertainty_estimator = UncertaintyEstimator()

    def predict_with_confidence(self, features_df: pd.DataFrame,
                                confidence_level: float = 0.9) -> pd.DataFrame:
        """
        Прогнозирование с доверительными интервалами

        :param features_df: данные для прогноза
        :param confidence_level: уровень доверия (0-1)

        :return: DataFrame с прогнозами и интервалами
        """
        # Базовые прогнозы
        predictions = self.predictor.predict(features_df)

        # Оценка неопределенности
        lower_bound, upper_bound = self.uncertainty_estimator.get_prediction_interval(
            predictions, confidence_level
        )

        # Создание DataFrame с результатами
        results = features_df[['company', 'product', 'date', 'avg_price']].copy()
        results['predicted_price'] = predictions
        results['confidence_lower'] = lower_bound
        results['confidence_upper'] = upper_bound
        results['confidence_level'] = confidence_level
        results['prediction_date'] = datetime.now().date()

        # Добавление метрики неопределенности
        results['uncertainty'] = (upper_bound - lower_bound) / results['predicted_price'] * 100

        return results

    def predict_with_scenarios(self, features_df: pd.DataFrame,
                               scenarios: Dict[str, Any]) -> pd.DataFrame:
        """
        Прогнозирование с учетом различных сценариев

        :param features_df: данные для прогноза
        :param scenarios: словарь со сценариями изменения признаков

        :return: DataFrame с прогнозами по сценариям
        """
        base_predictions = self.predictor.predict(features_df)
        results = features_df[['company', 'product']].copy()
        results['base_prediction'] = base_predictions

        for scenario_name, scenario_changes in scenarios.items():
            # Копируем данные и применяем изменения
            scenario_df = features_df.copy()

            for feature, change_pct in scenario_changes.items():
                if feature in scenario_df.columns:
                    scenario_df[feature] = scenario_df[feature] * (1 + change_pct / 100)

            # Прогноз для сценария
            scenario_predictions = self.predictor.predict(scenario_df)
            results[f'{scenario_name}_prediction'] = scenario_predictions
            results[f'{scenario_name}_change_pct'] = (
                    (scenario_predictions - base_predictions) / base_predictions * 100
            )

        return results

    def get_ensemble_predictions(self, features_df: pd.DataFrame,
                                 models: Dict[str, Any]) -> pd.DataFrame:
        """
        Получение прогнозов от нескольких моделей

        :param features_df: данные для прогноза
        :param models: словарь моделей

        :return: DataFrame с прогнозами всех моделей
        """
        results = features_df[['company', 'product', 'date']].copy()

        for model_name, model in models.items():
            try:
                # Временное сохранение текущей модели
                current_model = self.predictor.model
                self.predictor.model = model

                predictions = self.predictor.predict(features_df)
                results[f'{model_name}_prediction'] = predictions

                # Восстановление модели
                self.predictor.model = current_model

            except Exception as e:
                logger.error(f"Ошибка с моделью {model_name}: {e}")
                results[f'{model_name}_prediction'] = np.nan

        # Добавление ансамблевого прогноза (среднее)
        prediction_cols = [col for col in results.columns if col.endswith('_prediction')]
        results['ensemble_prediction'] = results[prediction_cols].mean(axis=1)
        results['ensemble_std'] = results[prediction_cols].std(axis=1)

        return results

    def save_predictions(self, predictions_df: pd.DataFrame) -> int:
        """
        Сохранение прогнозов в базу данных

        :param predictions_df: DataFrame с прогнозами

        :return: количество сохраненных прогнозов
        """
        # Получение активной модели
        query = """
        SELECT id FROM models 
        WHERE is_active = TRUE 
        ORDER BY training_date DESC LIMIT 1
        """

        result = self.db_manager.execute_query(query)

        if result.empty:
            logger.warning("Активная модель не найдена, сохранить прогнозы невозможно")
            return 0

        model_id = result.iloc[0]['id']

        # Подготовка данных для вставки
        records = []
        for _, row in predictions_df.iterrows():
            record = {
                'model_id': model_id,
                'company': row['company'],
                'product': row['product'],
                'predicted_price': row['predicted_price'],
                'confidence_lower': row.get('confidence_lower'),
                'confidence_upper': row.get('confidence_upper'),
                'prediction_date': row.get('prediction_date', datetime.now().date())
            }
            records.append(record)

        # Сохранение в БД
        if records:
            insert_df = pd.DataFrame(records)
            self.db_manager.save_dataframe(insert_df, 'predictions')
            logger.info(f"Сохранено {len(records)} прогнозов в базу данных")
            return len(records)

        return 0

    def get_prediction_history(self, company: Optional[str] = None,
                               product: Optional[str] = None,
                               days_back: int = 30) -> pd.DataFrame:
        """
        Получение истории прогнозов

        :param company: фильтр по компании
        :param product: фильтр по продукту
        :param days_back: количество дней назад

        :return: DataFrame с историей прогнозов
        """
        query = f"""
        SELECT p.*, m.model_name, m.model_type
        FROM predictions p
        JOIN models m ON p.model_id = m.id
        WHERE p.prediction_date >= CURRENT_DATE - INTERVAL '{days_back} days'
        """

        if company:
            query += f" AND p.company = '{company}'"
        if product:
            query += f" AND p.product = '{product}'"

        query += " ORDER BY p.prediction_date DESC"

        return self.db_manager.execute_query(query)