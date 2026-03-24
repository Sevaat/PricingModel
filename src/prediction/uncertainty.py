import numpy as np
from typing import Tuple, Optional
from scipy import stats
import logging

logger = logging.getLogger(__name__)


class UncertaintyEstimator:
    """Класс для оценки неопределенности прогнозов"""

    def __init__(self):
        """Инициализация класса для оценки неопределенности прогнозов"""
        self.residuals = None
        self.uncertainty_model = None

    def estimate_from_residuals(self, residuals: np.ndarray):
        """
        Оценка неопределенности на основе остатков

        :param residuals: массив остатков модели

        :return:
        """
        self.residuals = residuals
        self.residual_std = np.std(residuals)
        self.residual_mean = np.mean(residuals)

        logger.info(f"Residual statistics: mean={self.residual_mean:.4f}, std={self.residual_std:.4f}")

    def get_prediction_interval(self, predictions: np.ndarray,
                                confidence_level: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
        """
        Получение доверительного интервала для прогнозов

        :param predictions: массив прогнозов
        :param confidence_level: уровень доверия (0-1)

        :return: (нижняя_граница, верхняя_граница)
        """
        if self.residuals is None:
            # Если нет остатков, используем эвристику: 10% от прогноза
            margin = np.abs(predictions) * 0.1  # Используем абсолютное значение
            lower = predictions - margin
            upper = predictions + margin
        else:
            # Z-оценка для заданного уровня доверия
            z_score = stats.norm.ppf((1 + confidence_level) / 2)

            # Доверительный интервал на основе остатков
            margin = z_score * self.residual_std

            lower = predictions + self.residual_mean - margin
            upper = predictions + self.residual_mean + margin

        # Гарантируем, что lower <= upper
        # Swap если lower > upper
        swap_mask = lower > upper
        lower[swap_mask], upper[swap_mask] = upper[swap_mask], lower[swap_mask]

        # Гарантируем, что цены не отрицательные (но только если нужно)
        # lower_bound = np.maximum(lower_bound, 0)  # Раскомментировать если нужно

        return lower, upper

    def bootstrap_interval(self, predictions: np.ndarray,
                           bootstrap_samples: int = 1000,
                           confidence_level: float = 0.9) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bootstrap метод для оценки доверительного интервала

        :param predictions: массив прогнозов
        :param bootstrap_samples: количество bootstrap выборок
        :param confidence_level: уровень доверия

        :return: (нижняя_граница, верхняя_граница)
        """
        if self.residuals is None or len(self.residuals) < 10:
            return self.get_prediction_interval(predictions, confidence_level)

        bootstrap_intervals = []

        for _ in range(bootstrap_samples):
            # Выборка с возвращением
            bootstrap_residuals = np.random.choice(self.residuals, size=len(predictions), replace=True)
            bootstrap_predictions = predictions + bootstrap_residuals

            bootstrap_intervals.append(bootstrap_predictions)

        # Процентили для каждого прогноза
        bootstrap_array = np.array(bootstrap_intervals)
        lower_percentile = (1 - confidence_level) / 2 * 100
        upper_percentile = (1 + confidence_level) / 2 * 100

        lower_bound = np.percentile(bootstrap_array, lower_percentile, axis=0)
        upper_bound = np.percentile(bootstrap_array, upper_percentile, axis=0)

        return lower_bound, upper_bound

    def calculate_prediction_variance(self, features: np.ndarray,
                                      model) -> np.ndarray:
        """
        Расчет дисперсии прогнозов с помощью Джекнайфа

        :param features: матрица признаков
        :param model: обученная модель

        :return: массив дисперсий
        """
        n_samples = len(features)
        predictions = []

        # Джекнайф: удаляем по одному наблюдению
        for i in range(min(n_samples, 100)):  # Ограничиваем для производительности
            mask = np.ones(n_samples, dtype=bool)
            mask[i] = False

            X_jack = features[mask]

            # Обучаем модель на уменьшенной выборке
            model_jack = model.__class__(**model.get_params())
            model_jack.fit(X_jack, model.predict(features)[mask])

            # Прогноз для удаленного наблюдения
            pred_jack = model_jack.predict(features[i:i + 1])
            predictions.append(pred_jack[0])

        # Дисперсия прогнозов
        variance = np.var(predictions) if predictions else 0

        return np.full(n_samples, variance)

    def quantify_uncertainty(self, predictions: np.ndarray,
                             features: np.ndarray,
                             model) -> dict:
        """
        Комплексная оценка неопределенности

        :param predictions:
        :param features:
        :param model:

        :return: словарь с различными метриками неопределенности
        """
        # Различные методы оценки
        lower, upper = self.get_prediction_interval(predictions)
        lower_bootstrap, upper_bootstrap = self.bootstrap_interval(predictions)
        variance = self.calculate_prediction_variance(features, model)

        # Расчет относительной неопределенности - используем абсолютную ширину
        # Ширина интервала всегда положительна
        interval_width = np.abs(upper - lower)
        # Используем абсолютное значение прогнозов для избежания деления на отрицательные числа
        abs_predictions = np.abs(predictions)
        # Для нулевых прогнозов используем эвристику
        denominator = np.where(abs_predictions < 1e-10, 1.0, abs_predictions)
        relative_uncertainty = (interval_width / denominator) * 100

        return {
            'lower_bound': lower,
            'upper_bound': upper,
            'bootstrap_lower': lower_bootstrap,
            'prediction_variance': variance,
            'relative_uncertainty_pct': relative_uncertainty,
            'high_uncertainty_mask': relative_uncertainty > 20  # >20% неопределенности
        }