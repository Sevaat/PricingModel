import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
import logging

logger = logging.getLogger(__name__)


class FeatureSelector:
    """Класс для выбора признаков"""

    def __init__(self, method: str = 'random_forest', n_features: Optional[int] = None):
        """
        Инициализация класса для выбора признаков

        :param method: метод выбора признаков ('random_forest', 'mutual_info', 'f_regression', 'pca')
        :param n_features: количество признаков для выбора
        """
        self.method = method
        self.n_features = n_features
        self.selected_features = None
        self.feature_importances = None

    def select_features(self, X: pd.DataFrame, y: pd.Series,
                        feature_names: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """
        Выбор наиболее важных признаков

        :param X:
        :param y:
        :param feature_names:

        :return: (X_selected, selected_feature_names)
        """
        if self.n_features is None:
            self.n_features = min(len(feature_names), 20)  # По умолчанию выбираем до 20 признаков

        if self.method == 'random_forest':
            return self._select_with_rf(X, y, feature_names)
        elif self.method == 'mutual_info':
            return self._select_with_mutual_info(X, y, feature_names)
        elif self.method == 'f_regression':
            return self._select_with_f_regression(X, y, feature_names)
        elif self.method == 'pca':
            return self._select_with_pca(X, feature_names)
        else:
            raise ValueError(f"Неизвестный метод отбора: {self.method}")

    def _select_with_rf(self, X: pd.DataFrame, y: pd.Series,
                        feature_names: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """
        Выбор признаков с помощью Random Forest

        :param X:
        :param y:
        :param feature_names:

        :return:
        """
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)

        self.feature_importances = pd.DataFrame({
            'feature': feature_names,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)

        # Выбираем top N признаков
        top_features = self.feature_importances.head(self.n_features)['feature'].tolist()

        logger.info(f"Выбраны признаки {len(top_features)} с помощью алгоритма случайного леса")
        logger.info(f"5 признаков: {top_features[:5]}")

        return X[top_features], top_features

    def _select_with_mutual_info(self, X: pd.DataFrame, y: pd.Series,
                                 feature_names: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """
        Выбор признаков с помощью mutual information

        :param X:
        :param y:
        :param feature_names:

        :return:
        """
        mi_scores = mutual_info_regression(X, y)

        self.feature_importances = pd.DataFrame({
            'feature': feature_names,
            'importance': mi_scores
        }).sort_values('importance', ascending=False)

        top_features = self.feature_importances.head(self.n_features)['feature'].tolist()

        logger.info(f"Выбраны признаки {len(top_features)} с использованием взаимной информации")

        return X[top_features], top_features

    def _select_with_f_regression(self, X: pd.DataFrame, y: pd.Series,
                                  feature_names: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """
        Выбор признаков с помощью F-теста

        :param X:
        :param y:
        :param feature_names:

        :return:
        """
        selector = SelectKBest(score_func=f_regression, k=self.n_features)
        X_selected = selector.fit_transform(X, y)

        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]

        self.feature_importances = pd.DataFrame({
            'feature': feature_names,
            'importance': selector.scores_
        }).sort_values('importance', ascending=False)

        logger.info(f"Выбранные признаки {len(selected_features)} с использованием F-регрессии")

        return pd.DataFrame(X_selected, columns=selected_features), selected_features

    def _select_with_pca(self, X: pd.DataFrame, feature_names: List[str]) -> Tuple[pd.DataFrame, List[str]]:
        """
        Уменьшение размерности с помощью PCA

        :param X:
        :param feature_names:

        :return:
        """
        pca = PCA(n_components=min(self.n_features, X.shape[1]))
        X_pca = pca.fit_transform(X)

        # Создаем имена для компонент
        pca_features = [f'PC{i + 1}' for i in range(X_pca.shape[1])]

        logger.info(f"Сокращенные характеристики от {X.shape[1]} до {X_pca.shape[1]} с использованием PCA")
        logger.info(f"Коэффициент дисперсии: {pca.explained_variance_ratio_.sum():.2%}")

        return pd.DataFrame(X_pca, columns=pca_features), pca_features

    def get_feature_importance_report(self) -> pd.DataFrame:
        """
        Получение отчета о важности признаков

        :return:
        """
        if self.feature_importances is None:
            raise ValueError("Значения важности признаков отсутствуют. Сначала выполните команду select_features")

        return self.feature_importances

    def plot_feature_importance(self, top_n: int = 20):
        """
        Визуализация важности признаков

        :param top_n:

        :return:
        """
        import matplotlib.pyplot as plt

        if self.feature_importances is None:
            raise ValueError("Значения важности признаков отсутствуют. Сначала выполните команду select_features")

        top_features = self.feature_importances.head(top_n)

        plt.figure(figsize=(10, 8))
        plt.barh(top_features['feature'], top_features['importance'])
        plt.xlabel('Importance')
        plt.title(f'Top {top_n} Feature Importances ({self.method})')
        plt.tight_layout()

        return plt.gcf()