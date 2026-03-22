import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
from typing import Optional, Dict, Any, Tuple
import logging
from datetime import datetime
import psycopg2
from ..database.db_manager import DatabaseManager
from ..config.settings import MODEL_CONFIG

logger = logging.getLogger(__name__)


class PricePredictor:
    """Класс для прогнозирования цен"""

    def __init__(self, db_manager: DatabaseManager):
        """
        Инициализация класса для прогнозирования цен

        :param db_manager:
        """
        self.db_manager = db_manager
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.Series, list]:
        """
        Подготовка данных для обучения

        :param df: DataFrame с признаками

        :return: X: матрица признаков; y: целевая переменная; feature_cols: список колонок признаков
        """
        # Определение колонок признаков
        exclude_cols = ['date', 'company', 'product', 'target_price', 'id', 'created_at']
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        # Кодирование категориальных признаков
        categorical_cols = ['company', 'product']
        for col in categorical_cols:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col].astype(str))
                feature_cols.append(f'{col}_encoded')
                if col in feature_cols:
                    feature_cols.remove(col)

        X = df[feature_cols].fillna(0)
        y = df['target_price']

        # Масштабирование
        X_scaled = self.scaler.fit_transform(X)

        self.feature_columns = feature_cols
        return X_scaled, y, feature_cols

    def train(self, features_df: pd.DataFrame, model_type: str = 'random_forest') -> Dict[str, Any]:
        """
        Обучение модели

        :param features_df: DataFrame с признаками
        :param model_type: тип модели ('random_forest', 'gradient_boosting', 'xgboost', 'lightgbm')

        :return: метрики обученной модели
        """
        try:
            # Подготовка данных
            X, y, feature_cols = self.prepare_data(features_df)

            # Разделение на train/test
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Выбор модели
            self.model = self._create_model(model_type)

            # Обучение
            self.model.fit(X_train, y_train)

            # Оценка
            y_pred = self.model.predict(X_test)
            metrics = self._calculate_metrics(y_test, y_pred)

            # Добавление важности признаков
            if hasattr(self.model, 'feature_importances_'):
                metrics['feature_importance'] = dict(zip(feature_cols,
                                                         self.model.feature_importances_.tolist()))

            logger.info(f"Модель успешно обучена. Метрики: {metrics}")

            # Сохранение модели
            self._save_model(model_type, metrics, features_df['date'].max())

            return metrics

        except Exception as e:
            logger.error(f"Ошибка обучения модели: {e}")
            raise

    def _create_model(self, model_type: str):
        """
        Создание модели на основе типа

        :param model_type:

        :return:
        """
        config = MODEL_CONFIG.get(model_type, MODEL_CONFIG['random_forest'])

        if model_type == 'random_forest':
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(**config)
        elif model_type == 'gradient_boosting':
            from sklearn.ensemble import GradientBoostingRegressor
            return GradientBoostingRegressor(**config)
        elif model_type == 'xgboost':
            from xgboost import XGBRegressor
            return XGBRegressor(**config)
        elif model_type == 'lightgbm':
            from lightgbm import LGBMRegressor
            return LGBMRegressor(**config)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def _calculate_metrics(self, y_true, y_pred) -> Dict[str, Any]:
        """
        Расчет метрик качества

        :param y_true:
        :param y_pred:

        :return:
        """
        return {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }

    def _save_model(self, model_type: str, metrics: Dict[str, Any], training_end_date):
        """
        Сохранение модели в базу данных

        :param model_type:
        :param metrics:
        :param training_end_date:
        :return:
        """
        model_blob = joblib.dumps(self.model)

        # Сохранение энкодеров и скейлера
        model_components = {
            'label_encoders': {k: v.classes_.tolist() for k, v in self.label_encoders.items()},
            'scaler_mean': self.scaler.mean_.tolist(),
            'scaler_scale': self.scaler.scale_.tolist(),
            'feature_columns': self.feature_columns
        }

        query = """
        INSERT INTO models (model_name, model_type, model_parameters, model_metrics, 
                          feature_importance, training_data_end_date, model_blob, is_active)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """

        with self.db_manager.get_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, (
                    f"{model_type}_price_predictor",
                    model_type,
                    json.dumps(MODEL_CONFIG.get(model_type, {})),
                    json.dumps({k: v for k, v in metrics.items() if k != 'feature_importance'}),
                    json.dumps(metrics.get('feature_importance', {})),
                    training_end_date,
                    psycopg2.Binary(model_blob),
                    True
                ))
                model_id = cursor.fetchone()[0]

                # Деактивация старых моделей
                cursor.execute("""
                    UPDATE models SET is_active = FALSE 
                    WHERE id != %s AND model_type = %s
                """, (model_id, model_type))

        logger.info(f"Модель сохранена с ID: {model_id}")

    def load_model(self, model_id: Optional[int] = None):
        """
        Загрузка модели из базы данных

        :param model_id:

        :return:
        """
        if model_id:
            query = "SELECT model_blob FROM models WHERE id = %s"
            params = (model_id,)
        else:
            query = """
                SELECT model_blob FROM models 
                WHERE is_active = TRUE 
                ORDER BY training_date DESC LIMIT 1
            """
            params = None

        result = self.db_manager.execute_query(query, params)

        if not result.empty:
            self.model = joblib.loads(result.iloc[0, 0])
            logger.info("Модель успешно загружена")
            return True
        else:
            logger.warning("Модель не найдена в базе данных")
            return False

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """
        Прогнозирование цен

        :param features_df: DataFrame с признаками

        :return: массив прогнозов
        """
        if self.model is None:
            if not self.load_model():
                raise ValueError("Модель для прогнозирования отсутствует")

        X, _, _ = self.prepare_data(features_df)
        predictions = self.model.predict(X)

        return predictions