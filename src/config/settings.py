import os
from pathlib import Path
from dotenv import load_dotenv

# Загрузка переменных окружения
load_dotenv()

# Базовые пути
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = DATA_DIR / 'models'
LOGS_DIR = BASE_DIR / 'logs'

# Создание директорий
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ключи подключения к БД
DB_CONFIG = {
    "database": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USERNAME"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
    "port": os.getenv("DB_PORT"),
}

# Логирование
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
    },
    'handlers': {
        'file': {
            'level': 'INFO',
            'class': 'logging.FileHandler',
            'filename': LOGS_DIR / 'app.log',
            'formatter': 'standard',
        },
        'console': {
            'level': 'INFO',
            'class': 'logging.StreamHandler',
            'formatter': 'standard',
        },
    },
    'root': {
        'handlers': ['console', 'file'],
        'level': 'INFO',
    }
}

# Параметры обучения
TRAINING_CONFIG = {
    'test_size': 0.2,
    'validation_splits': 5,
    'retraining_interval_hours': 24,
    'min_samples_for_training': 100,
    'feature_lookback_days': 180  # Дней исторических данных для признаков
}

# Настройки модели
MODEL_CONFIG = {
    'default_model': 'random_forest',
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 10,
        'random_state': 42,
        'n_jobs': -1
    },
    'gradient_boosting': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': 42
    },
    'xgboost': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': 42
    },
    'lightgbm': {
        'n_estimators': 100,
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': 42
    }
}

# Параметры мониторинга
MONITORING_CONFIG = {
    'accuracy_threshold': 0.85,  # Минимальный R²
    'mape_threshold': 10.0,       # Максимальная MAPE в %
    'drift_check_interval_hours': 24,
    'performance_lookback_days': 30
}

# Параметры прогнозирования
PREDICTION_CONFIG = {
    'prediction_days_ahead': 7,  # Количество дней для прогноза по умолчанию
    'confidence_level': 0.9,      # Уровень доверия для интервалов
    'min_historical_days': 30,    # Минимальное количество дней истории для прогноза
    'save_predictions': True,      # Сохранять прогнозы в БД
    'max_predictions_per_run': 1000  # Максимальное количество прогнозов за один запуск
}
