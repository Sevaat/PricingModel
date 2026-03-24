# Price Prediction System

Система машинного обучения для прогнозирования цен на основе исторических данных о продажах, затратах и конкурентной среде.

## 🚀 Возможности

- **Загрузка данных**: Поддержка CSV файлов с автоматической валидацией
- **Feature Engineering**: Автоматическое создание 50+ признаков (лаги, скользящие средние, временные признаки)
- **Модели**: Random Forest, Gradient Boosting, XGBoost, LightGBM и ансамбли
- **Оценка неопределенности**: Доверительные интервалы, bootstrap, jackknife
- **Мониторинг**: Отслеживание качества, алерты, дрейф модели
- **Автоматизация**: Планировщик для регулярного переобучения и прогнозирования

## 📦 Установка

### Требования
- Python 3.8+
- PostgreSQL 12+

### Шаги установки

```bash
# 1. Клонирование репозитория
git clone https://github.com/Sevaat/PricingModel/tree/develop
cd price-prediction

# 2. Установка зависимостей
poetry install

# 3. Настройка переменных окружения
cp .env.example .env
# Отредактируйте .env файл с вашими параметрами

# 4. Инициализация базы данных
python scripts/init_database.py

# 5. Запуск тестов (опционально)
pytest tests/ -v
```

## 🏃‍♂️ Быстрый старт

### Загрузка данных и обучение модели
```bash
# Загрузка данных из CSV и обучение модели
python scripts/run_training.py --csv data/raw/csv_data.csv --model random_forest
```

### Создание прогнозов
```bash
# Базовые прогнозы
python scripts/run_prediction.py --days 7

# Прогнозы с доверительными интервалами
python scripts/run_prediction.py --confidence --output predictions.csv

# Фильтрация по компании/продукту
python scripts/run_prediction.py --company "CompanyA" --product "Product1"
```

### Запуск автоматического пайплайна
```bash
# Запуск планировщика (переобучение каждые 24 часа)
python scripts/run_scheduler.py

# Немедленное переобучение при старте
python scripts/run_scheduler.py --retrain-now
```

## 📊 Использование в коде

### Базовое использование
```python
from src.database.db_manager import DatabaseManager
from src.data.data_loader import DataLoader
from src.features.feature_engineer import FeatureEngineer
from src.models.price_predictor import PricePredictor
from src.prediction.predictor import PredictionEngine

# Инициализация
db_manager = DatabaseManager()
data_loader = DataLoader(db_manager)
feature_engineer = FeatureEngineer(db_manager)
predictor = PricePredictor(db_manager)

# Загрузка данных
data_loader.load_csv('data/sales.csv')

# Создание признаков
features = feature_engineer.create_features()

# Обучение модели
metrics = predictor.train(features, model_type='random_forest')
print(f"R²: {metrics['r2']:.4f}, MAPE: {metrics['mape']:.2f}%")

# Прогнозирование
prediction_engine = PredictionEngine(db_manager, predictor)
predictions = prediction_engine.predict_with_confidence(features)
print(predictions.head())
```

### Работа с ансамблями
```python
from src.models.ensemble_predictor import EnsemblePredictor

ensemble = EnsemblePredictor(db_manager)
metrics = ensemble.train_ensemble(features, ensemble_type='voting')
```

### Мониторинг производительности
```python
from src.monitoring.performance_monitor import PerformanceMonitor

monitor = PerformanceMonitor(db_manager)
summary = monitor.get_model_performance_summary(days_back=30)
print(summary)
```

## 🗄️ Структура базы данных

raw_data - сырые данные из CSV  
features - сгенерированные признаки  
models - сохраненные модели и их метрики  
predictions - прогнозы с доверительными интервалами  
model_performance_logs - логи производительности  
alerts - системные оповещения  

## 📈 Метрики качества

MAE - Средняя абсолютная ошибка
RMSE - Корень среднеквадратичной ошибки  
R² - Коэффициент детерминации  
MAPE - Средняя абсолютная процентная ошибка  

## 🔧 Конфигурация

```dotenv
# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=price_prediction
DB_USER=postgres
DB_PASSWORD=postgres

# Model
DEFAULT_MODEL=random_forest
RETRAINING_INTERVAL_HOURS=24

# Monitoring
MAPE_THRESHOLD=10.0
ACCURACY_THRESHOLD=0.85

# Alerts
ALERT_EMAIL_ENABLED=false
ALERT_SLACK_ENABLED=false
```

## 🧪 Тестирование

```bash
# Все тесты
pytest tests/ -v

# С отчетом о покрытии
pytest tests/ --cov=src --cov-report=html

# Только unit тесты
pytest tests/ -m "not slow"

# Только интеграционные тесты
pytest tests/ -m integration
```

## 📁 Структура проекта

```text
price-prediction/
├── src/                    # Исходный код
│   ├── config/            # Конфигурация
│   ├── database/          # Работа с БД
│   ├── data/              # Загрузка и валидация
│   ├── features/          # Feature engineering
│   ├── models/            # ML модели
│   ├── prediction/        # Прогнозирование
│   ├── monitoring/        # Мониторинг
│   ├── pipeline/          # Пайплайны
│   └── utils/             # Утилиты
├── scripts/               # Скрипты запуска
├── tests/                 # Тесты
├── data/                  # Данные
├── logs/                  # Логи
├── requirements.txt       # Зависимости
└── README.md             # Документация
```

## 📊 Мониторинг и алерты

### Проверка здоровья системы
```python
from src.database.db_manager import DatabaseManager
from src.monitoring.performance_monitor import PerformanceMonitor
from src.monitoring.alert_system import AlertSystem

db_manager = DatabaseManager()
monitor = PerformanceMonitor(db_manager)
alert_system = AlertSystem(db_manager)

# Проверка актуальности данных
freshness = db_manager.execute_query("""
    SELECT * FROM data_freshness_status
""")

# Проверка производительности модели
performance = monitor.get_model_performance_summary()

if performance['avg_mape'].iloc[0] > 10:
    alert_system.send_warning(
        "High MAPE Detected",
        f"MAPE is {performance['avg_mape'].iloc[0]:.2f}%"
    )
```

## 🔍 Отладка
```python
import logging
from src.utils.logger import setup_logging, get_logger

# Настройка логирования
setup_logging()

# Получение логгера
logger = get_logger(__name__)

# Логирование
logger.debug("Debug message")
logger.info("Info message")
logger.warning("Warning message")
logger.error("Error message")
```

## 📝 Лицензия

MIT License  

## 📧 Контакты

Автор: Ткаченко Всеволод Андреевич  
Email: sevaatmail@gmail.com
GitHub: https://github.com/Sevaat
