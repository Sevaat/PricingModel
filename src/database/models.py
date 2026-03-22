from sqlalchemy import Column, Integer, Float, String, DateTime, Boolean, JSON, ForeignKey, Text, LargeBinary
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from datetime import datetime

Base = declarative_base()


class RawData(Base):
    """Модель для сырых данных"""
    __tablename__ = 'raw_data'

    id = Column(Integer, primary_key=True)
    price = Column(Float, nullable=False)
    count = Column(Integer, nullable=False)
    add_cost = Column(Float)
    company = Column(String(255))
    product = Column(String(255))
    record_date = Column(DateTime, default=datetime.now)
    data_source = Column(String(50), default='csv')
    created_at = Column(DateTime, default=datetime.now)


class Features(Base):
    """Модель для признаков"""
    __tablename__ = 'features'

    id = Column(Integer, primary_key=True)
    date = Column(DateTime, nullable=False)
    company = Column(String(255))
    product = Column(String(255))
    avg_price = Column(Float)
    total_sales = Column(Integer)
    avg_add_cost = Column(Float)
    avg_price_7d = Column(Float)
    avg_price_30d = Column(Float)
    price_volatility = Column(Float)
    sales_momentum = Column(Float)
    price_to_cost_ratio = Column(Float)
    price_lag_1d = Column(Float)
    price_lag_7d = Column(Float)
    sales_lag_1d = Column(Integer)
    day_of_week = Column(Integer)
    month = Column(Integer)
    quarter = Column(Integer)
    week_of_year = Column(Integer)
    is_quarter_end = Column(Integer)
    target_price = Column(Float)
    created_at = Column(DateTime, default=datetime.now)


class Model(Base):
    """Модель для сохраненных ML моделей"""
    __tablename__ = 'models'

    id = Column(Integer, primary_key=True)
    model_name = Column(String(100))
    model_type = Column(String(50))
    model_parameters = Column(JSON)
    model_metrics = Column(JSON)
    feature_importance = Column(JSON)
    training_date = Column(DateTime, default=datetime.now)
    training_data_start_date = Column(DateTime)
    training_data_end_date = Column(DateTime)
    model_blob = Column(LargeBinary)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)


class Prediction(Base):
    """Модель для прогнозов"""
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True)
    model_id = Column(Integer, ForeignKey('models.id'))
    company = Column(String(255))
    product = Column(String(255))
    predicted_price = Column(Float)
    actual_price = Column(Float)
    confidence_lower = Column(Float)
    confidence_upper = Column(Float)
    prediction_date = Column(DateTime)
    created_at = Column(DateTime, default=datetime.now)


class ModelPerformanceLog(Base):
    """Модель для логов производительности"""
    __tablename__ = 'model_performance_logs'

    id = Column(Integer, primary_key=True)
    model_id = Column(Integer, ForeignKey('models.id'))
    check_date = Column(DateTime, default=datetime.now)
    mae = Column(Float)
    rmse = Column(Float)
    r2_score = Column(Float)
    mape = Column(Float)
    predictions_count = Column(Integer)
    alert_triggered = Column(Boolean, default=False)
    alert_message = Column(Text)
    created_at = Column(DateTime, default=datetime.now)