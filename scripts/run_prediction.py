import sys
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database.db_manager import DatabaseManager
from src.models.price_predictor import PricePredictor
from src.features.feature_engineer import FeatureEngineer
from src.prediction.predictor import PredictionEngine
from src.utils.logger import setup_logging
from src.utils.helpers import format_currency, save_predictions_to_csv
from src.config.settings import LOGGING_CONFIG, PREDICTION_CONFIG


def main():
    parser = argparse.ArgumentParser(description='Make price predictions')
    parser.add_argument('--days', type=int, default=PREDICTION_CONFIG['prediction_days_ahead'],
                        help='Number of days to predict ahead')
    parser.add_argument('--company', type=str, help='Filter by company (optional)')
    parser.add_argument('--product', type=str, help='Filter by product (optional)')
    parser.add_argument('--output', type=str, help='Save predictions to CSV file')
    parser.add_argument('--confidence', action='store_true',
                        help='Include confidence intervals')

    args = parser.parse_args()

    # Настройка логирования
    setup_logging(LOGGING_CONFIG)

    print("=" * 60)
    print("ДВИЖОК ПРОГНОЗИРОВАНИЯ ЦЕН")
    print("=" * 60)
    print(f"Горизонт прогнозирования: {args.days} дней")
    if args.company:
        print(f"Фильтр: Компания = {args.company}")
    if args.product:
        print(f"Фильтр: Продукт = {args.product}")
    print("=" * 60)

    try:
        db_manager = DatabaseManager()
        feature_engineer = FeatureEngineer(db_manager)
        predictor = PricePredictor(db_manager)
        prediction_engine = PredictionEngine(db_manager, predictor)

        # Получение последних данных для прогнозирования
        print("\nПолучение последних данных...")
        features_df = feature_engineer.create_features()

        if features_df.empty:
            print("Данные для прогнозирования отсутствуют")
            return

        # Фильтрация по компании/продукту
        if args.company:
            features_df = features_df[features_df['company'] == args.company]
        if args.product:
            features_df = features_df[features_df['product'] == args.product]

        if features_df.empty:
            print("Нет данных, соответствующих фильтрам")
            return

        print(f"Найдено {len(features_df['company'].unique())} компаний, \
{len(features_df['product'].unique())} продуктов")

        # Загрузка модели
        print("\nЗагрузка модели...")
        if not predictor.load_model():
            print("Обученная модель не найдена. Пожалуйста, сначала обучите модель")
            return

        # Создание прогнозов
        print("\nСоздание прогнозов...")

        if args.confidence:
            # Прогнозы с доверительными интервалами
            predictions_df = prediction_engine.predict_with_confidence(features_df)
        else:
            # Обычные прогнозы
            predictions = predictor.predict(features_df)
            predictions_df = features_df[['company', 'product', 'date', 'avg_price']].copy()
            predictions_df['predicted_price'] = predictions
            predictions_df['prediction_date'] = datetime.now().date()

        # Сохранение в базу данных
        print("\nСохранение прогнозов в базу данных...")
        prediction_engine.save_predictions(predictions_df)

        # Вывод результатов
        print("\nРЕЗУЛЬТАТЫ ПРОГНОЗИРОВАНИЯ:")
        print("-" * 60)

        # Группировка по компаниям и продуктам
        summary = predictions_df.groupby(['company', 'product']).agg({
            'avg_price': 'last',
            'predicted_price': 'mean'
        }).round(2)

        for (company, product), row in summary.iterrows():
            current = row['avg_price']
            predicted = row['predicted_price']
            change = ((predicted - current) / current * 100) if current > 0 else 0

            print(f"\n{company} - {product}:")
            print(f"Текущая стоимость: {format_currency(current)}")
            print(f"Прогнозируемая цена (средняя): {format_currency(predicted)}")
            print(f"Ожидаемое изменение: {change:+.1f}%")

        # Сохранение в CSV
        if args.output:
            save_predictions_to_csv(predictions_df, args.output)
            print(f"\nПрогнозы сохранены в {args.output}")

        print("\n" + "=" * 60)
        print("Прогнозы успешно выполнены!")

    except Exception as e:
        print(f"\nОшибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()