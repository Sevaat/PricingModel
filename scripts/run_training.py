import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database.db_manager import DatabaseManager
from src.pipeline.training_pipeline import TrainingPipeline
from src.utils.logger import setup_logging
from src.config.settings import LOGGING_CONFIG


def main():
    parser = argparse.ArgumentParser(description='Train price prediction model')
    parser.add_argument('--csv', type=str, help='Path to CSV file (optional)')
    parser.add_argument('--model', type=str, default='random_forest',
                        choices=['random_forest', 'gradient_boosting', 'xgboost', 'lightgbm'],
                        help='Model type')
    parser.add_argument('--force', action='store_true', help='Force retraining')

    args = parser.parse_args()

    # Настройка логирования
    setup_logging(LOGGING_CONFIG)

    print("=" * 60)
    print("ОБУЧЕНИЕ МОДЕЛИ ПРОГНОЗИРОВАНИЯ ЦЕН")
    print("=" * 60)

    try:
        db_manager = DatabaseManager()
        pipeline = TrainingPipeline(db_manager)

        result = pipeline.run(
            csv_path=args.csv,
            model_type=args.model,
            force_retrain=args.force
        )

        if result['status'] == 'success':
            print("\nОбучение успешно завершено!")
            metrics = result['metrics']
            print(f"\nМетрики модели:")
            print(f"   MAE:  {metrics['mae']:.2f}")
            print(f"   RMSE: {metrics['rmse']:.2f}")
            print(f"   R²:   {metrics['r2']:.4f}")
            print(f"   MAPE: {metrics['mape']:.2f}%")
        else:
            print(f"\nТренировка провалилась: {result.get('reason', 'Unknown error')}")

    except Exception as e:
        print(f"\nОшибка: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()