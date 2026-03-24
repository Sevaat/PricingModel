import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.database.db_manager import DatabaseManager
from datetime import datetime, timedelta


def diagnose():
    db_manager = DatabaseManager()

    print("=" * 60)
    print("ДИАГНОСТИКА ДАННЫХ")
    print("=" * 60)

    # 1. Проверка общей структуры таблицы
    print("\n1. Структура таблицы raw_data:")
    query = """
    SELECT column_name, data_type 
    FROM information_schema.columns 
    WHERE table_name = 'raw_data'
    """
    result = db_manager.execute_query(query)
    print(result)

    # 2. Общее количество записей
    print("\n2. Общее количество записей:")
    query = "SELECT COUNT(*) as total FROM raw_data"
    result = db_manager.execute_query(query)
    print(f"Всего: {result.iloc[0]['total'] if not result.empty else 0}")

    # 3. Пример данных
    print("\n3. Пример данных (первые 5 записей):")
    query = "SELECT * FROM raw_data LIMIT 5"
    result = db_manager.execute_query(query)
    print(result)

    # 4. Проверка наличия NULL значений
    print("\n4. NULL значения в важных полях:")
    query = """
    SELECT 
        COUNT(*) as total,
        COUNT(CASE WHEN price IS NULL THEN 1 END) as null_price,
        COUNT(CASE WHEN count IS NULL THEN 1 END) as null_count,
        COUNT(CASE WHEN company IS NULL OR company = '' THEN 1 END) as null_company,
        COUNT(CASE WHEN product IS NULL OR product = '' THEN 1 END) as null_product,
        COUNT(CASE WHEN record_date IS NULL THEN 1 END) as null_date
    FROM raw_data
    """
    result = db_manager.execute_query(query)
    if not result.empty:
        row = result.iloc[0]
        print(f"Всего: {row['total']}")
        print(f"NULL price: {row['null_price']}")
        print(f"NULL count: {row['null_count']}")
        print(f"NULL/empty company: {row['null_company']}")
        print(f"NULL/empty product: {row['null_product']}")
        print(f"NULL date: {row['null_date']}")

    # 5. Диапазон дат
    print("\n5. Диапазон дат:")
    query = """
    SELECT 
        MIN(record_date) as min_date,
        MAX(record_date) as max_date,
        MIN(DATE(record_date)) as min_date_only,
        MAX(DATE(record_date)) as max_date_only
    FROM raw_data
    """
    result = db_manager.execute_query(query)
    if not result.empty:
        row = result.iloc[0]
        print(f"Min timestamp: {row['min_date']}")
        print(f"Max timestamp: {row['max_date']}")
        print(f"Min date: {row['min_date_only']}")
        print(f"Max date: {row['max_date_only']}")

    # 6. Уникальные значения company и product
    print("\n6. Уникальные значения:")
    query = """
    SELECT 
        COUNT(DISTINCT company) as unique_companies,
        COUNT(DISTINCT product) as unique_products,
        COUNT(DISTINCT CONCAT(company, product)) as unique_combinations
    FROM raw_data
    WHERE company IS NOT NULL AND company != '' 
      AND product IS NOT NULL AND product != ''
    """
    result = db_manager.execute_query(query)
    if not result.empty:
        row = result.iloc[0]
        print(f"Уникальных компаний: {row['unique_companies']}")
        print(f"Уникальных продуктов: {row['unique_products']}")
        print(f"Уникальных пар компания-продукт: {row['unique_combinations']}")

    # 7. Проверка агрегации по дням
    print("\n7. Агрегация по дням:")
    query = """
    SELECT 
        DATE(record_date) as date,
        COUNT(*) as records_per_day,
        COUNT(DISTINCT company) as companies_per_day,
        COUNT(DISTINCT product) as products_per_day
    FROM raw_data
    WHERE company IS NOT NULL AND company != '' 
      AND product IS NOT NULL AND product != ''
      AND price IS NOT NULL
      AND count IS NOT NULL
    GROUP BY DATE(record_date)
    ORDER BY date DESC
    LIMIT 10
    """
    result = db_manager.execute_query(query)
    print(result)

    # 8. Проверка данных за последние 180 дней
    print("\n8. Данные за последние 180 дней:")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    query = f"""
    SELECT 
        COUNT(*) as total_in_range,
        COUNT(DISTINCT DATE(record_date)) as days_in_range
    FROM raw_data
    WHERE DATE(record_date) BETWEEN '{start_date.strftime('%Y-%m-%d')}' 
        AND '{end_date.strftime('%Y-%m-%d')}'
      AND company IS NOT NULL AND company != '' 
      AND product IS NOT NULL AND product != ''
    """
    result = db_manager.execute_query(query)
    if not result.empty:
        row = result.iloc[0]
        print(f"Записей в диапазоне: {row['total_in_range']}")
        print(f"Дней в диапазоне: {row['days_in_range']}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    diagnose()