import pytest
import pandas as pd
import numpy as np

from src.data.data_validator import DataValidator


class TestDataValidator:
    """Тесты для DataValidator"""

    def test_init(self):
        """Тест инициализации"""
        validator = DataValidator()
        assert validator.validation_rules is not None
        assert 'price' in validator.validation_rules

    def test_validate_dataframe_valid(self, sample_data):
        """Тест валидации корректных данных"""
        validator = DataValidator()
        is_valid, report = validator.validate_dataframe(sample_data)

        assert is_valid
        assert report['total_records'] == len(sample_data)
        assert report['valid_records'] == len(sample_data)
        assert report['quality_score'] == 100.0

    def test_validate_dataframe_with_nulls(self):
        """Тест валидации с null значениями"""
        df = pd.DataFrame({
            'price': [100, None, 200],
            'count': [10, 20, None],
            'company': ['A', 'B', 'C'],
            'product': ['P1', 'P2', 'P3']
        })

        validator = DataValidator()
        is_valid, report = validator.validate_dataframe(df)

        assert not is_valid
        assert report['invalid_records'] > 0
        assert report['quality_score'] < 100

    def test_detect_outliers_zscore(self, sample_data):
        """Тест обнаружения выбросов методом Z-score"""
        validator = DataValidator()

        # Добавляем выброс
        sample_data.loc[0, 'price'] = 1000

        outliers = validator.detect_outliers(sample_data, column='price', method='zscore')

        assert outliers['total_outliers'] >= 1
        assert 0 in outliers['outliers']

    def test_detect_outliers_iqr(self, sample_data):
        """Тест обнаружения выбросов методом IQR"""
        validator = DataValidator()

        # Добавляем выброс
        sample_data.loc[0, 'price'] = 1000

        outliers = validator.detect_outliers(sample_data, column='price', method='iqr')

        assert outliers['total_outliers'] >= 1

    def test_check_data_freshness(self, sample_data):
        """Тест проверки актуальности данных"""
        validator = DataValidator()

        # Свежие данные
        is_fresh, message = validator.check_data_freshness(
            sample_data,
            date_column='record_date',
            max_age_days=30
        )

        assert is_fresh
        assert 'актуальны' in message.lower()

        # Старые данные
        old_data = sample_data.copy()
        old_data['record_date'] = pd.Timestamp.now() - pd.Timedelta(days=100)

        is_fresh, message = validator.check_data_freshness(old_data, max_age_days=30)

        assert not is_fresh
        assert 'устарели' in message.lower()

    def test_check_completeness(self, sample_data):
        """Тест проверки полноты данных"""
        validator = DataValidator()

        completeness = validator.check_completeness(sample_data)

        assert 'price' in completeness
        assert completeness['price']['completeness_pct'] == 100

        # Добавляем null
        sample_data.loc[0, 'price'] = None
        completeness = validator.check_completeness(sample_data)

        assert completeness['price']['null'] == 1

    def test_get_data_quality_report(self, sample_data):
        """Тест получения отчета о качестве данных"""
        validator = DataValidator()

        report = validator.get_data_quality_report(sample_data)

        assert isinstance(report, pd.DataFrame)
        assert 'column' in report.columns
        assert 'null_count' in report.columns
        assert 'null_pct' in report.columns

        # Проверяем, что все колонки присутствуют
        expected_columns = ['price', 'count', 'add_cost', 'company', 'product', 'record_date']
        for col in expected_columns:
            assert col in report['column'].values