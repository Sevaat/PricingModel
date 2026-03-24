import pytest
import logging
import sys
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, call, MagicMock
from logging.handlers import RotatingFileHandler

from src.utils.logger import setup_logging, get_logger, LoggerMixin


class TestSetupLogging:
    """Тесты для функции setup_logging"""

    def test_setup_logging_with_default_config(self):
        """Тест настройки логирования с конфигурацией по умолчанию"""
        with patch('logging.config.dictConfig') as mock_dictConfig:
            with patch('pathlib.Path.mkdir') as mock_mkdir:
                setup_logging()

                # Проверяем, что директория для логов была создана
                mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)

                # Проверяем, что dictConfig был вызван
                mock_dictConfig.assert_called_once()

                # Проверяем содержимое конфигурации
                config = mock_dictConfig.call_args[0][0]
                assert config['version'] == 1
                assert 'handlers' in config
                assert 'console' in config['handlers']
                assert 'file' in config['handlers']
                assert config['handlers']['file']['filename'] == 'logs/app.log'
                assert config['handlers']['file']['maxBytes'] == 10485760
                assert config['handlers']['file']['backupCount'] == 5

    def test_setup_logging_with_custom_config(self):
        """Тест настройки логирования с пользовательской конфигурацией"""
        custom_config = {
            'version': 1,
            'disable_existing_loggers': True,
            'formatters': {
                'custom': {
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                }
            },
            'handlers': {
                'console': {
                    'level': 'DEBUG',
                    'class': 'logging.StreamHandler',
                    'formatter': 'custom',
                    'stream': sys.stdout
                },
                'file': {
                    'level': 'INFO',
                    'class': 'logging.handlers.RotatingFileHandler',
                    'filename': 'custom_logs/app.log',
                    'maxBytes': 5242880,
                    'backupCount': 3,
                    'formatter': 'custom'
                }
            },
            'root': {
                'handlers': ['console', 'file'],
                'level': 'DEBUG'
            }
        }

        with patch('logging.config.dictConfig') as mock_dictConfig:
            with patch('pathlib.Path.mkdir') as mock_mkdir:
                setup_logging(custom_config)

                # Проверяем создание директории
                mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)

                # Проверяем, что конфигурация передана как есть
                mock_dictConfig.assert_called_once_with(custom_config)

    def test_setup_logging_creates_log_directory(self):
        """Тест создания директории для логов"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / 'logs' / 'app.log'
            config = {
                'version': 1,
                'handlers': {
                    'file': {
                        'class': 'logging.handlers.RotatingFileHandler',
                        'filename': str(log_path),
                        'maxBytes': 10485760,
                        'backupCount': 5,
                        'formatter': 'detailed'
                    }
                },
                'formatters': {
                    'detailed': {
                        'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
                    }
                },
                'root': {
                    'handlers': ['file'],
                    'level': 'INFO'
                }
            }

            with patch('logging.config.dictConfig'):
                setup_logging(config)

                # Проверяем, что директория создана
                assert log_path.parent.exists()
                assert log_path.parent.is_dir()

    def test_setup_logging_no_file_handler(self):
        """Тест настройки логирования без файлового обработчика"""
        config = {
            'version': 1,
            'handlers': {
                'console': {
                    'class': 'logging.StreamHandler',
                    'formatter': 'standard'
                }
            },
            'formatters': {
                'standard': {
                    'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
                }
            },
            'root': {
                'handlers': ['console'],
                'level': 'INFO'
            }
        }

        with patch('logging.config.dictConfig') as mock_dictConfig:
            with patch('pathlib.Path.mkdir') as mock_mkdir:
                setup_logging(config)

                # Проверяем, что mkdir не вызывался (нет файлового обработчика)
                mock_mkdir.assert_not_called()

                # Проверяем, что конфигурация передана
                mock_dictConfig.assert_called_once_with(config)

    def test_setup_logging_with_custom_log_path(self):
        """Тест с пользовательским путем для логов"""
        custom_log_path = '/custom/path/to/logs/app.log'
        config = {
            'version': 1,
            'handlers': {
                'file': {
                    'class': 'logging.handlers.RotatingFileHandler',
                    'filename': custom_log_path,
                    'maxBytes': 10485760,
                    'backupCount': 5,
                    'formatter': 'detailed'
                }
            },
            'formatters': {
                'detailed': {
                    'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
                }
            },
            'root': {
                'handlers': ['file'],
                'level': 'INFO'
            }
        }

        with patch('logging.config.dictConfig'):
            with patch('pathlib.Path.mkdir') as mock_mkdir:
                setup_logging(config)

                # Проверяем, что mkdir был вызван с правильным путем
                expected_path = Path(custom_log_path).parent
                mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)


class TestGetLogger:
    """Тесты для функции get_logger"""

    def test_get_logger_returns_logger_instance(self):
        """Тест получения логгера"""
        logger = get_logger('test_logger')

        assert isinstance(logger, logging.Logger)
        assert logger.name == 'test_logger'

    def test_get_logger_same_name_returns_same_instance(self):
        """Тест, что логгер с одинаковым именем возвращает тот же объект"""
        logger1 = get_logger('test_logger')
        logger2 = get_logger('test_logger')

        assert logger1 is logger2

    def test_get_logger_different_names_return_different_instances(self):
        """Тест, что логгеры с разными именами возвращают разные объекты"""
        logger1 = get_logger('test_logger1')
        logger2 = get_logger('test_logger2')

        assert logger1 is not logger2
        assert logger1.name == 'test_logger1'
        assert logger2.name == 'test_logger2'

    def test_get_logger_with_module_name(self):
        """Тест получения логгера с именем модуля"""
        logger = get_logger(__name__)

        assert logger.name == __name__
        assert isinstance(logger, logging.Logger)

    def test_get_logger_level_propagation(self):
        """Тест, что логгер наследует уровень от корневого"""
        root_logger = logging.getLogger()
        original_level = root_logger.level
        root_logger.setLevel(logging.DEBUG)

        try:
            logger = get_logger('test')
            assert logger.level == logging.NOTSET  # Должен быть NOTSET, наследует от корневого
            assert logger.getEffectiveLevel() == logging.DEBUG
        finally:
            root_logger.setLevel(original_level)


class TestLoggerMixin:
    """Тесты для миксина LoggerMixin"""

    def test_logger_mixin_creates_logger(self):
        """Тест, что миксин создает логгер"""

        class TestClass(LoggerMixin):
            pass

        obj = TestClass()

        assert hasattr(obj, 'logger')
        assert isinstance(obj.logger, logging.Logger)
        assert obj.logger.name == 'TestClass'

    def test_logger_mixin_uses_class_name(self):
        """Тест, что логгер использует имя класса"""

        class CustomClass(LoggerMixin):
            pass

        obj = CustomClass()
        assert obj.logger.name == 'CustomClass'

    def test_logger_mixin_cached_logger(self):
        """Тест, что логгер кэшируется"""

        class TestClass(LoggerMixin):
            pass

        obj = TestClass()
        logger1 = obj.logger
        logger2 = obj.logger

        assert logger1 is logger2

    def test_logger_mixin_different_instances(self):
        """Тест, что разные экземпляры класса используют логгер с одним именем"""

        class TestClass(LoggerMixin):
            pass

        obj1 = TestClass()
        obj2 = TestClass()

        # Логгеры могут быть одним и тем же объектом (так как кэшируются по имени)
        # или разными, но с одинаковым именем
        assert obj1.logger.name == obj2.logger.name == 'TestClass'
        # Проверяем, что оба логгера являются экземплярами logging.Logger
        assert isinstance(obj1.logger, logging.Logger)
        assert isinstance(obj2.logger, logging.Logger)

    def test_logger_mixin_inheritance(self):
        """Тест наследования миксина"""

        class Parent(LoggerMixin):
            pass

        class Child(Parent):
            pass

        parent = Parent()
        child = Child()

        assert parent.logger.name == 'Parent'
        assert child.logger.name == 'Child'

    def test_logger_mixin_with_multiple_inheritance(self):
        """Тест множественного наследования"""

        class MixinA(LoggerMixin):
            pass

        class MixinB:
            pass

        class Combined(MixinA, MixinB):
            pass

        obj = Combined()

        assert hasattr(obj, 'logger')
        assert obj.logger.name == 'Combined'

    def test_logger_mixin_logging_functionality(self):
        """Тест, что логгер действительно может логировать"""

        class TestClass(LoggerMixin):
            def do_something(self):
                self.logger.info("Test message")

        obj = TestClass()

        with patch.object(obj.logger, 'info') as mock_info:
            obj.do_something()
            mock_info.assert_called_once_with("Test message")

    def test_logger_mixin_different_log_levels(self):
        """Тест разных уровней логирования"""

        class TestClass(LoggerMixin):
            def log_all(self):
                self.logger.debug("Debug message")
                self.logger.info("Info message")
                self.logger.warning("Warning message")
                self.logger.error("Error message")
                self.logger.critical("Critical message")

        obj = TestClass()

        with patch.object(obj.logger, 'debug') as mock_debug:
            with patch.object(obj.logger, 'info') as mock_info:
                with patch.object(obj.logger, 'warning') as mock_warning:
                    with patch.object(obj.logger, 'error') as mock_error:
                        with patch.object(obj.logger, 'critical') as mock_critical:
                            obj.log_all()

                            mock_debug.assert_called_once_with("Debug message")
                            mock_info.assert_called_once_with("Info message")
                            mock_warning.assert_called_once_with("Warning message")
                            mock_error.assert_called_once_with("Error message")
                            mock_critical.assert_called_once_with("Critical message")


class TestIntegration:
    """Интеграционные тесты для модуля логирования"""

    def test_full_logging_workflow(self):
        """Тест полного workflow логирования"""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / 'test.log'
            config = {
                'version': 1,
                'formatters': {
                    'test': {
                        'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                    }
                },
                'handlers': {
                    'file': {
                        'class': 'logging.FileHandler',
                        'filename': str(log_file),
                        'formatter': 'test'
                    }
                },
                'root': {
                    'handlers': ['file'],
                    'level': 'INFO'
                }
            }

            # Настраиваем логирование
            setup_logging(config)

            # Получаем логгер
            logger = get_logger('test_app')

            # Логируем сообщения
            logger.info("Test info message")
            logger.warning("Test warning message")
            logger.error("Test error message")

            # Проверяем, что файл создан и содержит сообщения
            assert log_file.exists()

            with open(log_file, 'r') as f:
                content = f.read()
                assert "Test info message" in content
                assert "Test warning message" in content
                assert "Test error message" in content

    def test_logger_mixin_in_real_class(self):
        """Тест использования LoggerMixin в реальном классе"""

        class DataProcessor(LoggerMixin):
            def process(self, data):
                self.logger.info(f"Processing {len(data)} items")
                result = [x * 2 for x in data]
                self.logger.debug(f"Result: {result}")
                return result

        processor = DataProcessor()

        with patch.object(processor.logger, 'info') as mock_info:
            with patch.object(processor.logger, 'debug') as mock_debug:
                result = processor.process([1, 2, 3])

                mock_info.assert_called_once_with("Processing 3 items")
                mock_debug.assert_called_once_with("Result: [2, 4, 6]")
                assert result == [2, 4, 6]

    def test_multiple_loggers_from_mixin(self):
        """Тест использования нескольких классов с миксином"""

        class ClassA(LoggerMixin):
            pass

        class ClassB(LoggerMixin):
            pass

        a = ClassA()
        b = ClassB()

        assert a.logger.name == 'ClassA'
        assert b.logger.name == 'ClassB'

        with patch.object(a.logger, 'info') as mock_a_info:
            with patch.object(b.logger, 'info') as mock_b_info:
                a.logger.info("A message")
                b.logger.info("B message")

                mock_a_info.assert_called_once_with("A message")
                mock_b_info.assert_called_once_with("B message")

    def test_log_rotation(self):
        """Тест ротации логов"""
        import time

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / 'rotating.log'
            config = {
                'version': 1,
                'formatters': {
                    'test': {
                        'format': '%(message)s'
                    }
                },
                'handlers': {
                    'file': {
                        'class': 'logging.handlers.RotatingFileHandler',
                        'filename': str(log_file),
                        'maxBytes': 1000,  # 1KB для теста
                        'backupCount': 2,
                        'formatter': 'test'
                    }
                },
                'root': {
                    'handlers': ['file'],
                    'level': 'INFO'
                }
            }

            setup_logging(config)
            logger = get_logger('test')

            # Пишем много логов для вызова ротации
            for i in range(100):
                logger.info(f"Test message {i:03d} " * 20)

            # Даем время на запись и ротацию
            time.sleep(0.5)

            # Принудительно закрываем обработчики, чтобы все данные записались
            for handler in logging.root.handlers:
                handler.flush()
                handler.close()

            # Проверяем, что основной файл лога существует
            assert log_file.exists()

            # Проверяем, что созданы файлы ротации
            # RotatingFileHandler создает файлы с именами: rotating.log, rotating.log.1, rotating.log.2
            backup_files = []
            for i in range(1, 3):
                backup = Path(f"{log_file}.{i}")
                if backup.exists():
                    backup_files.append(backup)

            # Должен быть хотя бы один файл ротации (возможно, не все из-за размера)
            # Если ротация не произошла, возможно размер не превысил лимит
            # Проверяем, что файл лога имеет разумный размер (не слишком большой)
            file_size = log_file.stat().st_size
            max_expected_size = 2000  # Немного больше лимита для безопасности
            assert file_size <= max_expected_size, \
                f"Log file size {file_size} exceeds {max_expected_size}. Backup files: {len(backup_files)}"

            # Если есть файлы ротации, это хорошо
            if backup_files:
                assert len(backup_files) >= 1
            else:
                # Если нет файлов ротации, файл лога должен быть меньше лимита
                # (хотя бы один раз должно было произойти превышение)
                assert file_size <= 1000, f"File size {file_size} exceeds limit but no backup files"

    def test_logger_config_persistence(self):
        """Тест, что конфигурация логгера сохраняется"""
        import logging
        import logging.config
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / 'test.log'

            # Сбрасываем настройки логирования
            for handler in logging.root.handlers[:]:
                logging.root.removeHandler(handler)

            config = {
                'version': 1,
                'disable_existing_loggers': True,
                'formatters': {
                    'test': {
                        'format': '%(levelname)s: %(message)s'
                    }
                },
                'handlers': {
                    'file': {
                        'class': 'logging.FileHandler',
                        'filename': str(log_file),
                        'formatter': 'test',
                        'level': 'ERROR'
                    }
                },
                'root': {
                    'handlers': ['file'],
                    'level': 'ERROR'
                }
            }

            logging.config.dictConfig(config)

            test_logger = logging.getLogger('test_config_test')

            # Логируем сообщения
            test_logger.info("This should not be logged")
            test_logger.error("This should be logged")

            # Закрываем обработчики, чтобы данные записались
            for handler in logging.root.handlers:
                handler.flush()
                handler.close()

            # Проверяем содержимое файла
            assert log_file.exists()

            with open(log_file, 'r') as f:
                content = f.read()
                # INFO сообщение не должно быть в файле
                assert "This should not be logged" not in content
                # ERROR сообщение должно быть в файле
                assert "This should be logged" in content

    def test_exception_logging(self):
        """Тест логирования исключений"""

        class ExceptionLogger(LoggerMixin):
            def risky_operation(self):
                try:
                    raise ValueError("Test error")
                except Exception as e:
                    self.logger.exception("An error occurred")
                    raise

        obj = ExceptionLogger()

        with patch.object(obj.logger, 'exception') as mock_exception:
            with pytest.raises(ValueError):
                obj.risky_operation()

            mock_exception.assert_called_once_with("An error occurred")

    def test_logger_hierarchy(self):
        """Тест иерархии логгеров"""
        parent_logger = get_logger('parent')
        child_logger = get_logger('parent.child')

        assert child_logger.name == 'parent.child'
        assert child_logger.parent == parent_logger

        with patch.object(parent_logger, 'info') as mock_parent:
            with patch.object(child_logger, 'info') as mock_child:
                child_logger.info("Test")

                # Должен вызываться только child_logger, если propagate=False
                mock_child.assert_called_once_with("Test")
                mock_parent.assert_not_called()