import logging
import logging.config
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from logging.handlers import RotatingFileHandler


def setup_logging(config: Optional[Dict[str, Any]] = None):
    """
    Настройка логирования

    :param config: конфигурация логирования

    :return:
    """
    if config is None:
        config = {
            'version': 1,
            'disable_existing_loggers': False,
            'formatters': {
                'standard': {
                    'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
                },
                'detailed': {
                    'format': '%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s'
                }
            },
            'handlers': {
                'console': {
                    'level': 'INFO',
                    'class': 'logging.StreamHandler',
                    'formatter': 'standard',
                    'stream': sys.stdout
                },
                'file': {
                    'level': 'DEBUG',
                    'class': 'logging.handlers.RotatingFileHandler',
                    'filename': 'logs/app.log',
                    'maxBytes': 10485760,  # 10MB
                    'backupCount': 5,
                    'formatter': 'detailed'
                }
            },
            'root': {
                'handlers': ['console', 'file'],
                'level': 'INFO'
            }
        }

    # Создание директории для логов только если есть файловый обработчик
    handlers = config.get('handlers', {})
    if 'file' in handlers:
        log_file = handlers['file'].get('filename', 'logs/app.log')
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)

    # Применение конфигурации
    logging.config.dictConfig(config)  # Теперь работает, так как импортирован logging.config


def get_logger(name: str) -> logging.Logger:
    """
    Получение логгера с заданным именем

    :param name: имя логгера

    :return: настроенный логгер
    """
    return logging.getLogger(name)


class LoggerMixin:
    """Миксин для добавления логгера в классы"""

    @property
    def logger(self) -> logging.Logger:
        """Получение логгера для класса"""
        if not hasattr(self, '_logger'):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger