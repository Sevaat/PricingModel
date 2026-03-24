import smtplib
import logging
from typing import Dict, Any, Optional
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import json
import os

import pandas as pd
import requests

from ..database.db_manager import DatabaseManager

logger = logging.getLogger(__name__)


class AlertSystem:
    """Класс для отправки оповещений"""

    def __init__(self, db_manager: DatabaseManager, config: Optional[Dict] = None):
        """
        Инициализация класса для отправки оповещений

        :param db_manager:
        :param config:
        """
        self.db_manager = db_manager
        self.config = config or self._load_config()

    def _load_config(self) -> Dict:
        """
        Загрузка конфигурации оповещений

        :return:
        """
        return {
            'email_enabled': os.getenv('ALERT_EMAIL_ENABLED', 'false').lower() == 'true',
            'email_smtp': os.getenv('ALERT_SMTP_SERVER', 'smtp.gmail.com'),
            'email_port': int(os.getenv('ALERT_SMTP_PORT', 587)),
            'email_user': os.getenv('ALERT_EMAIL_USER', ''),
            'email_password': os.getenv('ALERT_EMAIL_PASSWORD', ''),
            'email_recipients': os.getenv('ALERT_EMAIL_RECIPIENTS', '').split(','),
            'slack_enabled': os.getenv('ALERT_SLACK_ENABLED', 'false').lower() == 'true',
            'slack_webhook': os.getenv('ALERT_SLACK_WEBHOOK', ''),
            'console_enabled': True
        }

    def send_alert(self, title: str, message: str, severity: str = 'warning'):
        """
        Отправка оповещения

        :param title: заголовок оповещения
        :param message: текст сообщения
        :param severity: уровень серьезности ('info', 'warning', 'error', 'critical')
        :return:
        """
        alert_data = {
            'title': title,
            'message': message,
            'severity': severity,
            'timestamp': datetime.now().isoformat()
        }

        # Логирование в консоль
        if self.config['console_enabled']:
            self._log_alert(alert_data)

        # Отправка email
        if self.config['email_enabled']:
            self._send_email_alert(alert_data)

        # Отправка в Slack
        if self.config['slack_enabled']:
            self._send_slack_alert(alert_data)

        # Сохранение в базу данных
        self._save_alert_to_db(alert_data)

    def send_notification(self, title: str, message: str):
        """
        Отправка уведомления (низкий приоритет)

        :param title:
        :param message:

        :return:
        """
        self.send_alert(title, message, severity='info')

    def send_warning(self, title: str, message: str):
        """
        Отправка предупреждения

        :param title:
        :param message:

        :return:
        """
        self.send_alert(title, message, severity='warning')

    def send_error(self, title: str, message: str):
        """
        Отправка ошибки

        :param title:
        :param message:

        :return:
        """
        self.send_alert(title, message, severity='error')

    def send_critical(self, title: str, message: str):
        """
        Отправка критического оповещения

        :param title:
        :param message:

        :return:
        """
        self.send_alert(title, message, severity='critical')

    def _log_alert(self, alert_data: Dict):
        """
        Логирование оповещения в консоль

        :param alert_data:

        :return:
        """
        severity_emoji = {
            'info': 'ℹ️',
            'warning': '⚠️',
            'error': '❌',
            'critical': '🚨'
        }

        emoji = severity_emoji.get(alert_data['severity'], '📢')
        log_msg = f"{emoji} ВНИМАНИЕ [{alert_data['severity'].upper()}]: {alert_data['title']} - {alert_data['message']}"

        if alert_data['severity'] == 'critical':
            logger.critical(log_msg)
        elif alert_data['severity'] == 'error':
            logger.error(log_msg)
        elif alert_data['severity'] == 'warning':
            logger.warning(log_msg)
        else:
            logger.info(log_msg)

    def _send_email_alert(self, alert_data: Dict):
        """
        Отправка email оповещения

        :param alert_data:

        :return:
        """
        try:
            msg = MIMEMultipart()
            msg['From'] = self.config['email_user']
            msg['To'] = ', '.join(self.config['email_recipients'])
            msg['Subject'] = f"[{alert_data['severity'].upper()}] {alert_data['title']}"

            body = f"""
            <html>
            <body>
                <h2>Price Prediction Alert</h2>
                <p><strong>Severity:</strong> {alert_data['severity']}</p>
                <p><strong>Title:</strong> {alert_data['title']}</p>
                <p><strong>Message:</strong> {alert_data['message']}</p>
                <p><strong>Time:</strong> {alert_data['timestamp']}</p>
            </body>
            </html>
            """

            msg.attach(MIMEText(body, 'html'))

            server = smtplib.SMTP(self.config['email_smtp'], self.config['email_port'])
            server.starttls()
            server.login(self.config['email_user'], self.config['email_password'])
            server.send_message(msg)
            server.quit()

            logger.info(f"Уведомление по электронной почте отправлено: {alert_data['title']}")

        except Exception as e:
            logger.error(f"Не удалось отправить уведомление по электронной почте: {e}")

    def _send_slack_alert(self, alert_data: Dict):
        """
        Отправка оповещения в Slack

        :param alert_data:

        :return:
        """
        try:
            import requests

            color_map = {
                'info': '#36a64f',
                'warning': '#ffa500',
                'error': '#ff0000',
                'critical': '#8b0000'
            }

            payload = {
                'attachments': [{
                    'color': color_map.get(alert_data['severity'], '#cccccc'),
                    'title': alert_data['title'],
                    'text': alert_data['message'],
                    'fields': [
                        {'title': 'Severity', 'value': alert_data['severity'], 'short': True},
                        {'title': 'Time', 'value': alert_data['timestamp'], 'short': True}
                    ],
                    'ts': datetime.now().timestamp()
                }]
            }

            response = requests.post(
                self.config['slack_webhook'],
                json=payload,
                timeout=5
            )

            if response.status_code == 200:
                logger.info(f"Уведомление в Slack отправлено: {alert_data['title']}")
            else:
                logger.error(f"Оповещение в Slack не сработало: {response.status_code}")

        except Exception as e:
            logger.error(f"Не удалось отправить оповещение в Slack.: {e}")

    def _save_alert_to_db(self, alert_data: Dict):
        """
        Сохранение оповещения в базу данных

        :param alert_data:

        :return:
        """
        try:
            # Создаем таблицу для оповещений, если её нет
            create_table_sql = """
            CREATE TABLE IF NOT EXISTS alerts (
                id SERIAL PRIMARY KEY,
                title VARCHAR(255),
                message TEXT,
                severity VARCHAR(50),
                alert_data JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """

            self.db_manager.execute_update(create_table_sql)

            # Сохраняем оповещение
            insert_sql = """
            INSERT INTO alerts (title, message, severity, alert_data)
            VALUES (%s, %s, %s, %s)
            """

            self.db_manager.execute_update(
                insert_sql,
                (alert_data['title'], alert_data['message'],
                 alert_data['severity'], json.dumps(alert_data))
            )

        except Exception as e:
            logger.error(f"Не удалось сохранить оповещение в базу данных: {e}")

    def get_recent_alerts(self, days_back: int = 7,
                          severity: Optional[str] = None) -> pd.DataFrame:
        """
        Получение последних оповещений

        :param days_back:
        :param severity:

        :return:
        """
        query = f"""
        SELECT title, message, severity, created_at
        FROM alerts
        WHERE created_at >= CURRENT_DATE - INTERVAL '{days_back} days'
        """

        if severity:
            query += f" AND severity = '{severity}'"

        query += " ORDER BY created_at DESC"

        return self.db_manager.execute_query(query)