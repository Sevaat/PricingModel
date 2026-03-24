from datetime import datetime

import pytest
import pandas as pd
from unittest.mock import Mock, patch, call

from src.monitoring.alert_system import AlertSystem


class TestAlertSystem:
    """Тесты для AlertSystem"""

    def test_init(self, mock_db_manager, mock_alert_config):
        """Тест инициализации"""
        with patch('src.monitoring.alert_system.os.getenv') as mock_env:
            mock_env.return_value = 'false'
            alert_system = AlertSystem(mock_db_manager, mock_alert_config)

            assert alert_system.db_manager == mock_db_manager
            assert alert_system.config == mock_alert_config

    def test_send_alert_info(self, mock_db_manager):
        """Тест отправки информационного оповещения"""
        alert_system = AlertSystem(mock_db_manager)

        with patch.object(alert_system, '_log_alert') as mock_log:
            alert_system.send_alert("Test Info", "This is a test", severity='info')

            mock_log.assert_called_once()
            call_args = mock_log.call_args[0][0]
            assert call_args['title'] == "Test Info"
            assert call_args['severity'] == 'info'

    def test_send_alert_warning(self, mock_db_manager):
        """Тест отправки предупреждения"""
        alert_system = AlertSystem(mock_db_manager)

        with patch.object(alert_system, '_log_alert') as mock_log:
            alert_system.send_warning("Test Warning", "This is a warning")

            mock_log.assert_called_once()
            call_args = mock_log.call_args[0][0]
            assert call_args['severity'] == 'warning'

    def test_send_alert_error(self, mock_db_manager):
        """Тест отправки ошибки"""
        alert_system = AlertSystem(mock_db_manager)

        with patch.object(alert_system, '_log_alert') as mock_log:
            alert_system.send_error("Test Error", "This is an error")

            mock_log.assert_called_once()
            call_args = mock_log.call_args[0][0]
            assert call_args['severity'] == 'error'

    def test_send_alert_critical(self, mock_db_manager):
        """Тест отправки критического оповещения"""
        alert_system = AlertSystem(mock_db_manager)

        with patch.object(alert_system, '_log_alert') as mock_log:
            alert_system.send_critical("Test Critical", "This is critical")

            mock_log.assert_called_once()
            call_args = mock_log.call_args[0][0]
            assert call_args['severity'] == 'critical'

    def test_log_alert(self, mock_db_manager):
        """Тест логирования оповещения"""
        alert_system = AlertSystem(mock_db_manager)

        alert_data = {
            'title': 'Test',
            'message': 'Test message',
            'severity': 'warning',
            'timestamp': '2024-01-01T00:00:00'
        }

        # Должно выполниться без ошибок
        alert_system._log_alert(alert_data)

    @patch('smtplib.SMTP')
    def test_send_email_alert(self, mock_smtp, mock_db_manager):
        """Тест отправки email оповещения"""
        config = {
            'email_enabled': True,
            'email_smtp': 'smtp.test.com',
            'email_port': 587,
            'email_user': 'test@test.com',
            'email_password': 'password',
            'email_recipients': ['recipient@test.com']
        }

        alert_system = AlertSystem(mock_db_manager, config)

        alert_data = {
            'title': 'Test Email',
            'message': 'Test message',
            'severity': 'info',
            'timestamp': '2024-01-01T00:00:00'
        }

        # Мокируем SMTP сервер
        mock_server = Mock()
        mock_smtp.return_value = mock_server
        mock_server.starttls = Mock()
        mock_server.login = Mock()
        mock_server.send_message = Mock()
        mock_server.quit = Mock()

        alert_system._send_email_alert(alert_data)

        # Проверяем вызовы
        mock_smtp.assert_called_once_with('smtp.test.com', 587)
        mock_server.starttls.assert_called_once()
        mock_server.login.assert_called_once_with('test@test.com', 'password')
        mock_server.send_message.assert_called_once()
        mock_server.quit.assert_called_once()

    @patch.dict('sys.modules', {'requests': Mock()})
    def test_send_slack_alert(self, mock_db_manager):
        """Тест отправки Slack оповещения"""
        import sys
        from unittest.mock import Mock

        # Создаем мок requests
        mock_requests = Mock()
        sys.modules['requests'] = mock_requests

        config = {
            'slack_enabled': True,
            'slack_webhook': 'https://hooks.slack.com/test'
        }

        alert_system = AlertSystem(mock_db_manager, config)

        alert_data = {
            'title': 'Test Slack',
            'message': 'Test message',
            'severity': 'warning',
            'timestamp': '2024-01-01T00:00:00'
        }

        mock_response = Mock()
        mock_response.status_code = 200
        mock_requests.post.return_value = mock_response

        alert_system._send_slack_alert(alert_data)

        mock_requests.post.assert_called_once()

    def test_save_alert_to_db(self, mock_db_manager):
        """Тест сохранения оповещения в БД"""
        alert_system = AlertSystem(mock_db_manager)

        alert_data = {
            'title': 'Test DB',
            'message': 'Test message',
            'severity': 'info',
            'timestamp': '2024-01-01T00:00:00'
        }

        with patch.object(mock_db_manager, 'execute_update') as mock_execute:
            alert_system._save_alert_to_db(alert_data)

            # Проверяем, что был выполнен INSERT
            assert mock_execute.call_count >= 1

    def test_get_recent_alerts(self, mock_db_manager):
        """Тест получения последних оповещений"""
        alert_system = AlertSystem(mock_db_manager)

        # Создаем тестовые данные
        test_alerts = pd.DataFrame({
            'title': ['Alert 1', 'Alert 2'],
            'message': ['Message 1', 'Message 2'],
            'severity': ['warning', 'error'],
            'created_at': pd.date_range('2024-01-01', periods=2)
        })

        mock_db_manager.execute_query.return_value = test_alerts

        alerts = alert_system.get_recent_alerts(days_back=7)

        assert not alerts.empty
        assert len(alerts) == 2
        assert 'title' in alerts.columns
        assert 'severity' in alerts.columns