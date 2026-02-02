"""
Модуль для встроенного сервера аутентификации
Импортирует и предоставляет доступ к FastAPI приложению
"""
import sys
import os
from pathlib import Path
import importlib.util

# Определяем путь к серверу
base_dir = Path(__file__).parent.parent
server_dir = base_dir / "server"
server_main_path = server_dir / "main.py"

# Импортируем app из сервера
SERVER_AVAILABLE = False
app = None

if server_main_path.exists():
    try:
        # Используем importlib для загрузки модуля
        spec = importlib.util.spec_from_file_location("server_main", server_main_path)
        if spec and spec.loader:
            server_main = importlib.util.module_from_spec(spec)
            # Устанавливаем правильный путь для импортов в сервере
            sys.path.insert(0, str(server_dir))
            spec.loader.exec_module(server_main)
            app = server_main.app
            SERVER_AVAILABLE = True
    except Exception as e:
        print(f"Ошибка импорта сервера: {e}")
        SERVER_AVAILABLE = False
        app = None
else:
    print(f"Файл сервера не найден: {server_main_path}")

