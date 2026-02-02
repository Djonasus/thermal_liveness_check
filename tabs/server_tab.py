"""
Вкладка для управления сервером
Запускает встроенный FastAPI сервер в отдельном потоке
"""
import gradio as gr
import threading
import queue
import logging
import sys
from io import StringIO

# Импортируем встроенный сервер
try:
    from modules.server_app import app, SERVER_AVAILABLE
except ImportError:
    SERVER_AVAILABLE = False
    app = None

# Глобальные переменные
_server_thread = None
_server_running = False
_log_queue = queue.Queue()
_log_handler = None
_uvicorn_server = None


class QueueLogHandler(logging.Handler):
    """Обработчик логов, который записывает в очередь"""
    def __init__(self, log_queue):
        super().__init__()
        self.log_queue = log_queue
    
    def emit(self, record):
        try:
            msg = self.format(record)
            self.log_queue.put(msg)
        except Exception:
            pass


def run_server(port=8000):
    """Запустить сервер в текущем потоке (будет вызван в отдельном потоке)"""
    global _uvicorn_server, _log_handler
    
    if not SERVER_AVAILABLE or app is None:
        _log_queue.put("❌ Ошибка: сервер недоступен (не удалось импортировать)")
        return
    
    try:
        import uvicorn
        
        # Создаем обработчик логов
        _log_handler = QueueLogHandler(_log_queue)
        _log_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        
        # Настраиваем логирование для uvicorn и fastapi
        uvicorn_logger = logging.getLogger("uvicorn")
        uvicorn_logger.addHandler(_log_handler)
        uvicorn_logger.setLevel(logging.INFO)
        
        uvicorn_access_logger = logging.getLogger("uvicorn.access")
        uvicorn_access_logger.addHandler(_log_handler)
        uvicorn_access_logger.setLevel(logging.INFO)
        
        fastapi_logger = logging.getLogger("fastapi")
        fastapi_logger.addHandler(_log_handler)
        fastapi_logger.setLevel(logging.INFO)
        
        _log_queue.put(f"🚀 Запуск сервера на порту {port}...")
        _log_queue.put(f"📖 Документация API: http://localhost:{port}/docs")
        _log_queue.put(f"🌐 API доступен на: http://localhost:{port}")
        
        # Запускаем сервер
        config = uvicorn.Config(
            app=app,
            host="0.0.0.0",
            port=port,
            log_level="info",
            access_log=True,
        )
        _uvicorn_server = uvicorn.Server(config)
        _uvicorn_server.run()
        
    except Exception as e:
        import traceback
        error_msg = f"❌ Ошибка запуска сервера: {str(e)}\n{traceback.format_exc()}"
        _log_queue.put(error_msg)


def start_server(port=8000):
    """Запустить сервер в отдельном потоке"""
    global _server_thread, _server_running
    
    if _server_running:
        return "Сервер уже запущен", ""
    
    if not SERVER_AVAILABLE:
        return "❌ Ошибка: сервер недоступен (не удалось импортировать)", ""
    
    try:
        _server_running = True
        _server_thread = threading.Thread(
            target=run_server,
            args=(int(port),),
            daemon=True
        )
        _server_thread.start()
        
        # Ждем немного, чтобы сервер успел запуститься
        import time
        time.sleep(1)
        
        return f"✅ Сервер запущен на порту {port}\nПоток: {_server_thread.name}", ""
        
    except Exception as e:
        _server_running = False
        return f"❌ Ошибка запуска сервера: {str(e)}", ""


def stop_server():
    """Остановить сервер"""
    global _server_thread, _server_running, _uvicorn_server
    
    if not _server_running:
        return "Сервер не запущен", ""
    
    try:
        if _uvicorn_server:
            _uvicorn_server.should_exit = True
        
        # Ждем завершения потока
        if _server_thread and _server_thread.is_alive():
            _server_thread.join(timeout=5)
        
        _server_running = False
        _log_queue.put("✅ Сервер остановлен")
        return "✅ Сервер остановлен", ""
        
    except Exception as e:
        return f"❌ Ошибка остановки сервера: {str(e)}", ""


def get_logs():
    """Получить логи из очереди"""
    logs = []
    try:
        while True:
            log = _log_queue.get_nowait()
            logs.append(log)
    except queue.Empty:
        pass
    
    return "\n".join(logs) if logs else ""


def create_server_tab():
    """
    Создать вкладку для управления сервером
    
    Returns:
        Gradio компоненты для вкладки
    """
    with gr.Column():
        gr.Markdown("### Управление сервером")
        gr.Markdown("Запустите встроенный сервер аутентификации по лицу в отдельном потоке")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Управление")
                if not SERVER_AVAILABLE:
                    gr.Markdown("⚠️ **Внимание:** Сервер недоступен. Проверьте, что файл `server/main.py` существует.")
                
                port_input = gr.Number(
                    value=8000,
                    minimum=1024,
                    maximum=65535,
                    step=1,
                    label="Порт сервера"
                )
                
                with gr.Row():
                    start_btn = gr.Button("Запустить сервер", variant="primary", interactive=SERVER_AVAILABLE)
                    stop_btn = gr.Button("Остановить сервер", variant="stop")
                
                status_output = gr.Textbox(
                    label="Статус",
                    lines=3,
                    interactive=False
                )
            
            with gr.Column():
                gr.Markdown("#### Логи сервера")
                logs_output = gr.Textbox(
                    label="Вывод сервера",
                    lines=20,
                    interactive=False,
                    max_lines=50
                )
                
                refresh_logs_btn = gr.Button("Обновить логи")
        
        # Обработчики событий
        def start_server_wrapper(port):
            status, _ = start_server(int(port))
            logs = get_logs()
            return status, logs
        
        def stop_server_wrapper():
            status, _ = stop_server()
            logs = get_logs()
            return status, logs
        
        def refresh_logs():
            logs = get_logs()
            return logs
        
        start_btn.click(
            fn=start_server_wrapper,
            inputs=[port_input],
            outputs=[status_output, logs_output]
        )
        
        stop_btn.click(
            fn=stop_server_wrapper,
            inputs=None,
            outputs=[status_output, logs_output]
        )
        
        refresh_logs_btn.click(
            fn=refresh_logs,
            inputs=None,
            outputs=logs_output
        )

