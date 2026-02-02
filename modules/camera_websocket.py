"""
Модуль для работы с камерой через WebSocket (rtsp-relay proxy)
"""
import cv2
import threading
import time
import numpy as np
from typing import Optional
import websocket
import io
import struct


class WebSocketCameraCapture:
    """Класс для захвата потоков камеры через WebSocket"""
    
    def __init__(self, ws_url: str = "ws://localhost:4001", 
                 channel1_endpoint: str = "/major", 
                 channel2_endpoint: str = "/minor"):
        """
        Инициализация захвата камеры через WebSocket
        
        Args:
            ws_url: Базовый URL WebSocket сервера (по умолчанию ws://localhost:4001)
            channel1_endpoint: Эндпоинт для канала 1 (по умолчанию /major)
            channel2_endpoint: Эндпоинт для канала 2 (по умолчанию /minor)
        """
        self.ws_url = ws_url.rstrip('/')
        self.channel1_endpoint = channel1_endpoint
        self.channel2_endpoint = channel2_endpoint
        
        # Маппинг каналов на эндпоинты
        self.channel_endpoints = {
            1: channel1_endpoint,
            2: channel2_endpoint
        }
        
        # Словарь для хранения кадров и потоков
        self.frames = {}
        self.locks = {}
        self.ws_connections = {}
        self.threads = {}
        self.running = False
        
        # Буферы для накопления данных
        self.buffers = {}
    
    def _create_ws_url(self, channel: int) -> str:
        """
        Создать WebSocket URL для указанного канала
        
        Args:
            channel: Номер канала (1 или 2)
        
        Returns:
            WebSocket URL
        """
        endpoint = self.channel_endpoints.get(channel, self.channel1_endpoint)
        return f"{self.ws_url}{endpoint}"
    
    def _decode_frame_from_websocket(self, data: bytes) -> Optional[np.ndarray]:
        """
        Декодировать кадр из данных WebSocket
        
        rtsp-relay обычно отправляет данные в формате:
        - MJPEG (JPEG кадры)
        - H264 (нужен декодер)
        
        Args:
            data: Бинарные данные из WebSocket
        
        Returns:
            Декодированный кадр или None
        """
        try:
            # Пробуем декодировать как JPEG (MJPEG поток)
            # rtsp-relay часто использует MJPEG для простоты
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is not None and frame.size > 0:
                return frame
            
            # Если не получилось как JPEG, пробуем другие форматы
            # Можно добавить поддержку H264 через ffmpeg-python или opencv
            return None
            
        except Exception as e:
            return None
    
    def _capture_stream(self, channel: int):
        """Захват потока для указанного канала через WebSocket"""
        ws_url = self._create_ws_url(channel)
        
        consecutive_errors = 0
        max_errors = 10
        
        def on_message(ws, message):
            """Обработчик входящих сообщений"""
            nonlocal consecutive_errors
            
            try:
                # Декодируем кадр из данных
                frame = self._decode_frame_from_websocket(message)
                
                if frame is not None and frame.size > 0:
                    # Валидация кадра
                    h, w = frame.shape[:2]
                    if h > 0 and w > 0 and h < 10000 and w < 10000:
                        mean_val = np.mean(frame)
                        if 5 < mean_val < 250:  # Нормальные значения
                            consecutive_errors = 0
                            with self.locks[channel]:
                                self.frames[channel] = frame.copy()
                        else:
                            consecutive_errors += 1
                    else:
                        consecutive_errors += 1
                else:
                    consecutive_errors += 1
                    
            except Exception as e:
                consecutive_errors += 1
        
        def on_error(ws, error):
            """Обработчик ошибок"""
            nonlocal consecutive_errors
            consecutive_errors += 1
        
        def on_close(ws, close_status_code, close_msg):
            """Обработчик закрытия соединения"""
            pass
        
        def on_open(ws):
            """Обработчик открытия соединения"""
            pass
        
        while self.running:
            try:
                # Создаем WebSocket соединение
                ws = websocket.WebSocketApp(
                    ws_url,
                    on_message=on_message,
                    on_error=on_error,
                    on_close=on_close,
                    on_open=on_open
                )
                
                self.ws_connections[channel] = ws
                
                # Запускаем WebSocket в отдельном потоке
                ws.run_forever()
                
                # Если соединение закрылось, ждем и переподключаемся
                if self.running:
                    time.sleep(2)
                    consecutive_errors = 0
                    
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors > max_errors:
                    time.sleep(5)  # Дольше ждем при множественных ошибках
                    consecutive_errors = 0
                else:
                    time.sleep(1)
    
    def start_capture(self, channels: list = [1, 2]):
        """
        Запустить захват для указанных каналов
        
        Args:
            channels: Список каналов для захвата (по умолчанию [1, 2])
        """
        if self.running:
            return
        
        self.running = True
        
        # Инициализируем структуры для каждого канала
        for channel in channels:
            self.frames[channel] = None
            self.locks[channel] = threading.Lock()
            self.buffers[channel] = bytearray()
            
            # Запускаем поток захвата
            thread = threading.Thread(target=self._capture_stream, args=(channel,), daemon=True)
            self.threads[channel] = thread
            thread.start()
        
        # Даем время на подключение
        time.sleep(3)
    
    def stop_capture(self):
        """Остановить захват всех потоков"""
        self.running = False
        
        # Закрываем все WebSocket соединения
        for ws in self.ws_connections.values():
            if ws is not None:
                try:
                    ws.close()
                except:
                    pass
        
        # Ждем завершения потоков
        for thread in self.threads.values():
            if thread.is_alive():
                thread.join(timeout=2)
        
        self.ws_connections.clear()
        self.threads.clear()
        self.buffers.clear()
    
    def get_frame(self, channel: int, convert_to_rgb: bool = False) -> Optional[np.ndarray]:
        """
        Получить последний кадр из указанного канала
        
        Args:
            channel: Номер канала
            convert_to_rgb: Конвертировать BGR в RGB (для Gradio)
        
        Returns:
            Кадр или None если кадр недоступен
        """
        if channel not in self.locks:
            return None
        
        with self.locks[channel]:
            if self.frames[channel] is not None:
                frame = self.frames[channel].copy()
                if convert_to_rgb:
                    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return frame
        return None
    
    def get_frames(self, channels: list = None, convert_to_rgb: bool = False) -> dict:
        """
        Получить кадры из нескольких каналов
        
        Args:
            channels: Список каналов (если None, возвращает все доступные)
            convert_to_rgb: Конвертировать BGR в RGB
        
        Returns:
            Словарь {channel: frame}
        """
        if channels is None:
            channels = list(self.frames.keys())
        
        result = {}
        for channel in channels:
            frame = self.get_frame(channel, convert_to_rgb)
            if frame is not None:
                result[channel] = frame
        
        return result
    
    def is_frame_available(self, channel: int) -> bool:
        """Проверить, доступен ли кадр для указанного канала"""
        if channel not in self.locks:
            return False
        with self.locks[channel]:
            return self.frames[channel] is not None


def create_camera_capture(ws_url: str = "ws://localhost:4001",
                          channel1_endpoint: str = "/major",
                          channel2_endpoint: str = "/minor") -> WebSocketCameraCapture:
    """
    Создать экземпляр WebSocketCameraCapture с настройками по умолчанию
    
    Args:
        ws_url: Базовый URL WebSocket сервера
        channel1_endpoint: Эндпоинт для канала 1
        channel2_endpoint: Эндпоинт для канала 2
    
    Returns:
        Экземпляр WebSocketCameraCapture
    """
    return WebSocketCameraCapture(ws_url, channel1_endpoint, channel2_endpoint)

