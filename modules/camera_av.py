"""
Альтернативная реализация с использованием PyAV для декодирования MPEG1 потока
"""
import cv2
import threading
import time
import numpy as np
from typing import Optional
import io

try:
    import websocket
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False
    print("⚠️ websocket-client не установлен. Установите: pip install websocket-client")

try:
    import av
    AV_AVAILABLE = True
except ImportError:
    AV_AVAILABLE = False
    print("⚠️ PyAV (av) не установлен. Установите: pip install av")


class WebSocketStreamBuffer:
    """Буфер для хранения данных из WebSocket, который можно использовать как file-like объект"""
    def __init__(self):
        self.buffer = io.BytesIO()
        self.lock = threading.Lock()
        self.closed = False
    
    def write(self, data):
        """Записать данные в буфер"""
        if self.closed:
            return
        with self.lock:
            pos = self.buffer.tell()
            self.buffer.seek(0, 2)  # Переместиться в конец
            self.buffer.write(data)
            self.buffer.seek(pos)  # Вернуться на прежнюю позицию
    
    def read(self, size=-1):
        """Прочитать данные из буфера"""
        with self.lock:
            return self.buffer.read(size)
    
    def seek(self, pos, whence=0):
        """Переместить позицию в буфере"""
        with self.lock:
            return self.buffer.seek(pos, whence)
    
    def tell(self):
        """Получить текущую позицию"""
        with self.lock:
            return self.buffer.tell()
    
    def close(self):
        """Закрыть буфер"""
        self.closed = True
        with self.lock:
            self.buffer.close()


class RTSPCameraCaptureAV:
    """Класс для захвата RTSP потоков через WebSocket с использованием PyAV"""
    
    def __init__(self, ws_url: str = "ws://localhost:4001",
                 channel1_endpoint: str = "/major",
                 channel2_endpoint: str = "/minor"):
        """
        Инициализация захвата камеры через WebSocket с PyAV
        
        Args:
            ws_url: Базовый URL WebSocket сервера
            channel1_endpoint: Эндпоинт для канала 1
            channel2_endpoint: Эндпоинт для канала 2
        """
        if not WEBSOCKET_AVAILABLE:
            raise ImportError("websocket-client не установлен")
        if not AV_AVAILABLE:
            raise ImportError("PyAV (av) не установлен")
        
        self.ws_url = ws_url.rstrip('/')
        self.channel1_endpoint = channel1_endpoint
        self.channel2_endpoint = channel2_endpoint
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
        
        # Буферы для каждого канала
        self.buffers = {}
        self.av_containers = {}
        self.av_threads = {}
    
    def _capture_stream_websocket(self, channel: int):
        """Захват потока через WebSocket с использованием PyAV"""
        ws_url = f"{self.ws_url}{self.channel_endpoints[channel]}"
        
        # Создаем буфер для этого канала
        buffer = WebSocketStreamBuffer()
        self.buffers[channel] = buffer
        
        consecutive_errors = 0
        max_errors = 10
        
        def on_message(ws, message):
            nonlocal consecutive_errors
            
            try:
                # Проверяем тип сообщения
                if isinstance(message, str):
                    return
                
                # Записываем данные в буфер
                buffer.write(message)
                
                consecutive_errors = 0
                
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors > max_errors:
                    print(f"[WebSocket AV] Слишком много ошибок на канале {channel}, переподключение...")
                    ws.close()
        
        def on_error(ws, error):
            nonlocal consecutive_errors
            consecutive_errors += 1
            print(f"[WebSocket AV] Ошибка на канале {channel}: {error}")
        
        def on_close(ws, close_status_code, close_msg):
            print(f"[WebSocket AV] Соединение закрыто (канал {channel}): {close_status_code}")
            buffer.close()
        
        def on_open(ws):
            print(f"[WebSocket AV] Подключено к {ws_url} (канал {channel})")
            
            # Запускаем поток для декодирования с помощью PyAV
            def decode_frames():
                try:
                    # Открываем контейнер из буфера
                    # PyAV может работать с file-like объектами
                    container = av.open(buffer, format='mpegts', mode='r')
                    
                    print(f"[WebSocket AV] Контейнер открыт для канала {channel}")
                    
                    # Декодируем видео поток
                    video_stream = None
                    for stream in container.streams:
                        if stream.type == 'video':
                            video_stream = stream
                            break
                    
                    if video_stream is None:
                        print(f"[WebSocket AV] Видео поток не найден для канала {channel}")
                        return
                    
                    print(f"[WebSocket AV] Найден видео поток: {video_stream.codec.name}, {video_stream.width}x{video_stream.height}")
                    
                    frame_count = 0
                    
                    for packet in container.demux(video_stream):
                        for frame in packet.decode():
                            # Конвертируем кадр в numpy array (BGR для OpenCV)
                            img = frame.to_ndarray(format='bgr24')
                            
                            # Сохраняем кадр
                            with self.locks[channel]:
                                self.frames[channel] = img.copy()
                            
                            frame_count += 1
                            if frame_count % 30 == 0:
                                print(f"[WebSocket AV] Обработано кадров для канала {channel}: {frame_count}")
                            
                            # Небольшая задержка для контроля FPS
                            time.sleep(0.033)  # ~30 FPS
                
                except Exception as e:
                    print(f"[WebSocket AV] Ошибка декодирования для канала {channel}: {e}")
                    import traceback
                    traceback.print_exc()
            
            # Запускаем поток декодирования
            decode_thread = threading.Thread(target=decode_frames, daemon=True)
            decode_thread.start()
            self.av_threads[channel] = decode_thread
        
        # Подключаемся к WebSocket
        while self.running and consecutive_errors < max_errors:
            try:
                ws = websocket.WebSocketApp(
                    ws_url,
                    on_message=on_message,
                    on_error=on_error,
                    on_close=on_close,
                    on_open=on_open
                )
                
                self.ws_connections[channel] = ws
                ws.run_forever()
                
                # Если соединение закрыто, ждем перед переподключением
                if self.running:
                    time.sleep(2)
                    consecutive_errors = 0
                    
            except Exception as e:
                consecutive_errors += 1
                print(f"[WebSocket AV] Ошибка подключения (канал {channel}): {e}")
                if self.running:
                    time.sleep(2)
    
    def start_capture(self, channels: list = [1, 2]):
        """Запустить захват для указанных каналов"""
        if self.running:
            return
        
        self.running = True
        
        # Инициализируем структуры для каждого канала
        for channel in channels:
            self.frames[channel] = None
            self.locks[channel] = threading.Lock()
            self.buffers[channel] = WebSocketStreamBuffer()
            
            # Запускаем поток захвата
            thread = threading.Thread(target=self._capture_stream_websocket, args=(channel,), daemon=True)
            self.threads[channel] = thread
            thread.start()
        
        # Даем время на подключение
        time.sleep(3)
    
    def stop_capture(self):
        """Остановить захват всех потоков"""
        self.running = False
        
        # Закрываем WebSocket соединения
        for ws in self.ws_connections.values():
            if ws is not None:
                try:
                    ws.close()
                except:
                    pass
        self.ws_connections.clear()
        
        # Закрываем буферы
        for buffer in self.buffers.values():
            if buffer is not None:
                buffer.close()
        self.buffers.clear()
        
        # Ждем завершения потоков
        for thread in self.threads.values():
            if thread.is_alive():
                thread.join(timeout=2)
        self.threads.clear()
    
    def get_frame(self, channel: int, convert_to_rgb: bool = False) -> Optional[cv2.typing.MatLike]:
        """Получить последний кадр из указанного канала"""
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
        """Получить кадры из нескольких каналов"""
        if channels is None:
            channels = list(self.frames.keys())
        
        result = {}
        for channel in channels:
            result[channel] = self.get_frame(channel, convert_to_rgb)
        
        return result

