"""
Модуль для работы с камерой через WebSocket (rtsp-relay proxy)
Поддерживает подключение к WebSocket серверу вместо прямого RTSP
"""
import cv2
import threading
import time
import numpy as np
from typing import Optional

try:
    import websocket
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False
    print("⚠️ websocket-client не установлен. Установите: pip install websocket-client")

try:
    import av
    import io
    AV_AVAILABLE = True
except ImportError:
    AV_AVAILABLE = False
    print("⚠️ PyAV (av) не установлен. Установите: pip install av")


class WebSocketStreamBuffer:
    """Буфер для хранения данных из WebSocket, который можно использовать как file-like объект для PyAV"""
    def __init__(self):
        self.buffer = io.BytesIO()
        self.lock = threading.Lock()
        self.closed = False
        self.eof = False
    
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
            if size == -1:
                # Читаем все доступные данные
                data = self.buffer.read()
                self.buffer.seek(0)
                self.buffer.truncate(0)
                return data
            else:
                return self.buffer.read(size)
    
    def seek(self, pos, whence=0):
        """Переместить позицию в буфере"""
        with self.lock:
            return self.buffer.seek(pos, whence)
    
    def tell(self):
        """Получить текущую позицию (размер буфера)"""
        with self.lock:
            pos = self.buffer.tell()
            self.buffer.seek(0, 2)  # Переместиться в конец
            size = self.buffer.tell()
            self.buffer.seek(pos)  # Вернуться на прежнюю позицию
            return size
    
    def close(self):
        """Закрыть буфер"""
        self.closed = True
        self.eof = True
        with self.lock:
            if not self.buffer.closed:
                self.buffer.close()


class RTSPCameraCapture:
    """Класс для захвата RTSP потоков с камеры"""
    
    def __init__(self, login: str = None, password: str = None, ip_address: str = None, port: str = None, 
                 channel1_subtype: int = 1, channel2_subtype: int = 1,
                 ws_url: str = "ws://localhost:4001",
                 channel1_endpoint: str = "/major",
                 channel2_endpoint: str = "/minor",
                 use_websocket: bool = True):
        """
        Инициализация захвата камеры
        
        Args:
            login: Логин для доступа к камере (для RTSP, не используется при use_websocket=True)
            password: Пароль для доступа к камере (для RTSP, не используется при use_websocket=True)
            ip_address: IP адрес камеры (для RTSP, не используется при use_websocket=True)
            port: Порт RTSP (для RTSP, не используется при use_websocket=True)
            channel1_subtype: Subtype для канала 1 (для RTSP, не используется при use_websocket=True)
            channel2_subtype: Subtype для канала 2 (для RTSP, не используется при use_websocket=True)
            ws_url: Базовый URL WebSocket сервера (по умолчанию ws://localhost:4001)
            channel1_endpoint: Эндпоинт для канала 1 (по умолчанию /major)
            channel2_endpoint: Эндпоинт для канала 2 (по умолчанию /minor)
            use_websocket: Использовать WebSocket вместо RTSP (по умолчанию True)
        """
        self.use_websocket = use_websocket and WEBSOCKET_AVAILABLE
        
        if self.use_websocket:
            # WebSocket режим
            self.ws_url = ws_url.rstrip('/')
            self.channel1_endpoint = channel1_endpoint
            self.channel2_endpoint = channel2_endpoint
            self.channel_endpoints = {
                1: channel1_endpoint,
                2: channel2_endpoint
            }
            self.ws_connections = {}
            self.buffers = {}
        else:
            # RTSP режим (старый код)
            self.login = login or 'admin'
            self.password = password or 'A96IW2Ud'
            self.ip_address = ip_address or '192.168.1.108'
            self.port = port or "554"
            self.channel1_subtype = channel1_subtype
            self.channel2_subtype = channel2_subtype
            self.streams = {}
        
        # Словарь для хранения кадров и потоков
        self.frames = {}
        self.locks = {}
        self.threads = {}
        self.running = False
        
        # Временные метки кадров для синхронизации
        self.frame_timestamps = {}
    
    def _create_rtsp_url(self, channel: int, subtype: int = None) -> str:
        """
        Создать RTSP URL для указанного канала
        
        Для канала 1 используем subtype=1 (подпоток) для избежания искажений
        Для канала 2 используем subtype=1 (подпоток)
        """
        if subtype is None:
            # Используем настройки из __init__ для каждого канала
            # subtype=0 (основной поток) может быть слишком высокого разрешения
            # subtype=1 (подпоток) более стабилен
            if channel == 1:
                subtype = self.channel1_subtype
            elif channel == 2:
                subtype = self.channel2_subtype
            else:
                subtype = 1  # По умолчанию подпоток
        return f"rtsp://{self.login}:{self.password}@{self.ip_address}:{self.port}/cam/realmonitor?channel={channel}&subtype={subtype}"
    
    def _decode_frame_from_websocket(self, data: bytes) -> Optional[np.ndarray]:
        """Декодировать кадр из данных WebSocket"""
        try:
            # Проверяем, что данные не пустые
            if not data or len(data) < 100:
                return None
            
            # Проверяем JPEG маркеры
            if len(data) < 4:
                return None
            
            # Должен начинаться с FF D8 и заканчиваться FF D9
            if data[0] != 0xFF or data[1] != 0xD8:
                return None
            
            if data[-2] != 0xFF or data[-1] != 0xD9:
                # JPEG без правильного окончания - пробуем найти конец
                end_idx = data.find(b'\xff\xd9')
                if end_idx == -1:
                    return None
                data = data[:end_idx + 2]
            
            # Подавляем предупреждения OpenCV о поврежденных JPEG
            import warnings
            import os
            import sys
            
            # Временно перенаправляем stderr для подавления сообщений OpenCV
            null_device = 'nul' if os.name == 'nt' else '/dev/null'
            original_stderr = sys.stderr
            
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    
                    # Перенаправляем stderr во время декодирования
                    with open(null_device, 'w') as null_file:
                        sys.stderr = null_file
                        
                        # Декодируем JPEG
                        nparr = np.frombuffer(data, np.uint8)
                        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        
                        # Восстанавливаем stderr
                        sys.stderr = original_stderr
                        
                        if frame is not None and frame.size > 0:
                            return frame
            except Exception:
                sys.stderr = original_stderr
                return None
            finally:
                sys.stderr = original_stderr
            
            return None
        except Exception as e:
            return None
    
    # Метод _read_ffmpeg_frames удален - теперь используется PyAV
    def _old_read_ffmpeg_frames_DELETED(self, channel: int, ffmpeg_process, frame_count_ref):
        """Читать декодированные кадры из ffmpeg в отдельном потоке"""
        import subprocess
        import select
        import sys
        
        # Пробуем разные разрешения (rtsp-relay может использовать разные)
        resolutions = [(704, 576), (640, 480), (1920, 1080), (1280, 720), (352, 288)]
        current_resolution = None
        
        consecutive_errors = 0
        total_bytes_read = 0
        
        print(f"[WebSocket] Поток чтения ffmpeg запущен для канала {channel}")
        
        # Счетчик итераций для отладки
        iteration_count = 0
        
        while self.running and ffmpeg_process and ffmpeg_process.poll() is None:
            try:
                iteration_count += 1
                
                # Проверяем, есть ли данные для чтения
                if ffmpeg_process.stdout is None:
                    if iteration_count % 100 == 0:
                        print(f"[WebSocket] ffmpeg.stdout is None для канала {channel}")
                    time.sleep(0.1)
                    continue
                
                # Пробуем определить разрешение, читая заголовок
                if current_resolution is None:
                    # Читаем небольшой буфер для определения разрешения
                    if iteration_count % 50 == 0:
                        print(f"[WebSocket] Пытаемся определить разрешение для канала {channel}, итерация {iteration_count}")
                    
                    test_data = ffmpeg_process.stdout.read(1024 * 1024)  # 1MB для теста
                    if len(test_data) == 0:
                        if iteration_count % 50 == 0:
                            print(f"[WebSocket] Нет данных для определения разрешения (канал {channel})")
                        time.sleep(0.1)
                        continue
                    
                    total_bytes_read += len(test_data)
                    print(f"[WebSocket] Прочитано {len(test_data)} байт из ffmpeg (канал {channel}), всего: {total_bytes_read}")
                    
                    # Пробуем разные разрешения
                    for width, height in resolutions:
                        frame_size = width * height * 3
                        if len(test_data) >= frame_size:
                            # Берем первый кадр из буфера
                            frame_data = test_data[:frame_size]
                            frame = np.frombuffer(frame_data, dtype=np.uint8)
                            frame = frame.reshape((height, width, 3))
                            
                            # Проверяем валидность кадра
                            mean_val = np.mean(frame)
                            std_val = np.std(frame)
                            
                            # Более мягкая проверка - просто проверяем, что это не пустой кадр
                            if mean_val > 1 and std_val > 1:
                                current_resolution = (width, height)
                                print(f"[WebSocket] Определено разрешение для канала {channel}: {width}x{height}, mean={mean_val:.2f}, std={std_val:.2f}")
                                # Сохраняем первый кадр
                                with self.locks[channel]:
                                    self.frames[channel] = frame.copy()
                                frame_count_ref[0] += 1
                                
                                # Остаток данных используем для следующего кадра
                                remaining_data = test_data[frame_size:]
                                if len(remaining_data) >= frame_size:
                                    frame_data2 = remaining_data[:frame_size]
                                    frame2 = np.frombuffer(frame_data2, dtype=np.uint8)
                                    frame2 = frame2.reshape((height, width, 3))
                                    with self.locks[channel]:
                                        self.frames[channel] = frame2.copy()
                                break
                    
                    if current_resolution is None:
                        # Не удалось определить разрешение - пробуем еще раз
                        if iteration_count % 50 == 0:
                            print(f"[WebSocket] Не удалось определить разрешение для канала {channel}, прочитано {len(test_data)} байт")
                            # Выводим первые байты для анализа
                            if len(test_data) > 0:
                                print(f"[WebSocket] Первые 50 байт: {test_data[:50].hex()}")
                        time.sleep(0.1)
                        continue
                else:
                    # Читаем кадры с известным разрешением
                    width, height = current_resolution
                    frame_size = width * height * 3
                    
                    # Пробуем прочитать кадр (может быть частично)
                    frame_data = ffmpeg_process.stdout.read(frame_size)
                    
                    if len(frame_data) == frame_size:
                        frame = np.frombuffer(frame_data, dtype=np.uint8)
                        frame = frame.reshape((height, width, 3))
                        
                        # Валидация (более мягкая)
                        mean_val = np.mean(frame)
                        std_val = np.std(frame)
                        if mean_val > 1 and std_val > 1:  # Проверяем, что не пустой и не однотонный кадр
                            consecutive_errors = 0
                            with self.locks[channel]:
                                self.frames[channel] = frame.copy()
                                # Отладка: проверяем, что кадр действительно сохранен
                                if frame_count_ref[0] == 0:
                                    print(f"[WebSocket] Первый кадр сохранен для канала {channel}, размер: {frame.shape}")
                            frame_count_ref[0] += 1
                            
                            # Периодически выводим статистику
                            if frame_count_ref[0] % 30 == 0:  # Каждые 30 кадров
                                print(f"[WebSocket] Обработано кадров для канала {channel}: {frame_count_ref[0]}")
                                # Проверяем, что кадр действительно в self.frames
                                with self.locks[channel]:
                                    if self.frames[channel] is not None:
                                        print(f"[WebSocket] Кадр в self.frames[{channel}]: {self.frames[channel].shape}")
                                    else:
                                        print(f"[WebSocket] ВНИМАНИЕ: self.frames[{channel}] = None!")
                        else:
                            consecutive_errors += 1
                            if consecutive_errors % 10 == 0:
                                print(f"[WebSocket] Пропущен невалидный кадр (канал {channel}): mean={mean_val:.2f}, std={std_val:.2f}")
                    elif len(frame_data) > 0:
                        # Неполный кадр - возможно разрешение изменилось или данные еще не готовы
                        # Пробуем дочитать остаток
                        remaining = frame_size - len(frame_data)
                        additional_data = ffmpeg_process.stdout.read(remaining)
                        if len(additional_data) == remaining:
                            # Теперь у нас полный кадр
                            full_frame_data = frame_data + additional_data
                            frame = np.frombuffer(full_frame_data, dtype=np.uint8)
                            frame = frame.reshape((height, width, 3))
                            mean_val = np.mean(frame)
                            std_val = np.std(frame)
                            if mean_val > 1 and std_val > 1:
                                with self.locks[channel]:
                                    self.frames[channel] = frame.copy()
                                frame_count_ref[0] += 1
                        else:
                            # Все еще неполный - возможно разрешение изменилось
                            print(f"[WebSocket] Неполный кадр: получено {len(frame_data)} из {frame_size} байт (канал {channel})")
                            current_resolution = None  # Переопределяем разрешение
                            consecutive_errors += 1
                    else:
                        # Нет данных - ждем
                        time.sleep(0.01)
                        consecutive_errors += 1
                        if consecutive_errors % 100 == 0:
                            print(f"[WebSocket] Нет данных из ffmpeg (канал {channel}), ошибок подряд: {consecutive_errors}")
                        
            except Exception as e:
                consecutive_errors += 1
                print(f"[WebSocket] Ошибка чтения из ffmpeg (канал {channel}): {e}")
                if consecutive_errors > 10:
                    current_resolution = None  # Сбрасываем разрешение при ошибках
                    consecutive_errors = 0
                time.sleep(0.1)
    
    def _capture_stream_websocket(self, channel: int):
        """Захват потока через WebSocket с использованием PyAV"""
        if not AV_AVAILABLE:
            print(f"[WebSocket] PyAV не доступен для канала {channel}")
            return
        
        ws_url = f"{self.ws_url}{self.channel_endpoints[channel]}"
        
        # Создаем буфер для этого канала
        buffer = WebSocketStreamBuffer()
        self.buffers[channel] = buffer
        
        consecutive_errors = 0
        max_errors = 10
        decode_thread = None
        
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
            nonlocal decode_thread
            print(f"[WebSocket AV] Подключено к {ws_url} (канал {channel})")
            
            # Запускаем поток для декодирования с помощью PyAV
            def decode_frames():
                retry_count = 0
                max_retries = 5
                
                while self.running and retry_count < max_retries:
                    try:
                        # Ждем, пока в буфере накопится достаточно данных
                        print(f"[WebSocket AV] Ожидание данных в буфере для канала {channel}...")
                        wait_count = 0
                        max_wait = 60  # Максимум 30 секунд ожидания
                        
                        while self.running and not buffer.closed and wait_count < max_wait:
                            buffer_size = buffer.tell()  # Используем метод tell() для получения размера
                            
                            if buffer_size > 1024 * 10:  # Ждем минимум 10KB данных
                                print(f"[WebSocket AV] В буфере {buffer_size} байт для канала {channel}, пробуем открыть контейнер")
                                break
                            
                            wait_count += 1
                            if wait_count % 10 == 0:
                                print(f"[WebSocket AV] Ожидание данных... (канал {channel}, размер буфера: {buffer_size} байт, попытка {retry_count + 1}/{max_retries})")
                            time.sleep(0.5)
                        
                        if buffer.closed or not self.running:
                            print(f"[WebSocket AV] Буфер закрыт или остановлен для канала {channel}")
                            return
                        
                        if wait_count >= max_wait:
                            print(f"[WebSocket AV] Таймаут ожидания данных для канала {channel}")
                            retry_count += 1
                            if retry_count < max_retries:
                                print(f"[WebSocket AV] Повторная попытка {retry_count + 1}/{max_retries} для канала {channel}")
                                time.sleep(2)
                                continue
                            else:
                                print(f"[WebSocket AV] Превышено максимальное количество попыток для канала {channel}")
                                return
                        
                        # Пробуем разные форматы
                        formats_to_try = ['mpegts', 'mpeg1video', 'mpeg']
                        
                        container = None
                        last_error = None
                        
                        for fmt in formats_to_try:
                            try:
                                # Открываем контейнер из буфера
                                # PyAV может работать с file-like объектами
                                buffer.seek(0)  # Сбрасываем позицию
                                
                                # Пробуем открыть контейнер
                                container = av.open(buffer, format=fmt, mode='r', options={'fflags': 'nobuffer'})
                                
                                # Проверяем, что контейнер действительно открыт
                                if container is not None:
                                    # Пробуем прочитать метаданные
                                    try:
                                        _ = container.streams
                                        print(f"[WebSocket AV] Контейнер открыт для канала {channel} с форматом '{fmt}'")
                                        break
                                    except:
                                        container.close()
                                        container = None
                                        continue
                                
                            except av.AVError as e:
                                last_error = f"AVError с форматом '{fmt}': {e}"
                                if container:
                                    try:
                                        container.close()
                                    except:
                                        pass
                                container = None
                                print(f"[WebSocket AV] Не удалось открыть с форматом '{fmt}': {e}")
                                continue
                            except Exception as e:
                                last_error = f"Ошибка с форматом '{fmt}': {e}"
                                if container:
                                    try:
                                        container.close()
                                    except:
                                        pass
                                container = None
                                print(f"[WebSocket AV] Исключение при открытии формата '{fmt}': {e}")
                                import traceback
                                traceback.print_exc()
                                continue
                        
                        if container is None:
                            print(f"[WebSocket AV] Не удалось открыть контейнер для канала {channel}. Последняя ошибка: {last_error}")
                            # Выводим информацию о буфере для отладки
                            buffer_size = buffer.tell()
                            if buffer_size > 0:
                                buffer.seek(0)
                                first_bytes = buffer.read(min(50, buffer_size))
                                print(f"[WebSocket AV] Первые байты буфера: {first_bytes.hex()}")
                                buffer.seek(0)  # Возвращаем позицию
                            
                            # Повторная попытка
                            retry_count += 1
                            if retry_count < max_retries:
                                print(f"[WebSocket AV] Повторная попытка открыть контейнер для канала {channel} ({retry_count + 1}/{max_retries})")
                                time.sleep(2)
                                continue
                            else:
                                print(f"[WebSocket AV] Превышено максимальное количество попыток открыть контейнер для канала {channel}")
                                return
                        
                        # Декодируем видео поток
                        video_stream = None
                        for stream in container.streams:
                            if stream.type == 'video':
                                video_stream = stream
                                break
                        
                        if video_stream is None:
                            print(f"[WebSocket AV] Видео поток не найден для канала {channel}")
                            container.close()
                            return
                        
                        print(f"[WebSocket AV] Найден видео поток: {video_stream.codec.name}, {video_stream.width}x{video_stream.height}")
                        
                        frame_count = 0
                        
                        while self.running and not buffer.closed:
                            try:
                                # Демультиплексируем пакеты
                                for packet in container.demux(video_stream):
                                    if not self.running or buffer.closed:
                                        break
                                    
                                    # Декодируем кадры из пакета
                                    for frame in packet.decode():
                                        if not self.running or buffer.closed:
                                            break
                                        
                                        # Конвертируем кадр в numpy array (BGR для OpenCV)
                                        img = frame.to_ndarray(format='bgr24')
                                        
                                        # Сохраняем кадр с временной меткой для синхронизации
                                        current_time = time.time()
                                        with self.locks[channel]:
                                            self.frames[channel] = img.copy()
                                            self.frame_timestamps[channel] = current_time
                                        
                                        frame_count += 1
                                        if frame_count % 30 == 0:
                                            print(f"[WebSocket AV] Обработано кадров для канала {channel}: {frame_count}")
                                        
                                        # Небольшая задержка для контроля FPS
                                        time.sleep(0.033)  # ~30 FPS
                                        
                                        # Сбрасываем счетчик повторов при успешной обработке
                                        retry_count = 0
                                
                                # Если нет новых пакетов, ждем немного
                                if not self.running or buffer.closed:
                                    break
                                time.sleep(0.01)
                                
                            except av.AVError as e:
                                # Ошибка декодирования - возможно, буфер пуст или данные неполные
                                error_str = str(e)
                                if "End of file" in error_str or "Invalid data" in error_str or "Resource temporarily unavailable" in error_str:
                                    time.sleep(0.1)
                                    continue
                                else:
                                    print(f"[WebSocket AV] AVError для канала {channel}: {e}")
                                    # Пробуем переподключиться
                                    retry_count += 1
                                    if retry_count < max_retries:
                                        print(f"[WebSocket AV] Повторная попытка декодирования для канала {channel} ({retry_count + 1}/{max_retries})")
                                        if container:
                                            try:
                                                container.close()
                                            except:
                                                pass
                                        time.sleep(2)
                                        break  # Выходим из внутреннего цикла, чтобы начать заново
                                    else:
                                        print(f"[WebSocket AV] Превышено максимальное количество попыток для канала {channel}")
                                        if container:
                                            try:
                                                container.close()
                                            except:
                                                pass
                                        return
                            except Exception as e:
                                print(f"[WebSocket AV] Ошибка декодирования для канала {channel}: {e}")
                                import traceback
                                traceback.print_exc()
                                
                                # Пробуем переподключиться
                                retry_count += 1
                                if retry_count < max_retries:
                                    print(f"[WebSocket AV] Повторная попытка после ошибки для канала {channel} ({retry_count + 1}/{max_retries})")
                                    if container:
                                        try:
                                            container.close()
                                        except:
                                            pass
                                    time.sleep(2)
                                    break  # Выходим из внутреннего цикла, чтобы начать заново
                                else:
                                    print(f"[WebSocket AV] Превышено максимальное количество попыток для канала {channel}")
                                    if container:
                                        try:
                                            container.close()
                                        except:
                                            pass
                                    return
                        
                        # Закрываем контейнер перед следующей попыткой
                        if container:
                            try:
                                container.close()
                            except:
                                pass
                        
                        # Если вышли из цикла из-за ошибки, пробуем еще раз
                        if retry_count < max_retries:
                            print(f"[WebSocket AV] Переподключение для канала {channel}...")
                            time.sleep(2)
                            continue
                        else:
                            print(f"[WebSocket AV] Превышено максимальное количество попыток для канала {channel}")
                            return
                    
                    except Exception as e:
                        print(f"[WebSocket AV] Критическая ошибка декодирования для канала {channel}: {e}")
                        import traceback
                        traceback.print_exc()
                        
                        # Пробуем переподключиться
                        retry_count += 1
                        if retry_count < max_retries:
                            print(f"[WebSocket AV] Повторная попытка после критической ошибки для канала {channel} ({retry_count + 1}/{max_retries})")
                            time.sleep(2)
                            continue
                        else:
                            print(f"[WebSocket AV] Превышено максимальное количество попыток для канала {channel}")
                            return
            
            # Запускаем поток декодирования
            if decode_thread is None or not decode_thread.is_alive():
                decode_thread = threading.Thread(target=decode_frames, daemon=True)
                decode_thread.start()
        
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
    
    def _capture_stream(self, channel: int):
        """Захват потока для указанного канала"""
        if self.use_websocket:
            self._capture_stream_websocket(channel)
            return
        
        # Старый RTSP код
        import os
        import sys
        
        rtsp_url = self._create_rtsp_url(channel)
        
        # Подавляем вывод ошибок FFmpeg/OpenCV через переменную окружения
        os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # Подавляем все логи FFmpeg
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        
        buffer_size = 3 if channel == 1 else 1
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
        
        self.streams[channel] = cap
        time.sleep(2)  # Даем время на подключение
        
        consecutive_errors = 0
        max_errors = 10
        null_file = None
        
        try:
            # Открываем null device для подавления ошибок (кроссплатформенно)
            # На Windows это 'nul', на Linux/Mac - '/dev/null'
            null_device = 'nul' if os.name == 'nt' else '/dev/null'
            null_file = open(null_device, 'w')
            original_stderr = sys.stderr
            
            while self.running:
                try:
                    # Временно перенаправляем stderr для подавления ошибок HEVC/POC
                    sys.stderr = null_file
                    
                    ret, frame = cap.read()
                    
                    # Восстанавливаем stderr сразу после чтения
                    sys.stderr = original_stderr
                    
                    if ret and frame is not None and frame.size > 0:
                        # Валидация кадра для избежания искажений
                        # Проверяем, что кадр имеет правильные размеры и не поврежден
                        h, w = frame.shape[:2]
                        if h > 0 and w > 0 and h < 10000 and w < 10000:
                            # Проверяем, что кадр не полностью черный или белый (признак искажения)
                            mean_val = np.mean(frame)
                            if 5 < mean_val < 250:  # Нормальные значения для изображения
                                consecutive_errors = 0
                                current_time = time.time()
                                with self.locks[channel]:
                                    self.frames[channel] = frame.copy()
                                    self.frame_timestamps[channel] = current_time
                            else:
                                # Кадр подозрительный, пропускаем
                                consecutive_errors += 1
                        else:
                            # Некорректные размеры
                            consecutive_errors += 1
                    else:
                        consecutive_errors += 1
                        if consecutive_errors > max_errors:
                            # Пытаемся переподключиться
                            try:
                                cap.release()
                            except:
                                pass
                            time.sleep(2)
                            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                            buffer_size = 3 if channel == 1 else 1
                            cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
                            self.streams[channel] = cap
                            consecutive_errors = 0
                        time.sleep(0.1)
                except Exception:
                    sys.stderr = original_stderr
                    consecutive_errors += 1
                    if consecutive_errors > max_errors:
                        # Пытаемся переподключиться
                        try:
                            cap.release()
                        except:
                            pass
                        time.sleep(2)
                        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                        buffer_size = 3 if channel == 1 else 1
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
                        self.streams[channel] = cap
                        consecutive_errors = 0
                    time.sleep(0.5)
        finally:
            # Восстанавливаем stderr и закрываем файл
            if null_file:
                sys.stderr = sys.__stderr__
                null_file.close()
            try:
                cap.release()
            except:
                pass
    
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
            if self.use_websocket:
                self.buffers[channel] = bytearray()
            
            # Запускаем поток захвата
            thread = threading.Thread(target=self._capture_stream, args=(channel,), daemon=True)
            self.threads[channel] = thread
            thread.start()
        
        # Даем время на подключение к камерам
        time.sleep(3)
    
    def stop_capture(self):
        """Остановить захват всех потоков"""
        self.running = False
        
        if self.use_websocket:
            # Закрываем WebSocket соединения
            for ws in self.ws_connections.values():
                if ws is not None:
                    try:
                        ws.close()
                    except:
                        pass
            self.ws_connections.clear()
            self.buffers.clear()
        else:
            # Останавливаем RTSP потоки
            for stream in self.streams.values():
                if stream is not None:
                    try:
                        if hasattr(stream, 'release'):
                            stream.release()
                        elif hasattr(stream, 'stop'):
                            stream.stop()
                    except:
                        pass
            self.streams.clear()
        
        # Ждем завершения потоков
        for thread in self.threads.values():
            if thread.is_alive():
                thread.join(timeout=2)
        
        self.threads.clear()
    
    def get_frame(self, channel: int, convert_to_rgb: bool = False) -> Optional[cv2.typing.MatLike]:
        """
        Получить последний кадр из указанного канала
        
        Args:
            channel: Номер канала
            convert_to_rgb: Конвертировать BGR в RGB (для Gradio)
        
        Returns:
            Кадр или None если кадр недоступен
        """
        if channel not in self.locks:
            if not hasattr(self, '_get_frame_warned'):
                self._get_frame_warned = set()
            if channel not in self._get_frame_warned:
                print(f"[Camera] get_frame: канал {channel} не найден в self.locks")
                self._get_frame_warned.add(channel)
            return None
        
        with self.locks[channel]:
            if self.frames[channel] is not None:
                frame = self.frames[channel].copy()
                # Отладка: периодически выводим информацию о кадре
                if not hasattr(self, '_get_frame_debug_count'):
                    self._get_frame_debug_count = {}
                if channel not in self._get_frame_debug_count:
                    self._get_frame_debug_count[channel] = 0
                self._get_frame_debug_count[channel] += 1
                if self._get_frame_debug_count[channel] % 100 == 0:
                    print(f"[Camera] get_frame: возвращен кадр для канала {channel}, размер: {frame.shape}")
                
                if convert_to_rgb:
                    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return frame
            else:
                # Отладка: проверяем, почему кадр None
                if not hasattr(self, '_last_get_frame_debug'):
                    self._last_get_frame_debug = {}
                if channel not in self._last_get_frame_debug:
                    self._last_get_frame_debug[channel] = 0
                
                self._last_get_frame_debug[channel] += 1
                if self._last_get_frame_debug[channel] % 50 == 0:  # Каждые 50 вызовов
                    print(f"[Camera] get_frame: кадр для канала {channel} = None (вызов #{self._last_get_frame_debug[channel]})")
        return None
    
    def get_frames(self, channels: list = None, convert_to_rgb: bool = False, sync_threshold: float = 0.1) -> dict:
        """
        Получить кадры из нескольких каналов с синхронизацией
        
        Args:
            channels: Список каналов (если None, возвращает все доступные)
            convert_to_rgb: Конвертировать BGR в RGB
            sync_threshold: Максимальная разница во времени между кадрами для синхронизации (в секундах)
        
        Returns:
            Словарь {channel: frame} с синхронизированными кадрами
        """
        if channels is None:
            channels = list(self.frames.keys())
        
        result = {}
        
        # Если запрашивается только один канал, просто возвращаем его
        if len(channels) == 1:
            result[channels[0]] = self.get_frame(channels[0], convert_to_rgb)
            return result
        
        # Для нескольких каналов проверяем синхронизацию
        timestamps = {}
        frames = {}
        
        for channel in channels:
            if channel not in self.locks:
                continue
            
            with self.locks[channel]:
                if self.frames[channel] is not None:
                    frames[channel] = self.frames[channel].copy()
                    timestamps[channel] = self.frame_timestamps.get(channel, 0)
        
        if not timestamps:
            return result
        
        # Проверяем синхронизацию
        if len(timestamps) > 1:
            times = list(timestamps.values())
            max_time = max(times)
            min_time = min(times)
            time_diff = max_time - min_time
            
            if time_diff > sync_threshold:
                # Кадры не синхронизированы - используем самый свежий кадр как эталон
                # и возвращаем кадры, которые близки к нему по времени
                reference_time = max_time
                for channel in channels:
                    if channel in timestamps:
                        channel_time = timestamps[channel]
                        if abs(channel_time - reference_time) <= sync_threshold:
                            frame = frames[channel]
                            if convert_to_rgb:
                                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            result[channel] = frame
            else:
                # Кадры синхронизированы - возвращаем все
                for channel in channels:
                    if channel in frames:
                        frame = frames[channel]
                        if convert_to_rgb:
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        result[channel] = frame
        else:
            # Только один канал доступен
            for channel in channels:
                if channel in frames:
                    frame = frames[channel]
                    if convert_to_rgb:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result[channel] = frame
        
        return result
    
    def is_frame_available(self, channel: int) -> bool:
        """Проверить, доступен ли кадр для указанного канала"""
        if channel not in self.locks:
            return False
        with self.locks[channel]:
            return self.frames[channel] is not None


def create_camera_capture(login: str = None, password: str = None, 
                          ip_address: str = None, port: str = None,
                          channel1_subtype: int = 1, channel2_subtype: int = 1,
                          ws_url: str = "ws://localhost:4001",
                          channel1_endpoint: str = "/major",
                          channel2_endpoint: str = "/minor",
                          use_websocket: bool = True) -> RTSPCameraCapture:
    """
    Создать экземпляр RTSPCameraCapture с настройками по умолчанию
    
    Args:
        login: Логин для доступа к камере (для RTSP)
        password: Пароль для доступа к камере (для RTSP)
        ip_address: IP адрес камеры (для RTSP)
        port: Порт RTSP
        channel1_subtype: Subtype для канала 1 (для RTSP)
        channel2_subtype: Subtype для канала 2 (для RTSP)
        ws_url: Базовый URL WebSocket сервера (по умолчанию ws://localhost:4001)
        channel1_endpoint: Эндпоинт для канала 1 (по умолчанию /major)
        channel2_endpoint: Эндпоинт для канала 2 (по умолчанию /minor)
        use_websocket: Использовать WebSocket вместо RTSP (по умолчанию True)
    
    Returns:
        Экземпляр RTSPCameraCapture
    """
    return RTSPCameraCapture(
        login=login, password=password, ip_address=ip_address, port=port,
        channel1_subtype=channel1_subtype, channel2_subtype=channel2_subtype,
        ws_url=ws_url, channel1_endpoint=channel1_endpoint, 
        channel2_endpoint=channel2_endpoint, use_websocket=use_websocket
    )

