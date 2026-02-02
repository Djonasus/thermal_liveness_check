"""
Вкладка для аутентификации по лицу
"""
import gradio as gr
import cv2
import numpy as np
import requests
from modules.camera import RTSPCameraCapture
from modules.neural_network import load_model, preprocess_image, IMAGE_SIZE

# Импортируем face_recognition если доступно
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False

# Настройки
DEFAULT_SERVER_URL = "http://localhost:8000"
DEFAULT_CHANNEL = 1
DEFAULT_MODEL_PATH = "model.weights.h5"
SPOOFING_THRESHOLD = 0.95

# Глобальные переменные
_spoofing_model = None
_current_model_path = None


def detect_face_and_extract_vector(image):
    """
    Детектировать лицо и извлечь вектор
    
    Args:
        image: Изображение (RGB numpy array)
    
    Returns:
        (face_vector, face_image, message)
    """
    try:
        # Пробуем использовать face_recognition
        if FACE_RECOGNITION_AVAILABLE:
            # Конвертируем RGB в BGR для face_recognition (она ожидает RGB)
            rgb_image = image.copy()
            
            # Детектируем лицо
            face_locations = face_recognition.face_locations(rgb_image)
            
            if len(face_locations) == 0:
                return None, None, "Лицо не обнаружено"
            
            # Берем первое обнаруженное лицо
            top, right, bottom, left = face_locations[0]
            
            # Извлекаем вектор
            face_encodings = face_recognition.face_encodings(rgb_image, [face_locations[0]])
            
            if len(face_encodings) == 0:
                return None, None, "Не удалось извлечь вектор лица"
            
            face_vector = face_encodings[0].tolist()
            
            # Создаем изображение с детекцией
            face_image = rgb_image.copy()
            cv2.rectangle(face_image, (left, top), (right, bottom), (0, 255, 0), 2)
            
            # Рисуем landmarks
            face_landmarks_list = face_recognition.face_landmarks(rgb_image, [face_locations[0]])
            if face_landmarks_list:
                face_landmarks = face_landmarks_list[0]
                # Рисуем контуры
                for feature, points in face_landmarks.items():
                    for i in range(len(points) - 1):
                        cv2.line(face_image, tuple(points[i]), tuple(points[i+1]), (255, 0, 0), 1)
            
            return face_vector, face_image, None
        
        # Fallback: используем OpenCV Haar Cascade
        bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
        
        if len(faces) == 0:
            return None, None, "Лицо не обнаружено"
        
        x, y, w, h = faces[0]
        
        # Создаем простой вектор из координат и статистики
        face_roi = image[y:y+h, x:x+w]
        face_vector = [
            x / image.shape[1], y / image.shape[0],
            w / image.shape[1], h / image.shape[0],
            np.mean(face_roi[:, :, 0]), np.mean(face_roi[:, :, 1]), np.mean(face_roi[:, :, 2]),
            np.std(face_roi[:, :, 0]), np.std(face_roi[:, :, 1]), np.std(face_roi[:, :, 2])
        ]
        
        # Создаем изображение с детекцией
        face_image = image.copy()
        cv2.rectangle(face_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        return face_vector, face_image, None
        
    except Exception as e:
        return None, None, f"Ошибка при детекции лица: {str(e)}"


def check_spoofing(image, model_path):
    """
    Проверить изображение на спуфинг
    
    Args:
        image: Изображение (RGB)
        model_path: Путь к модели
    
    Returns:
        (is_real, confidence, message, thermal_image)
    """
    global _spoofing_model, _current_model_path
    
    # Загружаем модель, если нужно
    if _spoofing_model is None or _current_model_path != model_path:
        success, model, message = load_model(model_path)
        if not success:
            return None, 0.0, f"Ошибка загрузки модели: {message}", None
        _spoofing_model = model
        _current_model_path = model_path
    
    # Предобрабатываем изображение
    processed_image = preprocess_image(image)
    
    # Предсказываем
    prediction = _spoofing_model.predict(processed_image, verbose=0)[0][0]
    
    # Класс 0 = настоящее лицо
    confidence = 1 - prediction  # Уверенность в классе 0
    is_real = confidence >= SPOOFING_THRESHOLD
    
    if is_real:
        message = f"✅ Проверка на спуфинг пройдена\nУверенность: {confidence*100:.2f}%"
    else:
        message = f"❌ Обнаружена подделка!\nУверенность: {confidence*100:.2f}%"
    
    return is_real, confidence, message, image.copy()


def verify_face_on_server(user_name, face_vector, server_url):
    """Отправить вектор на сервер для проверки"""
    try:
        url = f"{server_url}/api/verify_face"
        payload = {
            "user_name": user_name,
            "face_vector": [float(x) for x in face_vector]
        }
        response = requests.post(url, json=payload, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            return f"✅ Успешно!\n{result.get('message', 'Face authorized')}"
        elif response.status_code == 401:
            result = response.json()
            if 'detail' in result:
                return f"❌ Отказано в доступе\n{result['detail'].get('message', 'Face not recognized')}"
            return f"❌ Отказано в доступе\n{result.get('message', 'Face not recognized')}"
        else:
            return f"❌ Ошибка сервера\nКод: {response.status_code}"
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"


def register_face_on_server(user_name, face_vector, server_url):
    """Зарегистрировать лицо на сервере"""
    try:
        url = f"{server_url}/api/register_face"
        payload = {
            "user_name": user_name,
            "face_vector": [float(x) for x in face_vector]
        }
        response = requests.post(url, json=payload, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            return f"✅ Пользователь зарегистрирован!\n{result.get('message', 'User registered')}"
        else:
            return f"❌ Ошибка регистрации\nКод: {response.status_code}\n{response.text}"
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"


def process_face_auth(user_name, action, channel, server_url, model_path, camera: RTSPCameraCapture):
    """Обработать аутентификацию"""
    if not user_name or user_name.strip() == "":
        return "Ошибка: введите имя пользователя", None, "", None
    
    # ШАГ 1: Детекция лица на канале 1
    frame_channel1 = camera.get_frame(1, convert_to_rgb=True)
    if frame_channel1 is None:
        return "Ошибка: не удалось получить кадр с канала 1", None, "", None
    
    face_vector, face_image, error = detect_face_and_extract_vector(frame_channel1)
    if face_vector is None:
        return error or "Ошибка: лицо не обнаружено", frame_channel1, "", None
    
    # ШАГ 2: Проверка на спуфинг на канале 2
    thermal_image = None
    if model_path and model_path.strip():
        frame_channel2 = camera.get_frame(2, convert_to_rgb=True)
        if frame_channel2 is None:
            return "Ошибка: не удалось получить кадр с канала 2", face_image, "", None
        
        is_real, confidence, spoofing_message, thermal_image = check_spoofing(frame_channel2, model_path)
        
        if is_real is None:
            return f"Ошибка проверки на спуфинг:\n{spoofing_message}", face_image, "", thermal_image
        
        if not is_real:
            vector_info = f"Вектор извлечен (размерность: {len(face_vector)})\n{spoofing_message}\n⚠️ Вектор НЕ отправлен на сервер"
            return f"❌ Доступ запрещен\n\n{spoofing_message}", face_image, vector_info, thermal_image
    else:
        spoofing_message = "⚠️ Проверка на спуфинг пропущена"
    
    # ШАГ 3: Отправка на сервер
    vector_info = f"Вектор извлечен (размерность: {len(face_vector)})\n{spoofing_message if model_path and model_path.strip() else ''}"
    
    if action == "verify":
        server_result = verify_face_on_server(user_name.strip(), face_vector, server_url)
        result = f"{spoofing_message if model_path and model_path.strip() else ''}\n\n--- Результат проверки ---\n{server_result}"
    elif action == "register":
        server_result = register_face_on_server(user_name.strip(), face_vector, server_url)
        result = f"{spoofing_message if model_path and model_path.strip() else ''}\n\n--- Результат регистрации ---\n{server_result}"
    else:
        result = "Ошибка: неизвестное действие"
    
    return result, face_image, vector_info, thermal_image


def create_face_auth_tab(camera: RTSPCameraCapture):
    """
    Создать вкладку для аутентификации по лицу
    
    Args:
        camera: Экземпляр RTSPCameraCapture
    
    Returns:
        Gradio компоненты для вкладки
    """
    with gr.Column():
        gr.Markdown("### 🔐 Аутентификация по лицу с защитой от спуфинга")
        gr.Markdown("""
        **Процесс:**
        1. Детекция лица на канале 1 (оптический)
        2. Проверка на спуфинг на канале 2 (тепловизионный)
        3. Отправка вектора на сервер
        """)
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Настройки")
                server_url_input = gr.Textbox(
                    value=DEFAULT_SERVER_URL,
                    label="URL сервера",
                    placeholder="http://localhost:8000"
                )
                user_name_input = gr.Textbox(
                    value="",
                    label="Имя пользователя",
                    placeholder="Введите имя пользователя"
                )
                action_input = gr.Radio(
                    choices=[("Проверить (Verify)", "verify"), ("Зарегистрировать (Register)", "register")],
                    value="verify",
                    label="Действие"
                )
                model_path_input = gr.Textbox(
                    value=DEFAULT_MODEL_PATH,
                    label="Путь к модели для проверки на спуфинг",
                    placeholder="model.weights.h5"
                )
                
                process_btn = gr.Button("Обработать", variant="primary", size="lg")
            
            with gr.Column():
                gr.Markdown("#### Результаты")
                result_output = gr.Textbox(
                    label="Результат",
                    lines=8,
                    interactive=False
                )
                preview_image = gr.Image(
                    label="Изображение с детекцией лица (Канал 1)",
                    type="numpy"
                )
                vector_info_output = gr.Textbox(
                    label="Информация о векторе",
                    lines=5,
                    interactive=False
                )
                thermal_image_output = gr.Image(
                    label="Тепловизионное изображение (Канал 2)",
                    type="numpy"
                )
        
        def process_with_camera(user_name, action, server_url, model_path):
            return process_face_auth(user_name, action, 1, server_url, model_path, camera)
        
        process_btn.click(
            fn=process_with_camera,
            inputs=[user_name_input, action_input, server_url_input, model_path_input],
            outputs=[result_output, preview_image, vector_info_output, thermal_image_output]
        )

