"""
Вкладка для аутентификации по лицу без проверки на спуфинг
Простая аутентификация/регистрация по лицу без защиты от спуфинга
"""
import gradio as gr
import cv2
import numpy as np
import requests
from modules.camera import RTSPCameraCapture

# Импортируем face_recognition если доступно
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False

# Настройки
DEFAULT_SERVER_URL = "http://localhost:8000"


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


def process_face_auth_simple(user_name, action, server_url, camera: RTSPCameraCapture):
    """
    Обработать аутентификацию без проверки на спуфинг
    Просто детекция лица, извлечение вектора и отправка на сервер
    """
    if not user_name or user_name.strip() == "":
        return "Ошибка: введите имя пользователя", None, ""
    
    # ШАГ 1: Детекция лица на канале 1 (оптический)
    frame_channel1 = camera.get_frame(1, convert_to_rgb=True)
    if frame_channel1 is None:
        return "Ошибка: не удалось получить кадр с канала 1", None, ""
    
    face_vector, face_image, error = detect_face_and_extract_vector(frame_channel1)
    if face_vector is None:
        return error or "Ошибка: лицо не обнаружено", frame_channel1, ""
    
    # ШАГ 2: Отправка на сервер (без проверки на спуфинг)
    vector_info = f"Вектор извлечен (размерность: {len(face_vector)})\n⚠️ Проверка на спуфинг не выполнялась"
    
    if action == "verify":
        server_result = verify_face_on_server(user_name.strip(), face_vector, server_url)
        result = f"--- Результат проверки ---\n{server_result}"
    elif action == "register":
        server_result = register_face_on_server(user_name.strip(), face_vector, server_url)
        result = f"--- Результат регистрации ---\n{server_result}"
    else:
        result = "Ошибка: неизвестное действие"
    
    return result, face_image, vector_info


def create_face_auth_simple_tab(camera: RTSPCameraCapture):
    """
    Создать вкладку для аутентификации по лицу без проверки на спуфинг
    
    Args:
        camera: Экземпляр RTSPCameraCapture
    
    Returns:
        Gradio компоненты для вкладки
    """
    with gr.Column():
        gr.Markdown("### 👤 Аутентификация по лицу (без проверки на спуфинг)")
        gr.Markdown("""
        **Процесс:**
        1. Детекция лица на оптическом канале
        2. Извлечение вектора лица
        3. Отправка вектора на сервер
        
        **Внимание:** Проверка на спуфинг не выполняется. Для защищенной аутентификации используйте вкладку "🔐 Аутентификация"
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
                
                process_btn = gr.Button("Обработать", variant="primary", size="lg")
            
            with gr.Column():
                gr.Markdown("#### Результаты")
                result_output = gr.Textbox(
                    label="Результат",
                    lines=8,
                    interactive=False
                )
                preview_image = gr.Image(
                    label="Изображение с детекцией лица (Оптический канал)",
                    type="numpy"
                )
                vector_info_output = gr.Textbox(
                    label="Информация о векторе",
                    lines=5,
                    interactive=False
                )
        
        def process_with_camera(user_name, action, server_url):
            return process_face_auth_simple(user_name, action, server_url, camera)
        
        process_btn.click(
            fn=process_with_camera,
            inputs=[user_name_input, action_input, server_url_input],
            outputs=[result_output, preview_image, vector_info_output]
        )
