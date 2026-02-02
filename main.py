"""
Главный файл приложения
Объединяет все вкладки в единый интерфейс
"""
import gradio as gr
import atexit
from modules.camera import create_camera_capture

# Импортируем вкладки
from tabs.view_streams import create_view_streams_tab
from tabs.save_images import create_save_images_tab
from tabs.train_model import create_train_model_tab
from tabs.predict import create_predict_tab
from tabs.face_auth import create_face_auth_tab
from tabs.face_auth_simple import create_face_auth_simple_tab
from tabs.server_tab import create_server_tab

# Инициализация камеры
camera = create_camera_capture(
    use_websocket=False
)
camera.start_capture(channels=[1, 2])

# Регистрируем остановку при завершении программы
atexit.register(camera.stop_capture)

# Создаем главный интерфейс с вкладками
with gr.Blocks(title="Система аутентификации по лицу") as demo:
    gr.Markdown("# 🔐 Система аутентификации по лицу")
    gr.Markdown("Комплексная система для работы с RTSP камерами, обучения нейросетей и аутентификации по лицу")
    
    with gr.Tabs() as tabs:
        # Вкладка 1: Просмотр потоков
        with gr.Tab("📹 Просмотр потоков"):
            create_view_streams_tab(camera)
        
        # Вкладка 2: Сохранение изображений
        with gr.Tab("💾 Сохранение изображений"):
            create_save_images_tab(camera)
        
        # Вкладка 3: Обучение модели
        with gr.Tab("🎓 Обучение модели"):
            create_train_model_tab()
        
        # Вкладка 4: Классификация
        with gr.Tab("🔍 Классификация"):
            create_predict_tab(camera)
        
        # Вкладка 5: Аутентификация
        with gr.Tab("🔐 Аутентификация"):
            create_face_auth_tab(camera)
        
        # Вкладка 6: Аутентификация (без проверки на спуфинг)
        with gr.Tab("👤 Аутентификация (без защиты)"):
            create_face_auth_simple_tab(camera)
        
        # Вкладка 7: Сервер
        with gr.Tab("🖥️ Сервер"):
            create_server_tab()

if __name__ == "__main__":
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)

