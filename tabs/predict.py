"""
Вкладка для классификации изображений
"""
import gradio as gr
import numpy as np
from modules.camera import RTSPCameraCapture
from modules.neural_network import load_model, predict_image, IMAGE_SIZE

# Глобальная переменная для модели
_model = None
_current_model_path = None


def create_predict_tab(camera: RTSPCameraCapture):
    """
    Создать вкладку для классификации изображений
    
    Args:
        camera: Экземпляр RTSPCameraCapture
    
    Returns:
        Gradio компоненты для вкладки
    """
    global _model, _current_model_path
    
    def predict_from_camera(model_path, channel):
        """Классифицировать изображение с камеры"""
        global _model, _current_model_path
        
        # Загружаем модель, если нужно
        if _model is None or _current_model_path != model_path:
            success, model, message = load_model(model_path)
            if not success:
                return f"Ошибка: {message}", None
            _model = model
            _current_model_path = model_path
        
        # Получаем изображение с камеры
        frame = camera.get_frame(int(channel), convert_to_rgb=True)
        if frame is None:
            return "Ошибка: не удалось получить кадр из камеры", None
        
        # Предсказываем
        prediction, class_predicted, confidence = predict_image(_model, frame)
        
        # Формируем результат
        result = f"""Результат классификации:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Предсказанный класс: {class_predicted} ({'Класс 1' if class_predicted == 1 else 'Класс 0'})
Уверенность: {confidence:.4f} ({confidence*100:.2f}%)

Вероятности:
- Класс 0: {(1-prediction)*100:.2f}%
- Класс 1: {prediction*100:.2f}%
"""
        
        return result, frame
    
    def get_frame_from_camera(channel):
        """Получить кадр из камеры для предпросмотра"""
        frame = camera.get_frame(int(channel), convert_to_rgb=True)
        if frame is None:
            import time
            time.sleep(0.5)
            frame = camera.get_frame(int(channel), convert_to_rgb=True)
        return frame
    
    with gr.Column():
        gr.Markdown("### Классификация изображений")
        gr.Markdown("Классифицируйте изображения с помощью обученной нейронной сети")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Настройки")
                model_path_input = gr.Textbox(
                    value="model.weights.h5",
                    label="Путь к модели",
                    placeholder="model.weights.h5"
                )
                channel_input = gr.Radio(
                    choices=[("Канал 1 (Оптический)", 1), ("Канал 2 (Тепловизионный)", 2)],
                    value=2,
                    label="Выберите канал"
                )
                
                with gr.Row():
                    predict_btn = gr.Button("Классифицировать", variant="primary", size="lg")
                    preview_btn = gr.Button("Предпросмотр с камеры", size="lg")
            
            with gr.Column():
                gr.Markdown("#### Результаты")
                result_output = gr.Textbox(
                    label="Результат классификации",
                    lines=10,
                    interactive=False
                )
                preview_image = gr.Image(
                    label="Предпросмотр изображения",
                    type="numpy"
                )
        
        # Обработчики событий
        preview_btn.click(
            fn=get_frame_from_camera,
            inputs=channel_input,
            outputs=preview_image
        )
        
        predict_btn.click(
            fn=predict_from_camera,
            inputs=[model_path_input, channel_input],
            outputs=[result_output, preview_image]
        )
        
        # Автоматический предпросмотр при выборе канала
        channel_input.change(
            fn=get_frame_from_camera,
            inputs=channel_input,
            outputs=preview_image
        )
    
    return get_frame_from_camera  # Возвращаем функцию для начальной загрузки

