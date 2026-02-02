"""
Вкладка для сохранения изображений с камеры
"""
import gradio as gr
import cv2
import os
import time
from datetime import datetime
from modules.camera import RTSPCameraCapture


def create_save_images_tab(camera: RTSPCameraCapture):
    """
    Создать вкладку для сохранения изображений
    
    Args:
        camera: Экземпляр RTSPCameraCapture
    
    Returns:
        Gradio компоненты для вкладки
    """
    def save_images(channel: int, count: int, output_dir: str = "dataset"):
        """
        Сохранить указанное количество изображений из выбранного канала
        
        Args:
            channel: Номер канала (1 или 2)
            count: Количество изображений для сохранения
            output_dir: Директория для сохранения
        
        Returns:
            Сообщение о результате
        """
        if channel not in [1, 2]:
            return "Ошибка: выберите канал 1 или 2"
        
        if count <= 0:
            return "Ошибка: количество изображений должно быть больше 0"
        
        # Создаем директорию для сохранения
        channel_dir = os.path.join(output_dir, f"channel_{channel}")
        os.makedirs(channel_dir, exist_ok=True)
        
        # Получаем текущую дату и время для создания уникальных имен
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        saved_count = 0
        failed_count = 0
        
        # Сохраняем изображения
        for i in range(count):
            frame = camera.get_frame(channel, convert_to_rgb=False)  # BGR для сохранения
            
            if frame is not None:
                # Создаем имя файла: channel_1_20240101_120000_001.jpg
                filename = f"channel_{channel}_{timestamp}_{i+1:04d}.jpg"
                filepath = os.path.join(channel_dir, filename)
                
                # Сохраняем изображение
                cv2.imwrite(filepath, frame)
                saved_count += 1
                
                # Небольшая задержка между кадрами
                time.sleep(0.1)
            else:
                failed_count += 1
                time.sleep(0.5)  # Ждем дольше, если кадр недоступен
        
        # Формируем сообщение о результате
        result = f"Сохранено: {saved_count} изображений\n"
        result += f"Ошибок: {failed_count}\n"
        result += f"Директория: {os.path.abspath(channel_dir)}"
        
        return result
    
    def preview_frame(channel: int):
        """Предпросмотр кадра из выбранного канала"""
        frame = camera.get_frame(channel, convert_to_rgb=True)
        return frame
    
    with gr.Column():
        gr.Markdown("### Сохранение изображений с RTSP камеры")
        gr.Markdown("Сохраните изображения из выбранного потока для обучения нейросетей")
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Настройки сохранения")
                channel_radio = gr.Radio(
                    choices=[("Канал 1 (Оптический)", 1), ("Канал 2 (Тепловизионный)", 2)],
                    value=2,
                    label="Выберите канал"
                )
                count_input = gr.Number(
                    value=100,
                    minimum=1,
                    maximum=10000,
                    step=1,
                    label="Количество изображений"
                )
                output_dir_input = gr.Textbox(
                    value="dataset",
                    label="Директория для сохранения"
                )
                save_btn = gr.Button("Сохранить изображения", variant="primary", size="lg")
                
            with gr.Column():
                gr.Markdown("#### Предпросмотр")
                preview_image = gr.Image(label="Предпросмотр кадра", type="numpy")
                preview_btn = gr.Button("Обновить предпросмотр")
        
        # Область для вывода результата
        result_output = gr.Textbox(
            label="Результат",
            lines=5,
            interactive=False
        )
        
        # Обработчики событий
        preview_btn.click(
            fn=preview_frame,
            inputs=channel_radio,
            outputs=preview_image
        )
        
        save_btn.click(
            fn=save_images,
            inputs=[channel_radio, count_input, output_dir_input],
            outputs=result_output
        )
        
        # Автоматический предпросмотр при выборе канала
        channel_radio.change(
            fn=preview_frame,
            inputs=channel_radio,
            outputs=preview_image
        )
    
    return preview_frame  # Возвращаем функцию для начальной загрузки

