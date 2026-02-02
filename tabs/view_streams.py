"""
Вкладка для просмотра потоков камеры
"""
import gradio as gr
from modules.camera import RTSPCameraCapture


def create_view_streams_tab(camera: RTSPCameraCapture):
    """
    Создать вкладку для просмотра потоков камеры
    
    Args:
        camera: Экземпляр RTSPCameraCapture
    
    Returns:
        Gradio компоненты для вкладки
    """
    def update_frames():
        """Обновление кадров для отображения"""
        frame1 = camera.get_frame(1, convert_to_rgb=True)
        frame2 = camera.get_frame(2, convert_to_rgb=True)
        return frame1, frame2
    
    with gr.Column():
        gr.Markdown("### Просмотр потоков RTSP камеры")
        gr.Markdown("Отображение двух потоков с RTSP камеры")
        
        with gr.Row():
            with gr.Column():
                video1 = gr.Image(label="Поток 1 (Channel 1 - Оптический)", type="numpy")
            with gr.Column():
                video2 = gr.Image(label="Поток 2 (Channel 2 - Тепловизионный)", type="numpy")
        
        # Кнопка для обновления изображений
        update_btn = gr.Button("Обновить кадры", variant="primary")
        
        # Привязываем обновление к кнопке
        update_btn.click(
            fn=update_frames,
            inputs=None,
            outputs=[video1, video2]
        )
    
    return update_frames  # Возвращаем функцию для начальной загрузки

