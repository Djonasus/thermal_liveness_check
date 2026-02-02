"""
Вкладка для обучения модели
"""
import os
import numpy as np
import cv2
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
# Импорт keras для TensorFlow 2.15
import tensorflow as tf
keras = tf.keras
from tensorflow.keras import models, layers, optimizers, callbacks

from modules.neural_network import create_model, IMAGE_SIZE


def load_images_from_directory(directory, label, image_size=IMAGE_SIZE):
    """
    Загрузить изображения из директории
    
    Args:
        directory: Путь к директории с изображениями
        label: Метка класса (0 или 1)
        image_size: Размер для ресайза изображений
    
    Returns:
        Список изображений и меток
    """
    images = []
    labels = []
    
    if not os.path.exists(directory):
        print(f"Предупреждение: директория {directory} не найдена")
        return images, labels
    
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            filepath = os.path.join(directory, filename)
            try:
                # Загружаем изображение
                img = cv2.imread(filepath)
                if img is not None:
                    # Конвертируем BGR в RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    # Ресайзим изображение
                    img = cv2.resize(img, image_size)
                    # Нормализуем значения [0, 1]
                    img = img.astype('float32') / 255.0
                    
                    images.append(img)
                    labels.append(label)
            except Exception as e:
                print(f"Ошибка при загрузке {filepath}: {e}")
    
    print(f"Загружено {len(images)} изображений из {directory}")
    return images, labels


def load_dataset(class0_dir, class1_dir):
    """
    Загрузить датасет из двух папок (два класса)
    
    Args:
        class0_dir: Путь к папке с классом 0
        class1_dir: Путь к папке с классом 1
    
    Returns:
        X: массив изображений
        y: массив меток
    """
    # Загружаем изображения из обеих папок
    images0, labels0 = load_images_from_directory(class0_dir, label=0)
    images1, labels1 = load_images_from_directory(class1_dir, label=1)
    
    # Объединяем данные
    all_images = images0 + images1
    all_labels = labels0 + labels1
    
    if len(all_images) == 0:
        raise ValueError(f"Не найдено изображений! Проверьте папки:\n{class0_dir}\n{class1_dir}")
    
    # Конвертируем в numpy массивы
    X = np.array(all_images)
    y = np.array(all_labels)
    
    print(f"\nВсего загружено: {len(X)} изображений")
    print(f"Класс 0 ({os.path.basename(class0_dir)}): {np.sum(y == 0)}")
    print(f"Класс 1 ({os.path.basename(class1_dir)}): {np.sum(y == 1)}")
    
    return X, y


def train_model(class0_dir, class1_dir, batch_size, epochs, learning_rate, model_save_path, progress=gr.Progress()):
    """Основная функция для обучения модели"""
    try:
        progress(0, desc="Начало обучения...")
        
        # Проверяем существование директорий
        if not os.path.exists(class0_dir):
            return f"Ошибка: директория класса 0 не найдена: {class0_dir}"
        if not os.path.exists(class1_dir):
            return f"Ошибка: директория класса 1 не найдена: {class1_dir}"
        
        progress(0.1, desc="Загрузка датасета...")
        
        # Загружаем данные из двух папок
        X, y = load_dataset(class0_dir, class1_dir)
        
        if len(X) == 0:
            return "Ошибка: не найдено изображений в датасете!"
        
        # Разделяем на обучающую и тестовую выборки
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        progress(0.2, desc="Создание модели...")
        
        # Создаем модель
        input_shape = (*IMAGE_SIZE[::-1], 3)  # (высота, ширина, каналы)
        model = create_model(input_shape, learning_rate)
        
        progress(0.3, desc="Начало обучения...")
        
        # Обучаем модель с callback для обновления прогресса
        class ProgressCallback(keras.callbacks.Callback):
            def __init__(self, progress_bar, total_epochs):
                self.progress_bar = progress_bar
                self.epochs_total = total_epochs
            
            def on_epoch_end(self, epoch, logs=None):
                progress_value = 0.3 + (epoch + 1) / self.epochs_total * 0.6
                acc = logs.get('accuracy', 0)
                val_acc = logs.get('val_accuracy', 0)
                self.progress_bar(progress_value, desc=f"Эпоха {epoch + 1}/{self.epochs_total} - Точность: {acc:.4f}, Val: {val_acc:.4f}")
        
        history = model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_test, y_test),
            verbose=0,
            callbacks=[ProgressCallback(progress, epochs)]
        )
        
        progress(0.9, desc="Оценка модели...")
        
        # Оцениваем модель
        test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
        
        # Предсказания для дополнительной статистики
        y_pred = model.predict(X_test, verbose=0)
        y_pred_binary = (y_pred > 0.5).astype(int).flatten()
        
        # Вычисляем метрики
        cm = confusion_matrix(y_test, y_pred_binary)
        report = classification_report(y_test, y_pred_binary, target_names=['Класс 0', 'Класс 1'], output_dict=True)
        
        progress(0.95, desc="Сохранение модели...")
        
        # Проверяем и исправляем расширение файла для весов
        if not model_save_path.endswith('.weights.h5'):
            if model_save_path.endswith('.h5'):
                model_save_path = model_save_path.replace('.h5', '.weights.h5')
            else:
                model_save_path = model_save_path + '.weights.h5'
        
        # Сохраняем веса модели
        model.save_weights(model_save_path)
        
        # Также сохраняем полную модель
        model_full_path = model_save_path.replace('.weights.h5', '_full.h5')
        model.save(model_full_path)
        
        progress(1.0, desc="Обучение завершено!")
        
        # Формируем результат
        result = f"""Обучение завершено!

📊 Результаты:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Точность на тестовой выборке: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)

Матрица ошибок:
                Предсказано
                0      1
Реально  0    {cm[0][0]:4d}  {cm[0][1]:4d}
         1    {cm[1][0]:4d}  {cm[1][1]:4d}

Метрики по классам:
Класс 0:
  Precision: {report['Класс 0']['precision']:.4f}
  Recall:    {report['Класс 0']['recall']:.4f}
  F1-score:  {report['Класс 0']['f1-score']:.4f}

Класс 1:
  Precision: {report['Класс 1']['precision']:.4f}
  Recall:    {report['Класс 1']['recall']:.4f}
  F1-score:  {report['Класс 1']['f1-score']:.4f}

Модель сохранена:
- Веса: {os.path.abspath(model_save_path)}
- Полная модель: {os.path.abspath(model_full_path)}
"""
        
        return result
        
    except Exception as e:
        import traceback
        return f"Ошибка при обучении: {str(e)}\n\n{traceback.format_exc()}"


def create_train_model_tab():
    """
    Создать вкладку для обучения модели
    
    Returns:
        Gradio компоненты для вкладки
    """
    with gr.Column():
        gr.Markdown("### Обучение нейронной сети")
        gr.Markdown("Обучите модель для бинарной классификации изображений")
        
        with gr.Row():
            with gr.Column():
                class0_dir_input = gr.Textbox(
                    value="dataset/channel_2",
                    label="Директория класса 0",
                    placeholder="dataset/channel_2"
                )
                class1_dir_input = gr.Textbox(
                    value="wrong/channel_2",
                    label="Директория класса 1",
                    placeholder="wrong/channel_2"
                )
                
                gr.Markdown("#### Параметры обучения")
                batch_size_input = gr.Number(
                    value=32,
                    minimum=1,
                    maximum=128,
                    step=1,
                    label="Размер батча"
                )
                epochs_input = gr.Number(
                    value=10,
                    minimum=1,
                    maximum=100,
                    step=1,
                    label="Количество эпох"
                )
                learning_rate_input = gr.Number(
                    value=0.001,
                    minimum=0.0001,
                    maximum=0.1,
                    step=0.0001,
                    label="Скорость обучения"
                )
                model_save_path_input = gr.Textbox(
                    value="model.weights.h5",
                    label="Путь для сохранения модели",
                    placeholder="model.weights.h5"
                )
                
                train_btn = gr.Button("Начать обучение", variant="primary", size="lg")
        
        result_output = gr.Textbox(
            label="Результат обучения",
            lines=20,
            interactive=False
        )
        
        train_btn.click(
            fn=train_model,
            inputs=[class0_dir_input, class1_dir_input, batch_size_input, epochs_input, 
                   learning_rate_input, model_save_path_input],
            outputs=result_output
        )

