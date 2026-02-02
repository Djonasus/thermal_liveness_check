"""
Модуль для работы с нейронной сетью
"""
import os
import numpy as np
import cv2
# Импорт keras для TensorFlow 2.15
import tensorflow as tf
keras = tf.keras
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam

# Настройки по умолчанию
IMAGE_SIZE = (256, 192)  # Размер изображений (ширина, высота)


def create_model(input_shape, learning_rate=0.001):
    """
    Создать модель CNN для бинарной классификации
    
    Args:
        input_shape: Форма входных данных (высота, ширина, каналы)
        learning_rate: Скорость обучения
    
    Returns:
        Скомпилированная модель
    """
    model = Sequential([
        # Первый сверточный блок
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2, 2),
        
        # Второй сверточный блок
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Третий сверточный блок
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Четвертый сверточный блок
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Полносвязные слои
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')  # Бинарная классификация
    ])
    
    # Компилируем модель
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def load_model(model_path):
    """
    Загрузить обученную модель
    
    Args:
        model_path: Путь к файлу модели (.h5 или .weights.h5)
    
    Returns:
        (success: bool, model: keras.Model или None, message: str)
    """
    if not os.path.exists(model_path):
        return False, None, f"Файл модели не найден: {model_path}"
    
    try:
        # Пробуем загрузить полную модель
        model = keras.models.load_model(model_path)
        return True, model, f"Модель успешно загружена из {model_path}"
    except Exception as e:
        try:
            # Пробуем загрузить только веса
            input_shape = (*IMAGE_SIZE[::-1], 3)  # (высота, ширина, каналы)
            model = create_model(input_shape)
            
            # Определяем путь к весам
            if model_path.endswith('.weights.h5'):
                weights_path = model_path
            else:
                weights_path = model_path.replace('_full.h5', '.weights.h5')
                if weights_path == model_path:
                    weights_path = model_path.replace('.h5', '.weights.h5')
            
            if not os.path.exists(weights_path):
                return False, None, f"Файл весов не найден: {weights_path}"
            
            model.load_weights(weights_path)
            return True, model, f"Веса модели успешно загружены из {weights_path}"
        except Exception as e2:
            return False, None, f"Ошибка загрузки модели: {str(e)}\nПопытка загрузки весов: {str(e2)}"


def preprocess_image(image, image_size=IMAGE_SIZE):
    """
    Предобработать изображение для модели
    
    Args:
        image: Изображение (numpy array, RGB или BGR)
        image_size: Размер для ресайза (ширина, высота)
    
    Returns:
        Предобработанное изображение (batch, height, width, channels)
    """
    # Если изображение в BGR, конвертируем в RGB
    if len(image.shape) == 3 and image.shape[2] == 3:
        # Проверяем, нужно ли конвертировать (если значения > 1, это уже RGB)
        if image.dtype == np.uint8:
            # Пробуем определить по среднему значению каналов
            # В BGR обычно синий канал ярче, в RGB красный
            pass  # Просто конвертируем для надежности
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Ресайзим до нужного размера
    image = cv2.resize(image, image_size)
    
    # Нормализуем значения [0, 1]
    image = image.astype('float32') / 255.0
    
    # Добавляем batch dimension
    image = np.expand_dims(image, axis=0)
    
    return image


def predict_image(model, image, image_size=IMAGE_SIZE):
    """
    Предсказать класс изображения
    
    Args:
        model: Обученная модель Keras
        image: Изображение (numpy array)
        image_size: Размер изображения для модели
    
    Returns:
        (prediction: float, class_predicted: int, confidence: float)
        prediction - сырое значение (0-1)
        class_predicted - предсказанный класс (0 или 1)
        confidence - уверенность в предсказании (0-1)
    """
    # Предобрабатываем изображение
    processed_image = preprocess_image(image, image_size)
    
    # Делаем предсказание
    prediction = model.predict(processed_image, verbose=0)[0][0]
    
    # Определяем класс
    class_predicted = 1 if prediction > 0.5 else 0
    
    # Вычисляем уверенность
    confidence = prediction if class_predicted == 1 else (1 - prediction)
    
    return prediction, class_predicted, confidence

