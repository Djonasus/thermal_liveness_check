# Сервер аутентификации по лицу

FastAPI сервер для регистрации и проверки лиц по векторам.

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

### Windows
```bash
start_server.bat
```

### Linux/Mac
```bash
chmod +x start_server.sh
./start_server.sh
```

### Или напрямую
```bash
python main.py
```

## API Endpoints

- `GET /` - Информация об API
- `POST /api/register_face` - Регистрация нового лица
- `POST /api/verify_face` - Проверка лица
- `GET /api/users` - Список всех пользователей
- `DELETE /api/users/{user_name}` - Удаление пользователя
- `GET /docs` - Интерактивная документация (Swagger)

## База данных

Используется SQLite база данных `face_auth.db` в той же директории.

## Примеры использования

### Регистрация
```python
import requests

response = requests.post("http://localhost:8000/api/register_face", json={
    "user_name": "john_doe",
    "face_vector": [0.1, 0.2, 0.3, ...]  # 128-мерный вектор
})
```

### Проверка
```python
response = requests.post("http://localhost:8000/api/verify_face", json={
    "user_name": "john_doe",
    "face_vector": [0.1, 0.2, 0.3, ...]
})
```

