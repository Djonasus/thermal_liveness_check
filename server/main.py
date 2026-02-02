"""
Сервер аутентификации по лицу
Использует FastAPI для обработки запросов
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import sqlite3
import json
import math
import os
from pathlib import Path

# Создаем приложение FastAPI
app = FastAPI(
    title="Face Authentication API",
    description="API для регистрации и проверки лиц",
    version="1.0.0"
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене укажите конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Путь к базе данных
# В exe файле база будет создаваться рядом с исполняемым файлом
import sys
if getattr(sys, 'frozen', False):
    # Запущено из exe
    base_path = Path(sys.executable).parent
else:
    # Запущено из скрипта
    base_path = Path(__file__).parent

DB_PATH = str(base_path / "face_auth.db")

# Инициализация базы данных
def init_database():
    """Создать таблицу в базе данных, если её нет"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS face_vectors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT UNIQUE NOT NULL,
            raw_vector TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()
    print(f"✅ База данных инициализирована: {DB_PATH}")

# Инициализируем базу при запуске
init_database()

# Модели данных
class FaceVectorVerify(BaseModel):
    user_name: str
    face_vector: List[float]

class FaceVectorRegister(BaseModel):
    user_name: str
    face_vector: List[float]

class VerifyResponse(BaseModel):
    status: str
    message: str
    distance: float

class RegisterResponse(BaseModel):
    status: str
    message: str

def calculate_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    Вычислить евклидово расстояние между двумя векторами
    
    Args:
        vec1: Первый вектор
        vec2: Второй вектор
    
    Returns:
        Евклидово расстояние
    """
    if len(vec1) != len(vec2):
        return float('inf')  # Максимальное значение, если размеры не совпадают
    
    sum_squared_diff = sum((a - b) ** 2 for a, b in zip(vec1, vec2))
    return math.sqrt(sum_squared_diff)

@app.get("/")
async def root():
    """Корневой эндпоинт"""
    return {
        "message": "Face Authentication API",
        "version": "1.0.0",
        "endpoints": {
            "register": "/api/register_face",
            "verify": "/api/verify_face",
            "docs": "/docs"
        }
    }

@app.post("/api/register_face", response_model=RegisterResponse)
async def register_face(input_data: FaceVectorRegister):
    """
    Зарегистрировать новое лицо в системе
    
    Args:
        input_data: Данные пользователя и вектор лица
    
    Returns:
        Результат регистрации
    """
    try:
        # Кодируем вектор в JSON-строку
        raw_vector = json.dumps(input_data.face_vector)
        
        # Сохраняем в базу данных
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                "INSERT INTO face_vectors (user_name, raw_vector) VALUES (?, ?)",
                (input_data.user_name, raw_vector)
            )
            conn.commit()
            
            return RegisterResponse(
                status="success",
                message="User registered successfully"
            )
        except sqlite3.IntegrityError:
            # Пользователь уже существует - обновляем его вектор
            cursor.execute(
                "UPDATE face_vectors SET raw_vector = ? WHERE user_name = ?",
                (raw_vector, input_data.user_name)
            )
            conn.commit()
            
            return RegisterResponse(
                status="success",
                message="User vector updated successfully"
            )
        finally:
            conn.close()
            
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to register user: {str(e)}"
        )

@app.post("/api/verify_face", response_model=VerifyResponse)
async def verify_face(input_data: FaceVectorVerify):
    """
    Проверить лицо пользователя
    
    Args:
        input_data: Имя пользователя и вектор лица для проверки
    
    Returns:
        Результат проверки с расстоянием
    """
    try:
        # Ищем пользователя в базе
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT raw_vector FROM face_vectors WHERE user_name = ?",
            (input_data.user_name,)
        )
        
        result = cursor.fetchone()
        conn.close()
        
        if not result:
            raise HTTPException(
                status_code=404,
                detail="User not found"
            )
        
        # Декодируем сохраненный вектор
        stored_vector = json.loads(result[0])
        
        # Вычисляем расстояние
        distance = calculate_distance(input_data.face_vector, stored_vector)
        
        # Пороговое значение (можно настроить)
        threshold = 0.6
        
        if distance < threshold:
            return VerifyResponse(
                status="success",
                message="Face authorized",
                distance=distance
            )
        else:
            raise HTTPException(
                status_code=401,
                detail={
                    "status": "failure",
                    "message": "Face not recognized",
                    "distance": distance
                }
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to verify face: {str(e)}"
        )

@app.get("/api/users")
async def list_users():
    """
    Получить список всех зарегистрированных пользователей
    
    Returns:
        Список пользователей
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("SELECT user_name, created_at FROM face_vectors")
        users = cursor.fetchall()
        conn.close()
        
        return {
            "users": [
                {"user_name": user[0], "created_at": user[1]}
                for user in users
            ],
            "count": len(users)
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list users: {str(e)}"
        )

@app.delete("/api/users/{user_name}")
async def delete_user(user_name: str):
    """
    Удалить пользователя из системы
    
    Args:
        user_name: Имя пользователя для удаления
    
    Returns:
        Результат удаления
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute(
            "DELETE FROM face_vectors WHERE user_name = ?",
            (user_name,)
        )
        
        if cursor.rowcount == 0:
            conn.close()
            raise HTTPException(
                status_code=404,
                detail="User not found"
            )
        
        conn.commit()
        conn.close()
        
        return {
            "status": "success",
            "message": f"User '{user_name}' deleted successfully"
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete user: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    print("🚀 Запуск сервера аутентификации по лицу...")
    print("📖 Документация API: http://localhost:8000/docs")
    print("🌐 API доступен на: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)

