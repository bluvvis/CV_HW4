"""
Вспомогательные функции
"""

import numpy as np
from typing import Tuple


def normalize_vector(v: np.ndarray) -> np.ndarray:
    """Нормализует вектор"""
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        return v
    return v / norm


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """
    Создает матрицу look-at для камеры
    
    Args:
        eye: Позиция камеры
        target: Точка, на которую смотрит камера
        up: Вектор "вверх"
        
    Returns:
        4x4 матрица преобразования
    """
    forward = normalize_vector(target - eye)
    right = normalize_vector(np.cross(forward, up))
    up = normalize_vector(np.cross(right, forward))
    
    matrix = np.eye(4)
    matrix[0, :3] = right
    matrix[1, :3] = up
    matrix[2, :3] = -forward
    matrix[3, :3] = eye
    
    return matrix


def ease_in_out(t: float) -> float:
    """
    Ease-in-out функция для плавной анимации
    
    Args:
        t: Параметр от 0 до 1
        
    Returns:
        Скорректированное значение
    """
    return t * t * (3.0 - 2.0 * t)


def smooth_step(t: float) -> float:
    """Smooth step функция"""
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    """Линейная интерполяция"""
    return a + t * (b - a)


def slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """
    Сферическая линейная интерполяция для кватернионов
    
    Args:
        q1: Первый кватернион
        q2: Второй кватернион
        t: Параметр интерполяции (0-1)
        
    Returns:
        Интерполированный кватернион
    """
    dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
    
    if abs(dot) > 0.9995:
        # Кватернионы очень близки, используем линейную интерполяцию
        return normalize_vector(lerp(q1, q2, t))
    
    theta = np.arccos(abs(dot))
    sin_theta = np.sin(theta)
    
    w1 = np.sin((1 - t) * theta) / sin_theta
    w2 = np.sin(t * theta) / sin_theta
    
    if dot < 0:
        q2 = -q2
    
    return normalize_vector(w1 * q1 + w2 * q2)

