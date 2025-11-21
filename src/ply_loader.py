"""
Модуль для загрузки и парсинга PLY файлов в формате Gaussian Splatting
"""

import numpy as np
import struct
from typing import Tuple, Dict, List
from pathlib import Path


class PLYLoader:
    """Класс для загрузки PLY файлов Gaussian Splatting"""
    
    def __init__(self, filepath: str):
        """
        Инициализация загрузчика
        
        Args:
            filepath: Путь к PLY файлу
        """
        self.filepath = Path(filepath)
        self.header = {}
        self.chunks = None
        self.vertices = None
        
    def load(self) -> Dict:
        """
        Загружает PLY файл и парсит его структуру
        
        Returns:
            Словарь с данными сцены
        """
        with open(self.filepath, 'rb') as f:
            # Читаем заголовок
            self._parse_header(f)
            
            # Читаем chunks
            self.chunks = self._read_chunks(f)
            
            # Читаем vertices
            self.vertices = self._read_vertices(f)
            
        return {
            'chunks': self.chunks,
            'vertices': self.vertices,
            'bounds': self._calculate_bounds()
        }
    
    def _parse_header(self, f):
        """Парсит заголовок PLY файла"""
        line = f.readline().decode('ascii').strip()
        if line != 'ply':
            raise ValueError("Неверный формат PLY файла")
        
        line = f.readline().decode('ascii').strip()
        if 'binary_little_endian' not in line:
            raise ValueError("Поддерживается только binary_little_endian формат")
        
        self.header = {
            'format': 'binary_little_endian',
            'chunk_count': 0,
            'vertex_count': 0
        }
        
        while True:
            line = f.readline().decode('ascii').strip()
            if line.startswith('element chunk'):
                self.header['chunk_count'] = int(line.split()[-1])
            elif line.startswith('element vertex'):
                self.header['vertex_count'] = int(line.split()[-1])
            elif line == 'end_header':
                break
    
    def _read_chunks(self, f) -> np.ndarray:
        """Читает chunk элементы"""
        chunk_count = self.header['chunk_count']
        if chunk_count == 0:
            return None
        
        # Структура chunk: 6 floats (min/max x,y,z) + 6 floats (min/max scale) + 6 floats (min/max color)
        chunk_size = 18 * 4  # 18 floats по 4 байта
        chunks_data = f.read(chunk_count * chunk_size)
        
        chunks = np.frombuffer(chunks_data, dtype=np.float32).reshape(chunk_count, 18)
        
        return {
            'bounds': chunks[:, :6],  # min/max x,y,z
            'scales': chunks[:, 6:12],  # min/max scale x,y,z
            'colors': chunks[:, 12:18]  # min/max r,g,b
        }
    
    def _read_vertices(self, f) -> np.ndarray:
        """Читает vertex элементы"""
        vertex_count = self.header['vertex_count']
        if vertex_count == 0:
            return None
        
        # Каждый vertex: 4 uint32 (packed_position, packed_rotation, packed_scale, packed_color)
        vertex_size = 4 * 4  # 4 uint32 по 4 байта
        vertices_data = f.read(vertex_count * vertex_size)
        
        vertices = np.frombuffer(vertices_data, dtype=np.uint32).reshape(vertex_count, 4)
        
        return {
            'packed_data': vertices,
            'count': vertex_count
        }
    
    def _calculate_bounds(self) -> Dict:
        """Вычисляет границы сцены"""
        if self.chunks is None:
            return None
        
        bounds = self.chunks['bounds']
        min_bounds = bounds[:, :3].min(axis=0)  # min x, y, z
        max_bounds = bounds[:, 3:].max(axis=0)  # max x, y, z
        
        return {
            'min': min_bounds,
            'max': max_bounds,
            'center': (min_bounds + max_bounds) / 2,
            'size': max_bounds - min_bounds
        }
    
    def get_scene_info(self) -> Dict:
        """Возвращает информацию о сцене"""
        return {
            'filepath': str(self.filepath),
            'chunk_count': self.header['chunk_count'],
            'vertex_count': self.header['vertex_count'],
            'bounds': self._calculate_bounds()
        }


def unpack_position(packed: np.uint32) -> np.ndarray:
    """Распаковывает позицию из упакованного uint32"""
    # Gaussian Splatting использует специфичную упаковку
    # Это упрощенная версия - может потребоваться доработка
    x = (packed & 0x3FF) / 1023.0
    y = ((packed >> 10) & 0x3FF) / 1023.0
    z = ((packed >> 20) & 0x3FF) / 1023.0
    return np.array([x, y, z])


def get_point_cloud_bounds(vertices: Dict, chunks: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Получает границы point cloud из chunks
    
    Args:
        vertices: Словарь с данными вершин
        chunks: Словарь с данными chunks
        
    Returns:
        Tuple (min_bounds, max_bounds)
    """
    if chunks is None:
        return None, None
    
    bounds = chunks['bounds']
    min_bounds = bounds[:, :3].min(axis=0)
    max_bounds = bounds[:, 3:].max(axis=0)
    
    return min_bounds, max_bounds

