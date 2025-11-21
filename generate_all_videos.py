#!/usr/bin/env python3
"""
Скрипт для генерации Video 1 (Panorama Tour) для всех сцен
"""

import sys
from pathlib import Path
import subprocess
import time
from datetime import datetime

# Добавляем src в путь
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def generate_all_videos():
    """Генерирует Video 1 (Panorama Tour) для всех PLY файлов"""
    data_dir = Path('data')
    output_dir = Path('output')
    output_dir.mkdir(exist_ok=True)
    
    ply_files = sorted(list(data_dir.glob('*.ply')))
    
    if not ply_files:
        print("Не найдено PLY файлов в директории data/")
        return
    
    print("=" * 70)
    print("ГЕНЕРАЦИЯ VIDEO 1 (PANORAMA TOUR) ДЛЯ ВСЕХ СЦЕН")
    print("=" * 70)
    print(f"Найдено {len(ply_files)} PLY файлов")
    print(f"Начало: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    successful = []
    failed = []
    
    for idx, ply_file in enumerate(ply_files, 1):
        scene_name = ply_file.stem
        output_video = output_dir / f"{scene_name}_panorama.mp4"
        output_json = output_dir / f"{scene_name}_path.json"
        
        print(f"\n[{idx}/{len(ply_files)}] Обработка: {scene_name}")
        print("-" * 70)
        
        # Удаляем старые файлы перед генерацией новых
        if output_video.exists():
            output_video.unlink()
            print(f"✓ Удалено старое видео: {output_video.name}")
        if output_json.exists():
            output_json.unlink()
        
        start_time = time.time()
        
        # Генерируем видео
        # Оптимизированные параметры для быстрой генерации (~20 минут на сцену)
        cmd = [
            'python3', 'src/main.py',
            '--input', str(ply_file),
            '--output', str(output_video),
            '--mode', 'panorama',
            '--duration', '30',  # 30 секунд для панорамного тура
            '--fps', '20',  # 20 FPS для баланса качества/скорости
            '--width', '1280',  # HD разрешение
            '--height', '720',
            '--export-path', str(output_json)
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)  # 2 часа таймаут
            elapsed = time.time() - start_time
            
            if result.returncode == 0:
                if output_video.exists():
                    file_size = output_video.stat().st_size / (1024 * 1024)  # MB
                    print(f"✓ Видео создано: {output_video.name} ({file_size:.1f} MB)")
                    print(f"✓ Путь экспортирован: {output_json.name}")
                    print(f"✓ Время генерации: {elapsed/60:.1f} минут")
                    successful.append(scene_name)
                else:
                    print(f"✗ Видео не создано (файл отсутствует)")
                    failed.append(scene_name)
            else:
                print(f"✗ Ошибка при генерации видео (код: {result.returncode})")
                if result.stderr:
                    print(f"  Ошибка: {result.stderr[:500]}")
                failed.append(scene_name)
        except subprocess.TimeoutExpired:
            print(f"✗ Таймаут при генерации видео (превышен лимит 2 часа)")
            failed.append(scene_name)
        except Exception as e:
            print(f"✗ Ошибка: {e}")
            failed.append(scene_name)
    
    # Итоговая статистика
    print("\n" + "=" * 70)
    print("ИТОГИ ГЕНЕРАЦИИ")
    print("=" * 70)
    print(f"Успешно: {len(successful)}/{len(ply_files)}")
    if successful:
        print(f"  ✓ {', '.join(successful)}")
    if failed:
        print(f"Ошибки: {len(failed)}/{len(ply_files)}")
        print(f"  ✗ {', '.join(failed)}")
    print(f"\nЗавершено: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

if __name__ == '__main__':
    generate_all_videos()

