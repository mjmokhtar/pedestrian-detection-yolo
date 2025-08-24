"""
Utility functions untuk Pedestrian Rider Detector
"""

import cv2
import numpy as np
import os
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
from datetime import datetime

def setup_folders(folders: List[str]):
    """
    Buat folder-folder yang diperlukan
    
    Args:
        folders: List nama folder yang akan dibuat
    """
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"Folder created/verified: {folder}")

def get_image_files(folder_path: str, extensions: List[str] = None) -> List[Path]:
    """
    FIXED: Get semua file image dari folder - NO DUPLICATES
    
    Args:
        folder_path: Path ke folder
        extensions: List ekstensi file yang diterima
    
    Returns:
        List Path object dari file image (unique only)
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    folder = Path(folder_path)
    if not folder.exists():
        return []
    
    # Use set to avoid duplicates based on filename
    unique_files = {}
    
    # Normalize extensions to lowercase for case-insensitive comparison
    normalized_extensions = [ext.lower() for ext in extensions]
    
    for file in folder.iterdir():
        if file.is_file():
            file_ext_lower = file.suffix.lower()
            if file_ext_lower in normalized_extensions:
                # Use lowercase filename as key to avoid case duplicates
                file_key = file.name.lower()
                
                # Only add if not already exists (avoid duplicates)
                if file_key not in unique_files:
                    unique_files[file_key] = file
                else:
                    print(f"⚠️  Skipping duplicate: {file.name}")
    
    # Return sorted list of unique files
    return sorted(list(unique_files.values()), key=lambda x: x.name)

# TAMBAHAN: Debug function untuk image files
def debug_image_folder(folder_path: str = 'input/images'):
    """
    DEBUG: Check apa saja file yang ada di image folder
    """
    folder = Path(folder_path)
    print(f"🔍 Debugging image files in: {folder.absolute()}")
    print(f"📁 Folder exists: {folder.exists()}")
    
    if folder.exists():
        all_files = list(folder.iterdir())
        print(f"📄 Total files in folder: {len(all_files)}")
        
        # Show all files
        for file in all_files:
            print(f"   - {file.name} (is_file: {file.is_file()}, ext: {file.suffix})")
        
        # Check image extensions
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        # Using the fixed function
        image_files = get_image_files(folder_path, image_extensions)
        
        print(f"\n🖼️  Image files found (after deduplication): {len(image_files)}")
        for i, img in enumerate(image_files, 1):
            print(f"   {i}. {img.name}")
        
        # Check for potential duplicates manually
        all_image_files = []
        for file in all_files:
            if file.is_file() and file.suffix.lower() in [ext.lower() for ext in image_extensions]:
                all_image_files.append(file)
        
        print(f"\n📊 Total image files before deduplication: {len(all_image_files)}")
        print(f"📊 Total image files after deduplication: {len(image_files)}")
        
        if len(all_image_files) != len(image_files):
            print(f"⚠️  Found {len(all_image_files) - len(image_files)} duplicate(s)")
    else:
        print("❌ Folder does not exist!")
        
def resize_image_if_needed(image: np.ndarray, max_size: Tuple[int, int] = (1920, 1080)) -> np.ndarray:
    """
    Resize image jika terlalu besar
    
    Args:
        image: Input image
        max_size: Maximum size (width, height)
    
    Returns:
        Resized image
    """
    height, width = image.shape[:2]
    max_width, max_height = max_size
    
    if width > max_width or height > max_height:
        # Calculate scaling factor
        scale_width = max_width / width
        scale_height = max_height / height
        scale = min(scale_width, scale_height)
        
        # New dimensions
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize
        resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return resized_image
    
    return image

def calculate_iou(box1: List[int], box2: List[int]) -> float:
    """
    Calculate Intersection over Union (IoU) antara dua bounding box
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        IoU value (0.0 - 1.0)
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def calculate_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
    """
    Calculate Euclidean distance antara dua titik
    
    Args:
        point1: (x1, y1)
        point2: (x2, y2)
    
    Returns:
        Distance
    """
    return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)

def get_bbox_center(bbox: List[int]) -> Tuple[float, float]:
    """
    Get center point dari bounding box
    
    Args:
        bbox: [x1, y1, x2, y2]
    
    Returns:
        (center_x, center_y)
    """
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def get_bbox_area(bbox: List[int]) -> int:
    """
    Calculate area dari bounding box
    
    Args:
        bbox: [x1, y1, x2, y2]
    
    Returns:
        Area dalam pixel
    """
    x1, y1, x2, y2 = bbox
    return (x2 - x1) * (y2 - y1)

def get_bbox_aspect_ratio(bbox: List[int]) -> float:
    """
    Calculate aspect ratio (width/height) dari bounding box
    
    Args:
        bbox: [x1, y1, x2, y2]
    
    Returns:
        Aspect ratio
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    return width / height if height > 0 else 0

def filter_overlapping_detections(detections: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
    """
    Filter deteksi yang overlap berlebihan
    
    Args:
        detections: List deteksi dengan key 'bbox'
        iou_threshold: Threshold IoU untuk menghapus overlap
    
    Returns:
        Filtered detections
    """
    if not detections:
        return []
    
    # Sort by confidence (descending)
    sorted_detections = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    
    filtered = []
    
    for detection in sorted_detections:
        # Check overlap dengan deteksi yang sudah difilter
        keep = True
        for filtered_detection in filtered:
            iou = calculate_iou(detection['bbox'], filtered_detection['bbox'])
            if iou > iou_threshold:
                keep = False
                break
        
        if keep:
            filtered.append(detection)
    
    return filtered

def save_json_result(data: Dict, file_path: str, pretty: bool = True):
    """
    Save result ke JSON file
    
    Args:
        data: Data yang akan disave
        file_path: Path file output
        pretty: Format JSON dengan indentasi
    """
    try:
        with open(file_path, 'w') as f:
            if pretty:
                json.dump(data, f, indent=2, ensure_ascii=False)
            else:
                json.dump(data, f, ensure_ascii=False)
    except Exception as e:
        logging.error(f"Failed to save JSON: {e}")

def load_json_result(file_path: str) -> Optional[Dict]:
    """
    Load result dari JSON file
    
    Args:
        file_path: Path file input
    
    Returns:
        Data atau None jika gagal
    """
    try:
        with open(file_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.error(f"Failed to load JSON: {e}")
        return None

def create_summary_image(results: List[Dict], output_path: str):
    """
    Create image summary dari hasil deteksi
    
    Args:
        results: List hasil deteksi
        output_path: Path untuk save summary image
    """
    # Create blank image untuk summary
    img_height = 400
    img_width = 600
    summary_img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    
    # Background putih
    summary_img.fill(255)
    
    # Title
    cv2.putText(summary_img, "DETECTION SUMMARY", (150, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Statistics
    total_images = len(results)
    total_pedestrians = sum([r.get('pedestrians', 0) for r in results])
    total_riders = sum([r.get('riders', 0) for r in results])
    total_vehicles = sum([r.get('vehicles', 0) for r in results])
    
    stats = [
        f"Images Processed: {total_images}",
        f"Total Pedestrians: {total_pedestrians}",
        f"Total Riders: {total_riders}",
        f"Total Vehicles: {total_vehicles}",
        f"Total Detections: {total_pedestrians + total_riders + total_vehicles}"
    ]
    
    # Draw statistics
    y_start = 100
    for i, stat in enumerate(stats):
        cv2.putText(summary_img, stat, (50, y_start + i*40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(summary_img, f"Generated: {timestamp}", (50, 350), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
    
    # Save summary image
    cv2.imwrite(output_path, summary_img)

def validate_image(image_path: str) -> bool:
    """
    Validate apakah file adalah image yang valid
    
    Args:
        image_path: Path ke file image
    
    Returns:
        True jika valid, False jika tidak
    """
    try:
        image = cv2.imread(image_path)
        return image is not None
    except:
        return False

def get_image_info(image_path: str) -> Optional[Dict]:
    """
    Get informasi dari image file
    
    Args:
        image_path: Path ke file image
    
    Returns:
        Dict dengan info image atau None
    """
    try:
        image = cv2.imread(image_path)
        if image is not None:
            height, width, channels = image.shape
            file_size = os.path.getsize(image_path)
            
            return {
                'path': image_path,
                'width': width,
                'height': height,
                'channels': channels,
                'file_size_bytes': file_size,
                'file_size_mb': round(file_size / (1024*1024), 2)
            }
    except Exception as e:
        logging.error(f"Failed to get image info: {e}")
    
    return None

def create_detection_grid(images_and_results: List[Tuple], output_path: str, grid_size: Tuple[int, int] = (2, 2)):
    """
    Create grid dari beberapa hasil deteksi
    
    Args:
        images_and_results: List of (image, result) tuples
        output_path: Path untuk save grid image
        grid_size: (rows, cols) untuk grid
    """
    if not images_and_results:
        return
    
    rows, cols = grid_size
    max_images = rows * cols
    
    # Resize images untuk grid
    target_size = (300, 200)  # Small size untuk grid
    grid_images = []
    
    for i, (image, result) in enumerate(images_and_results[:max_images]):
        # Resize image
        resized = cv2.resize(image, target_size)
        
        # Add text overlay dengan summary
        pedestrians = result.get('pedestrians', 0)
        riders = result.get('riders', 0)
        
        cv2.putText(resized, f"P:{pedestrians} R:{riders}", (10, 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        grid_images.append(resized)
    
    # Fill remaining slots dengan blank images
    while len(grid_images) < max_images:
        blank = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
        cv2.putText(blank, "No Image", (80, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        grid_images.append(blank)
    
    # Create grid
    grid_rows = []
    for r in range(rows):
        row_images = grid_images[r*cols:(r+1)*cols]
        grid_row = np.hstack(row_images)
        grid_rows.append(grid_row)
    
    final_grid = np.vstack(grid_rows)
    
    # Save grid
    cv2.imwrite(output_path, final_grid)

def benchmark_performance(func, *args, iterations: int = 1):
    """
    Benchmark performance dari sebuah function
    
    Args:
        func: Function yang akan di-benchmark
        *args: Arguments untuk function
        iterations: Jumlah iterasi
    
    Returns:
        Dict dengan timing information
    """
    import time
    
    times = []
    results = []
    
    for i in range(iterations):
        start_time = time.time()
        result = func(*args)
        end_time = time.time()
        
        times.append(end_time - start_time)
        if i == 0:  # Store first result
            results.append(result)
    
    return {
        'average_time': np.mean(times),
        'min_time': np.min(times),
        'max_time': np.max(times),
        'std_time': np.std(times),
        'total_time': np.sum(times),
        'iterations': iterations,
        'result': results[0] if results else None
    }

def create_progress_callback(total_items: int):
    """
    Create callback function untuk menampilkan progress
    
    Args:
        total_items: Total jumlah item yang akan diproses
    
    Returns:
        Callback function
    """
    def progress_callback(current_item: int, item_name: str = ""):
        percentage = (current_item / total_items) * 100
        bar_length = 30
        filled_length = int(bar_length * current_item // total_items)
        bar = '█' * filled_length + '-' * (bar_length - filled_length)
        
        print(f'\rProgress: |{bar}| {percentage:.1f}% ({current_item}/{total_items}) {item_name}', end='')
        
        if current_item == total_items:
            print()  # New line setelah selesai
    
    return progress_callback

# Logger utility
def setup_logger(name: str, log_file: str, level: str = 'INFO') -> logging.Logger:
    """
    Setup custom logger
    
    Args:
        name: Logger name
        log_file: Path ke log file
        level: Log level (DEBUG, INFO, WARNING, ERROR)
    
    Returns:
        Configured logger
    """
    # Create logs directory
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Create formatters
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

# Image enhancement utilities
def enhance_image_for_detection(image: np.ndarray) -> np.ndarray:
    """
    Enhance image untuk meningkatkan akurasi deteksi
    
    Args:
        image: Input image
    
    Returns:
        Enhanced image
    """
    # Convert ke LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    
    # Merge kembali
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    # Noise reduction
    enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
    
    return enhanced

def create_detection_report(summary_data: Dict, output_path: str):
    """
    Create detailed text report dari hasil deteksi
    
    Args:
        summary_data: Summary data dari processing
        output_path: Path untuk save report
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report_content = f"""
PEDESTRIAN VS RIDER DETECTION REPORT
=====================================

Generated: {timestamp}

SUMMARY STATISTICS:
------------------
Total Images Processed: {summary_data.get('total_images_processed', 0)}
Total Pedestrians: {summary_data.get('total_pedestrians', 0)}
Total Riders: {summary_data.get('total_riders', 0)}
Total Vehicles: {summary_data.get('total_vehicles', 0)}
Total Detections: {summary_data.get('total_detections', 0)}

BREAKDOWN BY IMAGE:
------------------
"""
    
    # Individual results
    for i, result in enumerate(summary_data.get('individual_results', []), 1):
        report_content += f"""
Image {i}:
  - Pedestrians: {result.get('pedestrians', 0)}
  - Riders: {result.get('riders', 0)}
  - Vehicles: {result.get('vehicles', 0)}
  - Total: {result.get('total_detections', 0)}
"""
    
    # Save report
    with open(output_path, 'w') as f:
        f.write(report_content)

# Validation utilities
def validate_detection_result(result: Dict) -> bool:
    """
    Validate format dari detection result
    
    Args:
        result: Detection result dict
    
    Returns:
        True jika valid
    """
    required_keys = ['total_detections', 'persons', 'vehicles', 'pedestrians', 'riders']
    
    for key in required_keys:
        if key not in result:
            return False
        
        if not isinstance(result[key], int) or result[key] < 0:
            return False
    
    return True

# TAMBAHKAN FUNCTION INI KE utils.py KAMU

def get_video_files(folder_path: str, extensions: List[str] = None) -> List[Path]:
    """
    Get semua file video dari folder (FIXED: no duplicates)
    
    Args:
        folder_path: Path ke folder
        extensions: List ekstensi file yang diterima
    
    Returns:
        List Path object dari file video
    """
    if extensions is None:
        extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    
    folder = Path(folder_path)
    if not folder.exists():
        return []
    
    # FIXED: Use set to avoid duplicates
    video_files = set()
    
    # Get all files in folder
    for file in folder.iterdir():
        if file.is_file():
            # Check if extension matches (case-insensitive)
            file_ext_lower = file.suffix.lower()
            if file_ext_lower in [ext.lower() for ext in extensions]:
                video_files.add(file)
    
    return sorted(list(video_files))

def debug_video_folder(folder_path: str = 'input/videos'):
    """
    Debug apa saja file yang ada di video folder
    """
    folder = Path(folder_path)
    print(f"🔍 Checking folder: {folder.absolute()}")
    print(f"📁 Folder exists: {folder.exists()}")
    
    if folder.exists():
        all_files = list(folder.iterdir())
        print(f"📄 Total files: {len(all_files)}")
        
        for file in all_files:
            print(f"   - {file.name} (is_file: {file.is_file()}, ext: {file.suffix})")
        
        video_files = get_video_files(folder_path)
        print(f"🎥 Video files found: {len(video_files)}")
        for vf in video_files:
            print(f"   ✅ {vf.name}")
    else:
        print("❌ Folder does not exist!")

def select_video_file(folder_path: str = 'input/videos') -> Optional[Path]:
    """
    Interactive selection of video file
    """
    video_files = get_video_files(folder_path)
    
    if not video_files:
        print(f"❌ No video files found in '{folder_path}'")
        return None
    
    if len(video_files) == 1:
        print(f"📹 Found 1 video: {video_files[0].name}")
        return video_files[0]
    
    print(f"📹 Found {len(video_files)} videos:")
    for i, vf in enumerate(video_files, 1):
        print(f"   {i}. {vf.name}")
    
    try:
        choice = int(input(f"Select video (1-{len(video_files)}): ")) - 1
        if 0 <= choice < len(video_files):
            return video_files[choice]
        else:
            print("❌ Invalid choice")
            return None
    except ValueError:
        print("❌ Please enter a number")
        return None

def get_unique_video_files(input_folder='input/videos'):
    """
    Helper function untuk get unique video files - NO DUPLICATES
    """
    input_path = Path(input_folder)
    
    if not input_path.exists():
        return []
    
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    video_files = {}  # Dict untuk deduplication
    
    for file in input_path.iterdir():
        if file.is_file():
            ext_lower = file.suffix.lower()
            if ext_lower in video_extensions:
                # Use lowercase filename as key
                file_key = file.name.lower()
                if file_key not in video_files:
                    video_files[file_key] = file
    
    return sorted(list(video_files.values()), key=lambda x: x.name)


# Add to utils.py - Support for track stabilization

def filter_overlapping_detections(detections: List[Dict], iou_threshold: float = 0.3) -> List[Dict]:
    """
    UPDATED: Filter deteksi yang overlap berlebihan dengan track_id preservation
    
    Args:
        detections: List deteksi dengan key 'bbox' dan optional 'track_id', 'stable_track_id'
        iou_threshold: Threshold IoU untuk menghapus overlap
    
    Returns:
        Filtered detections dengan preserved tracking info
    """
    if not detections:
        return []
    
    # Sort by confidence (descending)
    sorted_detections = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    
    filtered = []
    
    for detection in sorted_detections:
        # Check overlap dengan deteksi yang sudah difilter
        keep = True
        for filtered_detection in filtered:
            iou = calculate_iou(detection['bbox'], filtered_detection['bbox'])
            if iou > iou_threshold:
                # Special handling: keep detection with stable_track_id if available
                if detection.get('stable_track_id') and not filtered_detection.get('stable_track_id'):
                    # Remove the previously filtered detection and add this one
                    filtered.remove(filtered_detection)
                    break
                else:
                    keep = False
                    break
        
        if keep:
            filtered.append(detection)
    
    return filtered

def save_json_result_with_tracking(data: Dict, file_path: str, pretty: bool = True):
    """
    UPDATED: Save result ke JSON file dengan tracking info
    
    Args:
        data: Data yang akan disave (termasuk tracking info)
        file_path: Path file output
        pretty: Format JSON dengan indentasi
    """
    try:
        # Clean tracking data untuk JSON serialization
        clean_data = clean_tracking_data(data)
        
        with open(file_path, 'w') as f:
            if pretty:
                json.dump(clean_data, f, indent=2, ensure_ascii=False)
            else:
                json.dump(clean_data, f, ensure_ascii=False)
    except Exception as e:
        logging.error(f"Failed to save JSON with tracking: {e}")

def clean_tracking_data(data: Dict) -> Dict:
    """
    Clean tracking data untuk JSON serialization
    
    Args:
        data: Raw data dengan tracking info
    
    Returns:
        Cleaned data
    """
    if isinstance(data, dict):
        cleaned = {}
        for key, value in data.items():
            if key == 'track_ids' and isinstance(value, set):
                # Convert set to list
                cleaned[key] = list(value)
            elif isinstance(value, (dict, list)):
                cleaned[key] = clean_tracking_data(value)
            else:
                cleaned[key] = value
        return cleaned
    elif isinstance(data, list):
        return [clean_tracking_data(item) for item in data]
    else:
        return data

def create_tracking_summary_image(results: List[Dict], output_path: str):
    """
    BARU: Create image summary dari hasil tracking
    
    Args:
        results: List hasil tracking
        output_path: Path untuk save summary image
    """
    # Create blank image untuk summary
    img_height = 500
    img_width = 700
    summary_img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    
    # Background putih
    summary_img.fill(255)
    
    # Title
    cv2.putText(summary_img, "TRACKING SUMMARY", (200, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    
    # Collect tracking statistics
    total_frames = len(results)
    total_stable_tracks = 0
    total_active_tracks = 0
    total_pedestrians = 0
    total_riders = 0
    total_vehicles = 0
    
    # Track stability metrics
    track_stabilities = []
    track_continuities = []
    
    for result in results:
        tracking_summary = result.get('tracking_summary', {})
        total_stable_tracks = max(total_stable_tracks, tracking_summary.get('total_stable_tracks', 0))
        total_active_tracks = max(total_active_tracks, tracking_summary.get('active_tracks', 0))
        
        total_pedestrians += result.get('pedestrians', 0)
        total_riders += result.get('riders', 0)
        total_vehicles += result.get('vehicles', 0)
        
        # Collect stability scores
        track_details = tracking_summary.get('track_details', {})
        for track_id, details in track_details.items():
            track_stabilities.append(details.get('stability_score', 0))
            if details.get('frame_span', 0) > 0:
                continuity = details.get('frames_detected', 0) / details.get('frame_span', 1)
                track_continuities.append(continuity)
    
    # Calculate averages
    avg_stability = np.mean(track_stabilities) if track_stabilities else 0
    avg_continuity = np.mean(track_continuities) if track_continuities else 0
    
    # Main statistics
    stats = [
        f"Frames Processed: {total_frames}",
        f"Total Stable Tracks: {total_stable_tracks}",
        f"Max Active Tracks: {total_active_tracks}",
        f"Avg Track Stability: {avg_stability:.2f}",
        f"Avg Track Continuity: {avg_continuity:.2f}",
        "",
        f"Total Pedestrians: {total_pedestrians}",
        f"Total Riders: {total_riders}",
        f"Total Vehicles: {total_vehicles}",
        f"Total Detections: {total_pedestrians + total_riders + total_vehicles}"
    ]
    
    # Draw statistics
    y_start = 80
    for i, stat in enumerate(stats):
        if stat:  # Skip empty strings
            cv2.putText(summary_img, stat, (50, y_start + i*30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Draw tracking quality indicators
    quality_y = 350
    cv2.putText(summary_img, "TRACKING QUALITY:", (50, quality_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    
    # Stability indicator
    stability_color = (0, 255, 0) if avg_stability > 0.8 else (0, 165, 255) if avg_stability > 0.6 else (0, 0, 255)
    cv2.rectangle(summary_img, (250, quality_y-20), (250 + int(avg_stability*200), quality_y-5), stability_color, -1)
    cv2.putText(summary_img, f"Stability: {avg_stability:.2f}", (460, quality_y-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Continuity indicator
    continuity_color = (0, 255, 0) if avg_continuity > 0.8 else (0, 165, 255) if avg_continuity > 0.6 else (0, 0, 255)
    cv2.rectangle(summary_img, (250, quality_y+10), (250 + int(avg_continuity*200), quality_y+25), continuity_color, -1)
    cv2.putText(summary_img, f"Continuity: {avg_continuity:.2f}", (460, quality_y+20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Legend
    legend_y = 420
    cv2.putText(summary_img, "Quality Legend:", (50, legend_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    # Green - High quality
    cv2.rectangle(summary_img, (50, legend_y+10), (70, legend_y+25), (0, 255, 0), -1)
    cv2.putText(summary_img, "High (>0.8)", (80, legend_y+22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Orange - Medium quality
    cv2.rectangle(summary_img, (200, legend_y+10), (220, legend_y+25), (0, 165, 255), -1)
    cv2.putText(summary_img, "Medium (0.6-0.8)", (230, legend_y+22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Red - Low quality
    cv2.rectangle(summary_img, (400, legend_y+10), (420, legend_y+25), (0, 0, 255), -1)
    cv2.putText(summary_img, "Low (<0.6)", (430, legend_y+22), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(summary_img, f"Generated: {timestamp}", (50, 470), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
    
    # Save summary image
    cv2.imwrite(output_path, summary_img)

def create_tracking_report(summary_data: Dict, output_path: str):
    """
    BARU: Create detailed tracking report
    
    Args:
        summary_data: Summary data dengan tracking info
        output_path: Path untuk save report
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report_content = f"""
PEDESTRIAN VS RIDER DETECTION - TRACKING REPORT
===============================================

Generated: {timestamp}

SUMMARY STATISTICS:
------------------
Total Frames Processed: {summary_data.get('total_frames_processed', 0)}
Total Stable Tracks: {summary_data.get('total_stable_tracks', 0)}
Total Active Tracks: {summary_data.get('total_active_tracks', 0)}

Total Pedestrians: {summary_data.get('total_pedestrians', 0)}
Total Riders: {summary_data.get('total_riders', 0)}
Total Vehicles: {summary_data.get('total_vehicles', 0)}
Total Detections: {summary_data.get('total_detections', 0)}

TRACKING QUALITY METRICS:
------------------------
Average Track Stability: {summary_data.get('avg_track_stability', 0):.3f}
Average Track Continuity: {summary_data.get('avg_track_continuity', 0):.3f}
Track ID Consistency: {summary_data.get('track_id_consistency', 0):.3f}

TRACK DETAILS:
--------------
"""
    
    # Individual track details
    track_details = summary_data.get('detailed_tracks', {})
    for track_id, details in track_details.items():
        report_content += f"""
{track_id}:
  - Object Type: {details.get('class', 'unknown')}
  - Frames Detected: {details.get('frames_detected', 0)}
  - Frame Span: {details.get('frame_span', 0)}
  - Stability Score: {details.get('stability_score', 0):.3f}
  - Original Track IDs Used: {details.get('track_ids_used', [])}
  - Is Group Track: {details.get('is_group', False)}
"""
    
    # Performance analysis
    report_content += f"""

PERFORMANCE ANALYSIS:
--------------------
Tracking Challenges Detected:
- ID Switching Events: {summary_data.get('id_switches', 0)}
- Track Fragmentation: {summary_data.get('fragmented_tracks', 0)}
- Group Formations: {summary_data.get('group_formations', 0)}

Recommendations:
"""
    
    # Add recommendations based on metrics
    avg_stability = summary_data.get('avg_track_stability', 0)
    avg_continuity = summary_data.get('avg_track_continuity', 0)
    
    if avg_stability < 0.6:
        report_content += "- Consider adjusting IoU thresholds for better track matching\n"
    if avg_continuity < 0.7:
        report_content += "- Increase max_missing_frames for better track persistence\n"
    if summary_data.get('id_switches', 0) > 10:
        report_content += "- Review group detection parameters to reduce ID switches\n"
    
    report_content += f"""

FRAME-BY-FRAME BREAKDOWN:
------------------------
"""
    
    # Frame details if available
    for i, result in enumerate(summary_data.get('frame_results', []), 1):
        tracking_info = result.get('tracking_summary', {})
        report_content += f"Frame {i}: P:{result.get('pedestrians', 0)} R:{result.get('riders', 0)} V:{result.get('vehicles', 0)} ST:{tracking_info.get('total_stable_tracks', 0)} AT:{tracking_info.get('active_tracks', 0)}\n"
    
    # Save report
    with open(output_path, 'w') as f:
        f.write(report_content)

def analyze_track_performance(video_summary: Dict) -> Dict:
    """
    BARU: Analyze tracking performance dari video summary
    
    Args:
        video_summary: Summary dari video processing dengan tracking
    
    Returns:
        Performance analysis dict
    """
    frame_results = video_summary.get('frame_results', [])
    
    if not frame_results:
        return {}
    
    # Collect metrics
    all_stabilities = []
    all_continuities = []
    id_switches = 0
    fragmented_tracks = 0
    group_formations = 0
    
    track_history = {}
    
    for frame_result in frame_results:
        tracking_summary = frame_result.get('tracking_summary', {})
        track_details = tracking_summary.get('track_details', {})
        
        for track_id, details in track_details.items():
            stability = details.get('stability_score', 0)
            all_stabilities.append(stability)
            
            if details.get('frame_span', 0) > 0:
                continuity = details.get('frames_detected', 0) / details.get('frame_span', 1)
                all_continuities.append(continuity)
            
            # Track ID switching analysis
            track_ids_used = details.get('track_ids_used', [])
            if len(track_ids_used) > 1:
                id_switches += len(track_ids_used) - 1
            
            # Fragmentation analysis
            if continuity < 0.5 and details.get('frame_span', 0) > 5:
                fragmented_tracks += 1
            
            # Group formation analysis
            if details.get('is_group', False):
                group_formations += 1
            
            # Store for historical analysis
            if track_id not in track_history:
                track_history[track_id] = details
    
    # Calculate overall metrics
    performance = {
        'avg_track_stability': np.mean(all_stabilities) if all_stabilities else 0,
        'avg_track_continuity': np.mean(all_continuities) if all_continuities else 0,
        'track_id_consistency': 1.0 - (id_switches / max(len(track_history), 1)),
        'id_switches': id_switches,
        'fragmented_tracks': fragmented_tracks,
        'group_formations': group_formations,
        'total_stable_tracks': len(track_history),
        'detailed_tracks': track_history
    }
    
    return performance

def export_tracking_data_csv(video_summary: Dict, output_path: str):
    """
    BARU: Export tracking data ke CSV untuk analysis
    
    Args:
        video_summary: Summary dengan tracking data
        output_path: Path untuk CSV file
    """
    try:
        import pandas as pd
        
        # Prepare data for CSV
        tracking_data = []
        
        frame_results = video_summary.get('frame_results', [])
        for frame_result in frame_results:
            frame_number = frame_result.get('frame', 0)
            tracking_summary = frame_result.get('tracking_summary', {})
            track_details = tracking_summary.get('track_details', {})
            
            for track_id, details in track_details.items():
                tracking_data.append({
                    'frame': frame_number,
                    'stable_track_id': track_id,
                    'object_class': details.get('class', 'unknown'),
                    'frames_detected': details.get('frames_detected', 0),
                    'frame_span': details.get('frame_span', 0),
                    'stability_score': details.get('stability_score', 0),
                    'track_ids_used': ';'.join(map(str, details.get('track_ids_used', []))),
                    'is_group': details.get('is_group', False),
                    'continuity': details.get('frames_detected', 0) / max(details.get('frame_span', 1), 1)
                })
        
        # Create DataFrame and save
        df = pd.DataFrame(tracking_data)
        df.to_csv(output_path, index=False)
        
    except ImportError:
        # Fallback to manual CSV writing
        with open(output_path, 'w') as f:
            # Write header
            f.write("frame,stable_track_id,object_class,frames_detected,frame_span,stability_score,track_ids_used,is_group,continuity\n")
            
            # Write data
            frame_results = video_summary.get('frame_results', [])
            for frame_result in frame_results:
                frame_number = frame_result.get('frame', 0)
                tracking_summary = frame_result.get('tracking_summary', {})
                track_details = tracking_summary.get('track_details', {})
                
                for track_id, details in track_details.items():
                    continuity = details.get('frames_detected', 0) / max(details.get('frame_span', 1), 1)
                    track_ids_str = ';'.join(map(str, details.get('track_ids_used', [])))
                    
                    f.write(f"{frame_number},{track_id},{details.get('class', 'unknown')},")
                    f.write(f"{details.get('frames_detected', 0)},{details.get('frame_span', 0)},")
                    f.write(f"{details.get('stability_score', 0):.3f},{track_ids_str},")
                    f.write(f"{details.get('is_group', False)},{continuity:.3f}\n")

def visualize_track_timeline(video_summary: Dict, output_path: str):
    """
    BARU: Create visual timeline dari tracks
    
    Args:
        video_summary: Summary dengan tracking data
        output_path: Path untuk timeline image
    """
    frame_results = video_summary.get('frame_results', [])
    if not frame_results:
        return
    
    # Collect all unique tracks
    all_tracks = set()
    for frame_result in frame_results:
        tracking_summary = frame_result.get('tracking_summary', {})
        track_details = tracking_summary.get('track_details', {})
        all_tracks.update(track_details.keys())
    
    # Create timeline image
    total_frames = len(frame_results)
    track_count = len(all_tracks)
    
    img_width = max(800, total_frames * 2)
    img_height = max(400, track_count * 20 + 100)
    timeline_img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    timeline_img.fill(255)
    
    # Title
    cv2.putText(timeline_img, "TRACK TIMELINE", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Draw timeline for each track
    sorted_tracks = sorted(all_tracks)
    for i, track_id in enumerate(sorted_tracks):
        y_pos = 60 + i * 20
        
        # Track label
        cv2.putText(timeline_img, track_id, (10, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        # Draw frame presence
        for j, frame_result in enumerate(frame_results):
            tracking_summary = frame_result.get('tracking_summary', {})
            track_details = tracking_summary.get('track_details', {})
            
            x_pos = 120 + j * 2
            
            if track_id in track_details:
                # Track is present in this frame
                stability = track_details[track_id].get('stability_score', 0)
                
                # Color based on stability
                if stability > 0.8:
                    color = (0, 255, 0)  # Green - high stability
                elif stability > 0.6:
                    color = (0, 165, 255)  # Orange - medium stability
                else:
                    color = (0, 0, 255)  # Red - low stability
                
                cv2.rectangle(timeline_img, (x_pos, y_pos-8), (x_pos+2, y_pos+2), color, -1)
    
    # Legend
    legend_y = img_height - 40
    cv2.putText(timeline_img, "Stability:", (10, legend_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.rectangle(timeline_img, (100, legend_y-10), (110, legend_y), (0, 255, 0), -1)
    cv2.putText(timeline_img, "High", (115, legend_y-2), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    cv2.rectangle(timeline_img, (160, legend_y-10), (170, legend_y), (0, 165, 255), -1)
    cv2.putText(timeline_img, "Med", (175, legend_y-2), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    cv2.rectangle(timeline_img, (210, legend_y-10), (220, legend_y), (0, 0, 255), -1)
    cv2.putText(timeline_img, "Low", (225, legend_y-2), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Save timeline
    cv2.imwrite(output_path, timeline_img)