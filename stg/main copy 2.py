import cv2
import numpy as np
from ultralytics import YOLO
import math
import os
from pathlib import Path
import json
from datetime import datetime
import logging
from config import Config  # IMPORT CONFIG

class PedestrianRiderDetector:
    def __init__(self, model_path=None):
        """
        Initialize detector dengan YOLO model dan Config
        """
        # Setup logging
        self.setup_logging()
        
        # Load configuration
        self.config = Config()
        
        # Load YOLO model
        model_path = model_path or self.config.YOLO_MODEL_PATH
        try:
            self.model = YOLO(model_path)
            self.logger.info(f"Model loaded successfully: {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
        
        # Target classes dari config
        self.target_classes = self.config.TARGET_CLASSES
        
        # Warna dari config
        self.colors = self.config.COLORS
        
        # Buat folder output jika belum ada
        self.create_output_folders()
        
        # Store current image untuk context analysis
        self.current_image = None
    
    def setup_logging(self):
        """Setup logging"""
        os.makedirs('logs', exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/detector.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def create_output_folders(self):
        """Buat folder output yang diperlukan"""
        folders = ['output/images', 'output/videos', 'input/images', 'input/videos', 'logs']
        for folder in folders:
            os.makedirs(folder, exist_ok=True)
    
    def detect_objects(self, image):
        """
        ENHANCED: Deteksi objek dengan motorcycle-specific optimizations
        """
        try:
            # MOTORCYCLE DETECTION ENHANCEMENT
            results = self.model(image, verbose=False, 
                               conf=0.4,  # LOWER threshold for motorcycles
                               iou=0.5,   # Better NMS for overlapping vehicles
                               imgsz=640, # Optimal size for vehicle detection
                               max_det=50) # Allow more detections
            
            detections = []
            motorcycle_detections = []  # Special handling for motorcycles
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box information
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        # MOTORCYCLE-SPECIFIC FILTERING
                        if cls in self.target_classes:
                            detection = {
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(conf),
                                'class': self.target_classes[cls],
                                'class_id': cls
                            }
                            
                            # ENHANCED MOTORCYCLE DETECTION
                            if cls == 3:  # motorcycle class
                                # LOWER confidence threshold for motorcycles
                                if conf > 0.3:  # More sensitive for motorcycles
                                    # Additional motorcycle validation
                                    if self.validate_motorcycle_detection(detection):
                                        motorcycle_detections.append(detection)
                                        detections.append(detection)
                            else:
                                # Standard threshold for other classes
                                if conf > 0.5:
                                    detections.append(detection)
            
            # MOTORCYCLE POST-PROCESSING
            if motorcycle_detections:
                # Remove duplicate motorcycles (NMS)
                motorcycle_detections = self.enhanced_motorcycle_nms(motorcycle_detections)
                # Update detections with processed motorcycles
                non_motorcycles = [d for d in detections if d['class'] != 'motorcycle']
                detections = non_motorcycles + motorcycle_detections
            
            self.logger.debug(f"Detected {len([d for d in detections if d['class'] == 'motorcycle'])} motorcycles out of {len(detections)} total objects")
            
            return detections
            
        except Exception as e:
            self.logger.error(f"Detection failed: {e}")
            return []
    
    def validate_motorcycle_detection(self, detection):
        """
        BARU: Validate motorcycle detection berdasarkan size dan aspect ratio
        """
        bbox = detection['bbox']
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height
        aspect_ratio = width / height if height > 0 else 0
        
        # Motorcycle size validation (reject too small/large detections)
        if area < 500:  # Too small
            return False
        if area > 50000:  # Too large (probably not a motorcycle)
            return False
            
        # Motorcycle aspect ratio validation (motorcycles are usually wider than tall)
        if aspect_ratio < 0.3 or aspect_ratio > 3.0:  # Unrealistic aspect ratio
            return False
            
        return True
    
    def enhanced_motorcycle_nms(self, motorcycle_detections):
        """
        BARU: Enhanced Non-Maximum Suppression khusus untuk motorcycles
        """
        if len(motorcycle_detections) <= 1:
            return motorcycle_detections
        
        # Sort by confidence (descending)
        sorted_detections = sorted(motorcycle_detections, key=lambda x: x['confidence'], reverse=True)
        
        kept_detections = []
        
        for detection in sorted_detections:
            keep = True
            for kept in kept_detections:
                # Calculate IoU
                iou = self.calculate_overlap(detection['bbox'], kept['bbox'])
                
                # Motorcycle-specific IoU threshold (more conservative)
                if iou > 0.3:  # Lower threshold for motorcycles
                    keep = False
                    break
            
            if keep:
                kept_detections.append(detection)
        
        return kept_detections
    
    def detect_motorcycle_parts(self, image, motorcycle_bbox):
        """
        BARU: Detect motorcycle parts (wheels, body) untuk validation
        """
        x1, y1, x2, y2 = motorcycle_bbox
        motorcycle_roi = image[y1:y2, x1:x2]
        
        if motorcycle_roi.size == 0:
            return {'wheels': 0, 'body_detected': False}
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(motorcycle_roi, cv2.COLOR_BGR2GRAY)
        
        # Detect wheels using HoughCircles
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=20,
            param1=50,
            param2=30,
            minRadius=5,
            maxRadius=50
        )
        
        wheel_count = 0
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            # Filter circles that could be wheels
            for (x, y, r) in circles:
                # Wheels are usually in bottom half of motorcycle
                if y > motorcycle_roi.shape[0] * 0.3:
                    wheel_count += 1
        
        # Simple body detection using edge density
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        body_detected = edge_density > 0.1  # Motorcycles have significant edges
        
        return {
            'wheels': min(wheel_count, 2),  # Cap at 2 wheels
            'body_detected': body_detected,
            'edge_density': edge_density
        }
    
    def enhanced_motorcycle_confidence(self, detection, image):
        """
        BARU: Calculate enhanced confidence for motorcycle detection
        """
        base_confidence = detection['confidence']
        
        # Analyze motorcycle parts
        parts_info = self.detect_motorcycle_parts(image, detection['bbox'])
        
        # Boost confidence based on motorcycle characteristics
        confidence_boost = 0.0
        
        # Wheels detected
        if parts_info['wheels'] >= 1:
            confidence_boost += 0.1
        if parts_info['wheels'] >= 2:
            confidence_boost += 0.1
        
        # Body structure detected
        if parts_info['body_detected']:
            confidence_boost += 0.1
        
        # High edge density (motorcycles have complex shapes)
        if parts_info['edge_density'] > 0.15:
            confidence_boost += 0.05
        
        enhanced_confidence = min(base_confidence + confidence_boost, 1.0)
        
        return enhanced_confidence, parts_info
    
    def analyze_scene_context(self, all_detections):
        """
        BARU: Analisis konteks scene untuk motorcycle traffic
        """
        motorcycles = len([d for d in all_detections if d.get('class') == 'motorcycle'])
        persons = len([d for d in all_detections if d.get('class') == 'person'])
        cars = len([d for d in all_detections if d.get('class') == 'car'])
        
        # Traffic pattern recognition using CONFIG
        motorcycle_ratio = motorcycles / max(persons, 1)
        
        # FIXED: Menggunakan method yang ada di Config
        multi_motorcycle_threshold = self.config.get_scene_threshold('traffic_density_threshold')  # Changed
        motorcycle_traffic_ratio = self.config.get_scene_threshold('motorcycle_traffic_ratio')     # Changed
        
        if motorcycles >= multi_motorcycle_threshold:
            if motorcycle_ratio >= motorcycle_traffic_ratio:
                return "motorcycle_traffic"
            else:
                return "mixed_traffic"
        else:
            return "normal"
    
    def detect_riding_formation(self, person_bbox, all_detections):
        """
        BARU: Detect formation riding pattern
        """
        persons = [d for d in all_detections if d.get('class') == 'person']
        motorcycles = [d for d in all_detections if d.get('class') == 'motorcycle']
        
        if len(persons) >= 2 and len(motorcycles) >= 1:
            # Calculate if persons are in same lane (formation)
            person_centers_y = [((p['bbox'][1] + p['bbox'][3])/2) for p in persons]
            
            # Check vertical alignment using CONFIG threshold
            y_variance = np.var(person_centers_y)
            formation_threshold = self.config.get_scene_threshold('formation_variance_threshold')  # Fixed
            
            if y_variance < formation_threshold:
                return True
        return False
    
    def enhanced_context_scoring(self, person_detection, all_detections):
        """
        BARU: Enhanced scoring berdasarkan context menggunakan CONFIG
        """
        extra_score = 0.0
        
        # Scene context analysis
        scene_context = self.analyze_scene_context(all_detections)
        
        # Formation detection
        is_formation = self.detect_riding_formation(person_detection['bbox'], all_detections)
        
        # Apply context bonuses from CONFIG - FIXED method names
        if scene_context == "motorcycle_traffic":
            extra_score += self.config.get_context_score('motorcycle_traffic_bonus')  # Fixed
        
        if is_formation:
            extra_score += self.config.get_context_score('formation_riding_bonus')    # Fixed
        
        return extra_score, scene_context, is_formation
    
    def calculate_distance(self, bbox1, bbox2):
        """Hitung jarak antara center dua bounding box"""
        center1 = [(bbox1[0] + bbox1[2])/2, (bbox1[1] + bbox1[3])/2]
        center2 = [(bbox2[0] + bbox2[2])/2, (bbox2[1] + bbox2[3])/2]
        
        return math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    def calculate_overlap(self, bbox1, bbox2):
        """Hitung overlap antara dua bounding box (IoU)"""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def find_nearby_vehicles(self, person_bbox, all_detections):
        """
        Cari kendaraan di dekat person - MENGGUNAKAN CONFIG
        """
        nearby_vehicles = []
        vehicle_classes = ['motorcycle', 'bicycle', 'car']
        
        for detection in all_detections:
            # Safety check untuk memastikan detection memiliki key yang diperlukan
            if not isinstance(detection, dict) or 'class' not in detection or 'bbox' not in detection:
                continue
                
            if detection['class'] in vehicle_classes:
                distance = self.calculate_distance(person_bbox, detection['bbox'])
                overlap = self.calculate_overlap(person_bbox, detection['bbox'])
                
                # GUNAKAN CONFIG untuk max distance
                vehicle_type = detection['class']
                max_distance = self.config.get_distance_threshold(vehicle_type, 'far')
                
                # Untuk motorcycle, gunakan extended range
                if vehicle_type == 'motorcycle':
                    max_distance = self.config.MAX_VEHICLE_DISTANCE
                
                if distance < max_distance:
                    nearby_vehicles.append({
                        'detection': detection,
                        'distance': distance,
                        'overlap': overlap
                    })
        
        return sorted(nearby_vehicles, key=lambda x: x['distance'])
    
    def classify_person(self, person_detection, all_detections):
        """
        Klasifikasi apakah person adalah pedestrian atau rider - MENGGUNAKAN CONFIG
        """
        # Safety check untuk person_detection
        if not isinstance(person_detection, dict) or 'bbox' not in person_detection:
            return {
                'classification': 'pedestrian',
                'confidence': 0.0,
                'nearby_vehicles': 0,
                'closest_vehicle_distance': None,
                'closest_vehicle_type': None
            }
        
        person_bbox = person_detection['bbox']
        
        # BARU: Enhanced context analysis
        context_bonus, scene_context, is_formation = self.enhanced_context_scoring(person_detection, all_detections)
        
        # Cari kendaraan terdekat
        nearby_vehicles = self.find_nearby_vehicles(person_bbox, all_detections)
        
        # Scoring system MENGGUNAKAN CONFIG
        rider_score = 0.0
        closest_vehicle_type = None
        
        if nearby_vehicles:
            closest_vehicle = nearby_vehicles[0]
            distance = closest_vehicle['distance']
            overlap = closest_vehicle['overlap']
            vehicle_detection = closest_vehicle['detection']
            
            # Safety check untuk vehicle detection
            if isinstance(vehicle_detection, dict) and 'class' in vehicle_detection:
                vehicle_type = vehicle_detection['class']
                closest_vehicle_type = vehicle_type
                
                # SCORING MENGGUNAKAN CONFIG THRESHOLDS
                if vehicle_type == 'motorcycle':
                    very_close = self.config.get_distance_threshold('motorcycle', 'very_close')
                    close = self.config.get_distance_threshold('motorcycle', 'close')
                    medium = self.config.get_distance_threshold('motorcycle', 'medium')
                    
                    if distance < very_close:
                        rider_score += self.config.get_scoring_weight('motorcycle_very_close')
                    elif distance < close:
                        rider_score += self.config.get_scoring_weight('motorcycle_close')
                    elif distance < medium:
                        rider_score += self.config.get_scoring_weight('motorcycle_medium')
                    else:
                        rider_score += self.config.get_scoring_weight('motorcycle_far')
                    
                    # Overlap bonus dari CONFIG
                    if overlap > 0.1:
                        rider_score += self.config.get_scoring_weight('overlap_bonus')
                    
                elif vehicle_type == 'bicycle':
                    close = self.config.get_distance_threshold('bicycle', 'close')
                    medium = self.config.get_distance_threshold('bicycle', 'medium')
                    
                    if distance < close:
                        rider_score += self.config.get_scoring_weight('bicycle_close')
                    elif distance < medium:
                        rider_score += self.config.get_scoring_weight('bicycle_medium')
                
                elif vehicle_type == 'car':
                    close = self.config.get_distance_threshold('car', 'close')
                    if distance < close:
                        rider_score += self.config.get_scoring_weight('car_close')
        
        # Analisis postur menggunakan CONFIG
        x1, y1, x2, y2 = person_bbox
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 0
        
        if aspect_ratio > self.config.RIDING_POSTURE_ASPECT_RATIO:
            rider_score += self.config.get_scoring_weight('posture_riding')
        
        # TAMBAH context bonus
        rider_score += context_bonus
        
        # DYNAMIC THRESHOLD berdasarkan context dari CONFIG - FIXED
        if scene_context == "motorcycle_traffic":
            threshold = self.config.get_adaptive_threshold('motorcycle_traffic')  # Fixed
        elif scene_context == "mixed_traffic":
            threshold = self.config.get_adaptive_threshold('motorcycle_nearby')   # Fixed
        else:
            threshold = self.config.get_adaptive_threshold('default')             # Fixed
        
        classification = 'rider' if rider_score > threshold else 'pedestrian'
        
        return {
            'classification': classification,
            'confidence': rider_score,
            'nearby_vehicles': len(nearby_vehicles),
            'closest_vehicle_distance': nearby_vehicles[0]['distance'] if nearby_vehicles else None,
            'closest_vehicle_type': closest_vehicle_type,
            'overlap_with_vehicle': nearby_vehicles[0]['overlap'] if nearby_vehicles else 0,
            'aspect_ratio': aspect_ratio,
            'threshold_used': threshold,
            'scene_context': scene_context,          # BARU
            'formation_detected': is_formation,      # BARU
            'context_bonus': context_bonus           # BARU
        }
    
    def filter_distant_persons(self, persons, image_shape):
        """
        BARU: Filter out persons yang terlalu jauh/kecil (solve tricky case)
        """
        filtered_persons = []
        image_height = image_shape[0]
        
        for person in persons:
            bbox = person['bbox']
            person_height = bbox[3] - bbox[1]
            person_bottom = bbox[3]
            relative_position = person_bottom / image_height
            
            # Skip jika person sangat kecil DAN jauh dari camera
            if person_height < 40 and relative_position < 0.5:
                self.logger.debug(f"Filtering distant small person: height={person_height}, pos={relative_position:.2f}")
                continue  # Skip this person
            
            # Skip jika confidence terlalu rendah untuk distant person
            if relative_position < 0.4 and person['confidence'] < 0.7:
                self.logger.debug(f"Filtering low confidence distant person: conf={person['confidence']:.2f}")
                continue
                
            filtered_persons.append(person)
        
        return filtered_persons
    
    def process_frame(self, frame, frame_number=0):
        """
        BARU: Process single video frame
        """
        try:
            # Store current frame untuk context analysis
            self.current_image = frame
            
            # Detect objects
            all_detections = self.detect_objects(frame)
            
            # Separate persons from other objects
            persons = [d for d in all_detections if d['class'] == 'person']
            vehicles = [d for d in all_detections if d['class'] != 'person']
            
            # BARU: Filter distant persons untuk avoid tricky cases
            # persons = self.filter_distant_persons(persons, image.shape)
            
            # BARU: Filter distant persons untuk avoid tricky cases
            persons = self.filter_distant_persons(persons, frame.shape)
            
            # Classify each person dengan enhanced context
            classified_persons = []
            for person in persons:
                classification_result = self.classify_person(person, all_detections)
                classified_persons.append({
                    'detection': person,
                    'classification': classification_result
                })
            
            # Create result dengan enhanced info
            result = {
                'frame_number': frame_number,
                'total_detections': len(all_detections),
                'persons': len(persons),
                'vehicles': len(vehicles),
                'pedestrians': len([p for p in classified_persons if p['classification']['classification'] == 'pedestrian']),
                'riders': len([p for p in classified_persons if p['classification']['classification'] == 'rider']),
                'classified_persons': classified_persons,
                'vehicle_detections': vehicles,
                # ENHANCED INFO
                'scene_context': self.analyze_scene_context(all_detections),
                'formation_detected': self.detect_riding_formation(persons[0]['bbox'] if persons else [0,0,1,1], all_detections) if persons else False,
                'motorcycles_count': len([d for d in all_detections if d.get('class') == 'motorcycle'])
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing frame {frame_number}: {e}")
            return None
    
    def draw_video_results(self, frame, result, show_frame_info=True):
        """
        BARU: Draw results pada video frame dengan frame info
        """
        output_frame = self.draw_results(frame, result)
        
        if show_frame_info and 'frame_number' in result:
            # Add frame number info
            frame_text = f"Frame: {result['frame_number']}"
            cv2.putText(output_frame, frame_text, (15, 170), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_frame
    
    def process_video(self, video_path, output_path=None, skip_frames=1, show_progress=True):
        """
        BARU: Process video file frame by frame
        """
        try:
            # Open video
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.logger.error(f"Cannot open video: {video_path}")
                return None
            
            # Get video properties
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            self.logger.info(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
            
            # Setup output video writer jika output_path diberikan
            out = None
            if output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                self.logger.info(f"Output video: {output_path}")
            
            # Process frames
            frame_results = []
            frame_count = 0
            processed_count = 0
            
            # Progress tracking
            if show_progress:
                try:
                    from tqdm import tqdm
                    progress_bar = tqdm(total=total_frames, desc="Processing video")
                except ImportError:
                    progress_bar = None
                    self.logger.info("Install 'tqdm' for progress bar: pip install tqdm")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Skip frames berdasarkan skip_frames parameter
                if (frame_count - 1) % (skip_frames + 1) != 0:
                    if show_progress and progress_bar:
                        progress_bar.update(1)
                    continue
                
                # Process frame
                result = self.process_frame(frame, frame_count)
                
                if result is not None:
                    # Draw results
                    output_frame = self.draw_video_results(frame, result)
                    
                    # Write to output video
                    if out is not None:
                        out.write(output_frame)
                    
                    # Store result
                    frame_results.append({
                        'frame': frame_count,
                        'pedestrians': result['pedestrians'],
                        'riders': result['riders'],
                        'vehicles': result['vehicles'],
                        'total': result['total_detections'],
                        'context': result['scene_context'],
                        'formation': result['formation_detected']
                    })
                    
                    processed_count += 1
                
                # Update progress
                if show_progress and progress_bar:
                    progress_bar.update(1)
                    progress_bar.set_postfix({
                        'Processed': processed_count,
                        'Pedestrians': result['pedestrians'] if result else 0,
                        'Riders': result['riders'] if result else 0
                    })
            
            # Cleanup
            cap.release()
            if out is not None:
                out.release()
            
            if show_progress and progress_bar:
                progress_bar.close()
            
            # Create summary
            video_summary = {
                'video_path': video_path,
                'output_path': output_path,
                'timestamp': datetime.now().isoformat(),
                'video_info': {
                    'width': width,
                    'height': height,
                    'fps': fps,
                    'total_frames': total_frames,
                    'processed_frames': processed_count
                },
                'summary': {
                    'total_pedestrians': sum([r['pedestrians'] for r in frame_results]),
                    'total_riders': sum([r['riders'] for r in frame_results]),
                    'total_vehicles': sum([r['vehicles'] for r in frame_results]),
                    'total_detections': sum([r['total'] for r in frame_results]),
                    'avg_pedestrians_per_frame': sum([r['pedestrians'] for r in frame_results]) / max(processed_count, 1),
                    'avg_riders_per_frame': sum([r['riders'] for r in frame_results]) / max(processed_count, 1)
                },
                'frame_results': frame_results
            }
            
            self.logger.info(f"Video processing complete: {processed_count} frames processed")
            self.logger.info(f"Total: {video_summary['summary']['total_pedestrians']} pedestrians, {video_summary['summary']['total_riders']} riders")
            
            return video_summary
            
        except Exception as e:
            self.logger.error(f"Error processing video {video_path}: {e}")
            return None
    
    def process_video_folder(self, input_folder='input/videos', output_folder='output/videos', skip_frames=1):
        """
        BARU: Process semua video di input folder
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Pastikan folder ada
        input_path.mkdir(parents=True, exist_ok=True)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Supported video extensions
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        
        # Process setiap video
        video_summaries = []
        
        for video_file in input_path.iterdir():
            if video_file.suffix.lower() in video_extensions:
                self.logger.info(f"Processing video: {video_file.name}")
                
                # Output paths
                output_video_name = f"result_{video_file.stem}.mp4"
                output_video_path = output_path / output_video_name
                
                # Process video
                video_summary = self.process_video(
                    str(video_file), 
                    str(output_video_path),
                    skip_frames=skip_frames
                )
                
                if video_summary is not None:
                    # Save JSON summary
                    json_filename = f"result_{video_file.stem}.json"
                    json_file_path = output_path / json_filename
                    
                    with open(json_file_path, 'w') as f:
                        json.dump(video_summary, f, indent=2)
                    
                    video_summaries.append(video_summary['summary'])
                    
                    self.logger.info(f"Completed: {video_file.name} -> {output_video_name}")
                    self.logger.info(f"  Total: {video_summary['summary']['total_pedestrians']} pedestrians, {video_summary['summary']['total_riders']} riders")
                
                else:
                    self.logger.error(f"Failed to process: {video_file.name}")
        
        # Save overall summary
        if video_summaries:
            overall_summary = {
                'timestamp': datetime.now().isoformat(),
                'total_videos_processed': len(video_summaries),
                'total_pedestrians': sum([v['total_pedestrians'] for v in video_summaries]),
                'total_riders': sum([v['total_riders'] for v in video_summaries]),
                'total_vehicles': sum([v['total_vehicles'] for v in video_summaries]),
                'total_detections': sum([v['total_detections'] for v in video_summaries]),
                'video_summaries': video_summaries
            }
            
            summary_file = output_path / 'video_processing_summary.json'
            with open(summary_file, 'w') as f:
                json.dump(overall_summary, f, indent=2)
            
            self.logger.info(f"Video processing complete! Summary saved to: {summary_file}")
            self.logger.info(f"Total across all videos: {overall_summary['total_pedestrians']} pedestrians, {overall_summary['total_riders']} riders")
            
            return overall_summary
        
        else:
            self.logger.warning("No videos were processed successfully")
            return None
    
    def process_image(self, image_path):
        """
        Process single image - UPDATED dengan ENHANCED MOTORCYCLE DETECTION
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                self.logger.error(f"Cannot load image: {image_path}")
                return None
            
            # Store current image untuk context analysis
            self.current_image = image
            
            # ENHANCED: Preprocessing untuk better motorcycle detection
            enhanced_image = self.preprocess_for_motorcycle_detection(image)
            
            # Detect objects dengan enhanced method
            all_detections = self.detect_objects(enhanced_image)
            
            # ENHANCED: Post-process motorcycle detections
            all_detections = self.post_process_motorcycle_detections(all_detections, image)
            
            # Separate persons from other objects
            persons = [d for d in all_detections if d['class'] == 'person']
            vehicles = [d for d in all_detections if d['class'] != 'person']
            
            # BARU: Filter distant persons untuk avoid tricky cases
            persons = self.filter_distant_persons(persons, image.shape)
            
            # Classify each person dengan enhanced context
            classified_persons = []
            for person in persons:
                classification_result = self.classify_person(person, all_detections)
                classified_persons.append({
                    'detection': person,
                    'classification': classification_result
                })
            
            # Create result dengan enhanced info
            result = {
                'image_path': image_path,
                'total_detections': len(all_detections),
                'persons': len(persons),
                'vehicles': len(vehicles),
                'pedestrians': len([p for p in classified_persons if p['classification']['classification'] == 'pedestrian']),
                'riders': len([p for p in classified_persons if p['classification']['classification'] == 'rider']),
                'classified_persons': classified_persons,
                'vehicle_detections': vehicles,
                # ENHANCED INFO
                'scene_context': self.analyze_scene_context(all_detections),
                'formation_detected': self.detect_riding_formation(persons[0]['bbox'] if persons else [0,0,1,1], all_detections) if persons else False,
                'motorcycles_count': len([d for d in all_detections if d.get('class') == 'motorcycle']),
                # MOTORCYCLE-SPECIFIC INFO
                'motorcycle_confidence_avg': np.mean([d['confidence'] for d in all_detections if d.get('class') == 'motorcycle']) if any(d.get('class') == 'motorcycle' for d in all_detections) else 0
            }
            
            return result, image
            
        except Exception as e:
            self.logger.error(f"Error processing image {image_path}: {e}")
            return None, None
    
    def preprocess_for_motorcycle_detection(self, image):
        """
        BARU: Preprocessing khusus untuk meningkatkan deteksi motor
        """
        # Enhance contrast untuk better motorcycle detection
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Slight sharpening untuk better edge detection
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel * 0.5)  # Mild sharpening
        
        return enhanced
    
    def post_process_motorcycle_detections(self, detections, original_image):
        """
        BARU: Post-process motorcycle detections untuk better accuracy
        """
        enhanced_detections = []
        
        for detection in detections:
            if detection['class'] == 'motorcycle':
                # Calculate enhanced confidence
                enhanced_conf, parts_info = self.enhanced_motorcycle_confidence(detection, original_image)
                
                # Update detection with enhanced info
                detection['confidence'] = enhanced_conf
                detection['motorcycle_parts'] = parts_info
                
                # Only keep motorcycles with reasonable confidence
                if enhanced_conf > 0.4:  # Lower threshold after enhancement
                    enhanced_detections.append(detection)
            else:
                enhanced_detections.append(detection)
        
        return enhanced_detections
    
    def draw_results(self, image, result):
        """
        Gambar hasil deteksi pada image - ENHANCED dengan CONFIG info
        """
        output_image = image.copy()
        
        # Draw vehicle detections dengan ENHANCED motorcycle info
        for vehicle in result['vehicle_detections']:
            bbox = vehicle['bbox']
            label = f"{vehicle['class']}: {vehicle['confidence']:.2f}"
            
            # ENHANCED: Special handling for motorcycle display
            if vehicle['class'] == 'motorcycle':
                # Add motorcycle parts info if available
                if 'motorcycle_parts' in vehicle:
                    parts = vehicle['motorcycle_parts']
                    if parts['wheels'] > 0:
                        label += f" W:{parts['wheels']}"
                    if parts['body_detected']:
                        label += " B:✓"
                
                # Use different color for high-confidence motorcycles
                color = (0, 255, 255) if vehicle['confidence'] > 0.7 else self.colors['vehicle']  # Cyan for high confidence
            else:
                color = self.colors['vehicle']
            
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            cv2.putText(output_image, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw classified persons dengan enhanced info
        for person_data in result['classified_persons']:
            person = person_data['detection']
            classification = person_data['classification']
            
            bbox = person['bbox']
            class_name = classification['classification']
            confidence = classification['confidence']
            
            # Pilih warna berdasarkan klasifikasi
            color = self.colors[class_name]
            
            # Draw bounding box
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
            
            # Label utama dengan confidence dan threshold
            main_label = f"{class_name.upper()}: {confidence:.2f}"
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Enhanced info dari CONFIG
            y_offset = bbox[1] + 25
            
            # Scene context info
            if 'scene_context' in classification:
                context_text = f"Context: {classification['scene_context']}"
                cv2.putText(output_image, context_text, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_offset += 15
            
            # Distance info
            if classification.get('closest_vehicle_distance'):
                distance = classification['closest_vehicle_distance']
                vehicle_type = classification.get('closest_vehicle_type', 'vehicle')
                overlap = classification.get('overlap_with_vehicle', 0)
                
                info_text = f"{vehicle_type}: {distance:.0f}px"
                if overlap > 0.1:
                    info_text += f" (O:{overlap:.2f})"
                
                cv2.putText(output_image, info_text, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_offset += 15
            
            # Threshold info
            if 'threshold_used' in classification:
                threshold_text = f"T:{classification['threshold_used']:.2f}"
                if 'context_bonus' in classification:
                    threshold_text += f" +{classification['context_bonus']:.2f}"
                cv2.putText(output_image, threshold_text, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Enhanced summary dengan motorcycle-specific info
        motorcycles = [d for d in result['vehicle_detections'] if d['class'] == 'motorcycle']
        avg_motorcycle_conf = result.get('motorcycle_confidence_avg', 0)
        
        summary_text = [
            f"ENHANCED MOTORCYCLE DETECTION v4.0",
            f"Total: {result['total_detections']} objects",
            f"Pedestrians: {result['pedestrians']}",
            f"Riders: {result['riders']}",
            f"Vehicles: {result['vehicles']} (🏍️{len(motorcycles)})",
            f"Context: {result.get('scene_context', 'normal')}",
            f"Formation: {'Yes' if result.get('formation_detected', False) else 'No'}",
            f"Moto Conf: {avg_motorcycle_conf:.2f}" if avg_motorcycle_conf > 0 else "No Motorcycles"
        ]
        
        # Background untuk summary
        cv2.rectangle(output_image, (10, 10), (400, 150), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (400, 150), (255, 255, 255), 2)
        
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (15, 25 + i*18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_image
    
    def process_input_folder(self, input_folder='input/images', output_folder='output/images'):
        """
        Process semua image di input folder
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Pastikan folder ada
        input_path.mkdir(parents=True, exist_ok=True)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Supported image extensions
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        # Process setiap image
        results_summary = []
        
        for img_file in input_path.iterdir():
            if img_file.suffix.lower() in image_extensions:
                self.logger.info(f"Processing: {img_file.name}")
                
                # Process image
                result, original_image = self.process_image(str(img_file))
                
                if result is not None and original_image is not None:
                    # Draw results
                    output_image = self.draw_results(original_image, result)
                    
                    # Save output image
                    output_filename = f"result_{img_file.name}"
                    output_file_path = output_path / output_filename
                    cv2.imwrite(str(output_file_path), output_image)
                    
                    # Save JSON result
                    json_filename = f"result_{img_file.stem}.json"
                    json_file_path = output_path / json_filename
                    
                    # Clean result untuk JSON (remove non-serializable objects)
                    clean_result = {
                        'image_path': str(img_file),
                        'output_image_path': str(output_file_path),
                        'timestamp': datetime.now().isoformat(),
                        'summary': {
                            'total_detections': result['total_detections'],
                            'persons': result['persons'],
                            'vehicles': result['vehicles'],
                            'pedestrians': result['pedestrians'],
                            'riders': result['riders']
                        },
                        'detections': []
                    }
                    
                    # Add detection details
                    for person_data in result['classified_persons']:
                        detection_detail = {
                            'bbox': person_data['detection']['bbox'],
                            'confidence': person_data['detection']['confidence'],
                            'classification': person_data['classification']['classification'],
                            'classification_confidence': person_data['classification']['confidence'],
                            'nearby_vehicles': person_data['classification']['nearby_vehicles'],
                            'closest_vehicle_type': person_data['classification']['closest_vehicle_type'],
                            'closest_vehicle_distance': person_data['classification']['closest_vehicle_distance']
                        }
                        clean_result['detections'].append(detection_detail)
                    
                    # Save JSON
                    with open(json_file_path, 'w') as f:
                        json.dump(clean_result, f, indent=2)
                    
                    results_summary.append(clean_result['summary'])
                    
                    self.logger.info(f"Completed: {img_file.name} -> {output_filename}")
                    self.logger.info(f"  Pedestrians: {result['pedestrians']}, Riders: {result['riders']}")
                
                else:
                    self.logger.error(f"Failed to process: {img_file.name}")
        
        # Save overall summary
        if results_summary:
            overall_summary = {
                'timestamp': datetime.now().isoformat(),
                'total_images_processed': len(results_summary),
                'total_pedestrians': sum([r['pedestrians'] for r in results_summary]),
                'total_riders': sum([r['riders'] for r in results_summary]),
                'total_vehicles': sum([r['vehicles'] for r in results_summary]),
                'total_detections': sum([r['total_detections'] for r in results_summary]),
                'individual_results': results_summary
            }
            
            summary_file = output_path / 'processing_summary.json'
            with open(summary_file, 'w') as f:
                json.dump(overall_summary, f, indent=2)
            
            self.logger.info(f"Processing complete! Summary saved to: {summary_file}")
            self.logger.info(f"Total: {overall_summary['total_pedestrians']} pedestrians, {overall_summary['total_riders']} riders")
            
            return overall_summary
        
        else:
            self.logger.warning("No images were processed successfully")
            return None

def main():
    """
    Main function untuk menjalankan detector - UPDATED dengan VIDEO SUPPORT
    """
    print("=== Pedestrian vs Rider Detector v3.0 ===")
    print("Supports: Images (.jpg, .png, .bmp) & Videos (.mp4, .avi, .mov)")
    print()
    
    # Menu selection
    print("Select processing mode:")
    print("1. Process Images (input/images/ -> output/images/)")
    print("2. Process Videos (input/videos/ -> output/videos/)")
    print("3. Process Both")
    print("4. Single Video Processing")
    
    try:
        choice = input("Enter choice (1-4): ").strip()
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return
    
    try:
        # Initialize detector
        detector = PedestrianRiderDetector()
        
        if choice == "1":
            # Process images only
            print("\n🖼️ Processing Images...")
            summary = detector.process_input_folder()
            
            if summary:
                print("\n=== IMAGE PROCESSING SUMMARY ===")
                print(f"Images processed: {summary['total_images_processed']}")
                print(f"Total pedestrians: {summary['total_pedestrians']}")
                print(f"Total riders: {summary['total_riders']}")
                print(f"Total vehicles: {summary['total_vehicles']}")
                print(f"Total detections: {summary['total_detections']}")
                print("\n✅ Check 'output/images/' folder for results!")
            else:
                print("❌ No images found in 'input/images/' folder.")
        
        elif choice == "2":
            # Process videos only
            print("\n🎥 Processing Videos...")
            
            # Get skip frames setting
            try:
                skip_frames = int(input("Skip frames (0=process all, 1=skip every other, 2=skip 2 frames): ") or "1")
            except:
                skip_frames = 1
            
            video_summary = detector.process_video_folder(skip_frames=skip_frames)
            
            if video_summary:
                print("\n=== VIDEO PROCESSING SUMMARY ===")
                print(f"Videos processed: {video_summary['total_videos_processed']}")
                print(f"Total pedestrians: {video_summary['total_pedestrians']}")
                print(f"Total riders: {video_summary['total_riders']}")
                print(f"Total vehicles: {video_summary['total_vehicles']}")
                print(f"Total detections: {video_summary['total_detections']}")
                print("\n✅ Check 'output/videos/' folder for results!")
            else:
                print("❌ No videos found in 'input/videos/' folder.")
        
        elif choice == "3":
            # Process both
            print("\n🖼️ Processing Images...")
            image_summary = detector.process_input_folder()
            
            print("\n🎥 Processing Videos...")
            video_summary = detector.process_video_folder(skip_frames=1)
            
            print("\n=== COMBINED PROCESSING SUMMARY ===")
            total_pedestrians = 0
            total_riders = 0
            total_vehicles = 0
            
            if image_summary:
                print(f"📸 Images: {image_summary['total_images_processed']} processed")
                total_pedestrians += image_summary['total_pedestrians']
                total_riders += image_summary['total_riders']
                total_vehicles += image_summary['total_vehicles']
            
            if video_summary:
                print(f"🎬 Videos: {video_summary['total_videos_processed']} processed")
                total_pedestrians += video_summary['total_pedestrians']
                total_riders += video_summary['total_riders']
                total_vehicles += video_summary['total_vehicles']
            
            print(f"\n🎯 GRAND TOTAL:")
            print(f"   Pedestrians: {total_pedestrians}")
            print(f"   Riders: {total_riders}")
            print(f"   Vehicles: {total_vehicles}")
            print("\n✅ Check 'output/' folders for results!")
        
        elif choice == "4":
            # Single video processing
            video_path = input("Enter video path (or drag & drop): ").strip().strip('"')
            
            if not os.path.exists(video_path):
                print(f"❌ Video file not found: {video_path}")
                return
            
            output_path = input("Enter output path (optional): ").strip() or None
            
            try:
                skip_frames = int(input("Skip frames (0=all, 1=every other): ") or "1")
            except:
                skip_frames = 1
            
            print(f"\n🎥 Processing: {video_path}")
            
            video_summary = detector.process_video(video_path, output_path, skip_frames=skip_frames)
            
            if video_summary:
                print("\n=== VIDEO PROCESSING SUMMARY ===")
                print(f"Frames processed: {video_summary['video_info']['processed_frames']}")
                print(f"Total pedestrians: {video_summary['summary']['total_pedestrians']}")
                print(f"Total riders: {video_summary['summary']['total_riders']}")
                print(f"Total vehicles: {video_summary['summary']['total_vehicles']}")
                print(f"Avg per frame: {video_summary['summary']['avg_pedestrians_per_frame']:.1f} pedestrians, {video_summary['summary']['avg_riders_per_frame']:.1f} riders")
                
                if output_path:
                    print(f"\n✅ Output saved to: {output_path}")
            else:
                print("❌ Failed to process video")
        
        else:
            print("❌ Invalid choice")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure you have:")
        print("1. YOLO model in 'models/' folder")
        print("2. Input files in 'input/' folders")
        print("3. All required packages installed")

if __name__ == "__main__":
    main()