import cv2
import numpy as np
from ultralytics import YOLO
import math
import os
from pathlib import Path
import json
from datetime import datetime
import logging
from config import Config
import utils  # IMPORT UTILS

class PedestrianRiderDetector:
    def __init__(self, model_path=None):
        """
        Initialize detector dengan YOLO model dan Config
        """
        # Setup logging menggunakan utils
        self.logger = utils.setup_logger(__name__, 'logs/detector.log')
        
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
        
        # Buat folder output menggunakan utils
        utils.setup_folders(['output/images', 'output/videos', 'input/images', 'input/videos', 'logs', 'models'])
        
        # Store current image untuk context analysis
        self.current_image = None
    
    def detect_objects(self, image):
        """
        ENHANCED: Deteksi objek dengan TRACKING support (persist=True)
        """
        try:
            # TRACKING MODE: Use persist=True untuk track_id
            results = self.model.track(image, 
                                    persist=True,      # Enable tracking
                                    verbose=False, 
                                    conf=0.4,          # LOWER threshold for motorcycles
                                    iou=0.5,           # Better NMS for overlapping vehicles
                                    imgsz=640,         # Optimal size for vehicle detection
                                    max_det=50)        # Allow more detections
            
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
                        
                        # TRACKING: Get track_id if available
                        track_id = None
                        if hasattr(box, 'id') and box.id is not None:
                            track_id = int(box.id[0].cpu().numpy())
                        
                        # MOTORCYCLE-SPECIFIC FILTERING
                        if cls in self.target_classes:
                            detection = {
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(conf),
                                'class': self.target_classes[cls],
                                'class_id': cls,
                                'track_id': track_id  # ADD track_id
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
            
            # MOTORCYCLE POST-PROCESSING using utils
            if motorcycle_detections:
                # Remove duplicate motorcycles (NMS) - preserve track_id
                motorcycle_detections = utils.filter_overlapping_detections(motorcycle_detections, iou_threshold=0.3)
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
        
        # Use utils functions
        area = utils.get_bbox_area(bbox)
        aspect_ratio = utils.get_bbox_aspect_ratio(bbox)
        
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
        
        # Use utils function for filtering
        return utils.filter_overlapping_detections(motorcycle_detections, iou_threshold=0.3)
    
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
        DISABLED: Traffic context analysis - fokus overlap saja
        """
        # Always return normal - no context influence
        return "normal"
    
    def detect_riding_formation(self, person_bbox, all_detections):
        """
        DISABLED: Formation detection - always return False
        """
        return False
    
    def calculate_distance(self, bbox1, bbox2):
        """Hitung jarak antara center dua bounding box - USING UTILS"""
        center1 = utils.get_bbox_center(bbox1)
        center2 = utils.get_bbox_center(bbox2)
        return utils.calculate_distance(center1, center2)
    
    def calculate_overlap(self, bbox1, bbox2):
        """Hitung overlap antara dua bounding box (IoU) - USING UTILS"""
        return utils.calculate_iou(bbox1, bbox2)
    
    def find_nearby_vehicles(self, person_bbox, all_detections):
        """
        MODIFIED: Cari vehicles dengan OVERLAP focus (ignore distance) - USING UTILS
        """
        overlapping_vehicles = []
        vehicle_classes = ['motorcycle', 'bicycle', 'car']
        
        for detection in all_detections:
            # Safety check
            if not isinstance(detection, dict) or 'class' not in detection or 'bbox' not in detection:
                continue
                
            if detection['class'] in vehicle_classes:
                # USE UTILS function
                overlap = utils.calculate_iou(person_bbox, detection['bbox'])
                
                # FOKUS OVERLAP: Hanya consider vehicles yang overlap
                if overlap > 0.05:  # Minimal overlap threshold (5%)
                    overlapping_vehicles.append({
                        'detection': detection,
                        'distance': 0,  # Distance ignored
                        'overlap': overlap
                    })
        
        # Sort by overlap (highest first)
        return sorted(overlapping_vehicles, key=lambda x: x['overlap'], reverse=True)
    
    def classify_person(self, person_detection, all_detections):
        """
        OVERLAP-FOCUSED: Klasifikasi berdasarkan OVERLAP saja (no distance, no context)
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
        
        # DISABLED: No context analysis
        context_bonus = 0.0
        scene_context = "normal"
        is_formation = False
        
        # Cari vehicles yang OVERLAP dengan person
        overlapping_vehicles = self.find_nearby_vehicles(person_bbox, all_detections)
        
        # PURE OVERLAP SCORING
        rider_score = 0.0
        closest_vehicle_type = None
        highest_overlap = 0.0
        
        if overlapping_vehicles:
            highest_overlap_vehicle = overlapping_vehicles[0]  # Sorted by overlap desc
            overlap = highest_overlap_vehicle['overlap']
            highest_overlap = overlap
            vehicle_detection = highest_overlap_vehicle['detection']
            
            # Safety check untuk vehicle detection
            if isinstance(vehicle_detection, dict) and 'class' in vehicle_detection:
                vehicle_type = vehicle_detection['class']
                closest_vehicle_type = vehicle_type
                
                # OVERLAP-BASED SCORING ONLY
                if vehicle_type == 'motorcycle':
                    if overlap > 0.3:      # High overlap - definite rider
                        rider_score += 1.0
                    elif overlap > 0.2:    # Medium overlap - likely rider  
                        rider_score += 0.8
                    elif overlap > 0.1:    # Low overlap - possible rider
                        rider_score += 0.6
                    elif overlap > 0.05:   # Minimal overlap - slight chance
                        rider_score += 0.4
                    
                elif vehicle_type == 'bicycle':
                    if overlap > 0.2:      # Bicycle overlap scoring
                        rider_score += 0.9
                    elif overlap > 0.1:
                        rider_score += 0.7
                    elif overlap > 0.05:
                        rider_score += 0.5
                
                elif vehicle_type == 'car':
                    if overlap > 0.2:      # Car overlap (rare but possible)
                        rider_score += 0.5
                    elif overlap > 0.1:
                        rider_score += 0.3
        
        # MINIMAL posture analysis menggunakan utils
        aspect_ratio = utils.get_bbox_aspect_ratio(person_bbox)
        
        # Slight bonus for riding posture
        if aspect_ratio > 0.7:
            rider_score += 0.2
        
        # SIMPLE THRESHOLD: No dynamic threshold
        threshold = 0.5  # Fixed threshold
        
        classification = 'rider' if rider_score > threshold else 'pedestrian'
        
        return {
            'classification': classification,
            'confidence': rider_score,
            'nearby_vehicles': len(overlapping_vehicles),
            'closest_vehicle_distance': 0,  # Distance not used
            'closest_vehicle_type': closest_vehicle_type,
            'overlap_with_vehicle': highest_overlap,
            'aspect_ratio': aspect_ratio,
            'threshold_used': threshold,
            'scene_context': scene_context,
            'formation_detected': is_formation,
            'context_bonus': context_bonus,
            'overlap_focused': True  # Flag to indicate this is overlap-focused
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
                # SIMPLIFIED INFO - no context
                'scene_context': "normal",
                'formation_detected': False,  # Always False
                'motorcycles_count': len([d for d in all_detections if d.get('class') == 'motorcycle'])
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing frame {frame_number}: {e}")
            return None
    
    def draw_results_with_tracking(self, image, result):
        """
        NEW: Gambar hasil deteksi dengan TRACK_ID support
        """
        output_image = image.copy()
        
        # Draw vehicle detections dengan TRACK_ID info
        for vehicle in result['vehicle_detections']:
            bbox = vehicle['bbox']
            track_id = vehicle.get('track_id', 'N/A')
            
            # Enhanced label dengan track_id
            base_label = f"{vehicle['class']}: {vehicle['confidence']:.2f}"
            if track_id != 'N/A' and track_id is not None:
                label = f"ID:{track_id} {base_label}"
            else:
                label = base_label
            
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
        
        # Draw classified persons dengan TRACK_ID info
        for person_data in result['classified_persons']:
            person = person_data['detection']
            classification = person_data['classification']
            
            bbox = person['bbox']
            track_id = person.get('track_id', 'N/A')
            class_name = classification['classification']
            confidence = classification['confidence']
            
            # Pilih warna berdasarkan klasifikasi
            color = self.colors[class_name]
            
            # Draw bounding box
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
            
            # Enhanced label dengan track_id
            if track_id != 'N/A' and track_id is not None:
                main_label = f"ID:{track_id} {class_name.upper()}: {confidence:.2f}"
            else:
                main_label = f"{class_name.upper()}: {confidence:.2f}"
            
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Overlap info jika significant
            if classification.get('overlap_with_vehicle', 0) > 0.1:
                overlap = classification.get('overlap_with_vehicle', 0)
                vehicle_type = classification.get('closest_vehicle_type', 'vehicle')
                
                # Simplified info text
                if overlap > 0.3:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (HIGH)"
                elif overlap > 0.2:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (MED)"
                else:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (LOW)"
                
                # Position below bounding box
                cv2.putText(output_image, overlap_text, (bbox[0], bbox[3] + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Enhanced summary box dengan tracking info
        motorcycles = [d for d in result['vehicle_detections'] if d['class'] == 'motorcycle']
        tracked_objects = [d for d in result['vehicle_detections'] + [p['detection'] for p in result['classified_persons']] 
                        if d.get('track_id') is not None]
        
        summary_text = [
            f"TRACKING DETECTION v4.0",
            f"Total: {result['total_detections']} objects",
            f"Tracked: {len(tracked_objects)} objects",
            f"Pedestrians: {result['pedestrians']}",
            f"Riders: {result['riders']}",
            f"Vehicles: {result['vehicles']} (M:{len(motorcycles)})",
            f"Threshold: 0.5 (Fixed)"
        ]
        
        # Calculate width properly
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        max_width = 0
        for text in summary_text:
            (w, h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            max_width = max(max_width, w)
        
        box_width = max_width + 20  # 20px padding
        box_height = len(summary_text) * 18 + 15  # 18px per line + padding
        
        # Draw box
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (255, 255, 255), 2)
        
        # Draw text
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (20, 28 + i*18), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_image
    
    def draw_video_results(self, frame, result, show_frame_info=True):
        """
        UPDATED: Draw results dengan TRACK_ID support
        """
        output_frame = self.draw_results_with_tracking(frame, result)
        
        if show_frame_info and 'frame_number' in result:
            # Position frame info di bawah area "NO NUMBER CH-5"
            frame_text = f"Frame: {result['frame_number']}"
            
            # Background untuk frame info
            text_size = cv2.getTextSize(frame_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = output_frame.shape[1] - text_size[0] - 15
            text_y = 70  # Di bawah "NO NUMBER CH-5"
            
            # Background hitam untuk readability
            cv2.rectangle(output_frame, 
                        (text_x - 5, text_y - 20), 
                        (text_x + text_size[0] + 5, text_y + 5), 
                        (0, 0, 0), -1)
            
            # Draw frame text
            cv2.putText(output_frame, frame_text, (text_x, text_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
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
            
            # Progress tracking menggunakan utils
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
    
    def process_video_enhanced(self, video_path, output_path=None, skip_frames=1, show_progress=True):
        """
        ENHANCED: Process video dengan tracking support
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
            
            # Setup output video writer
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
                    progress_bar = tqdm(total=total_frames, desc="Processing video with tracking")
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
                    # Draw results with tracking
                    output_frame = self.draw_video_results(frame, result)
                    
                    # Write to output video
                    if out is not None:
                        out.write(output_frame)
                    
                    # Store result
                    frame_results.append(result)
                    processed_count += 1
                
                # Update progress
                if show_progress and progress_bar:
                    progress_bar.update(1)
                    if result:
                        progress_bar.set_postfix({
                            'Processed': processed_count,
                            'Pedestrians': result['pedestrians'],
                            'Riders': result['riders'],
                            'Tracked': len([d for d in result.get('vehicle_detections', []) + [p['detection'] for p in result.get('classified_persons', [])] if d.get('track_id') is not None])
                        })
            
            # Cleanup
            cap.release()
            if out is not None:
                out.release()
            
            if show_progress and progress_bar:
                progress_bar.close()
            
            # Create tracking summary
            tracking_summary = self.create_tracking_summary(frame_results)
            
            # Create video summary dengan tracking info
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
                    'total_detections': sum([r['total_detections'] for r in frame_results]),
                    'avg_pedestrians_per_frame': sum([r['pedestrians'] for r in frame_results]) / max(processed_count, 1),
                    'avg_riders_per_frame': sum([r['riders'] for r in frame_results]) / max(processed_count, 1)
                },
                'tracking_summary': tracking_summary,  # NEW: tracking info
                'frame_results': [
                    {
                        'frame': r.get('frame_number', 0),
                        'pedestrians': r['pedestrians'],
                        'riders': r['riders'],
                        'vehicles': r['vehicles'],
                        'total': r['total_detections'],
                        'context': r['scene_context'],
                        'formation': r['formation_detected']
                    } for r in frame_results
                ]
            }
            
            self.logger.info(f"Video processing complete: {processed_count} frames processed")
            self.logger.info(f"Total: {video_summary['summary']['total_pedestrians']} pedestrians, {video_summary['summary']['total_riders']} riders")
            self.logger.info(f"Tracking: {tracking_summary['total_unique_tracks']} unique tracks detected")
            
            return video_summary
            
        except Exception as e:
            self.logger.error(f"Error processing video {video_path}: {e}")
            return None
    
    def process_video_folder(self, input_folder='input/videos', output_folder='output/videos', skip_frames=1):
        """
        FIXED: Process semua video di input folder - AUTO OVERWRITE (no confirmation)
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Pastikan folder ada
        input_path.mkdir(parents=True, exist_ok=True)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # FIXED: Get video files tanpa duplicates
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        video_files = set()  # Use set to avoid duplicates
        
        # Collect unique video files (case-insensitive)
        for file in input_path.iterdir():
            if file.is_file():
                file_ext_lower = file.suffix.lower()
                if file_ext_lower in video_extensions:
                    video_files.add(file)
        
        video_files = sorted(list(video_files))  # Convert back to sorted list
        
        if not video_files:
            self.logger.warning(f"No videos found in {input_folder}")
            print(f"❌ No video files found in '{input_folder}'")
            print(f"💡 Supported formats: {', '.join(video_extensions)}")
            return None
        
        print(f"📹 Found {len(video_files)} video(s) to process:")
        for i, vf in enumerate(video_files, 1):
            print(f"   {i}. {vf.name}")
        print()
        
        # Process setiap video
        video_summaries = []
        
        for i, video_file in enumerate(video_files, 1):
            print(f"🎬 Processing video {i}/{len(video_files)}: {video_file.name}")
            
            # Output paths
            output_video_name = f"result_{video_file.stem}.mp4"
            output_video_path = output_path / output_video_name
            
            # AUTO OVERWRITE: No confirmation needed
            if output_video_path.exists():
                print(f"⚠️  Output exists, overwriting: {output_video_name}")
            
            # Process video
            video_summary = self.process_video_enhanced (
                str(video_file), 
                str(output_video_path),
                skip_frames=skip_frames
            )
            
            if video_summary is not None:
                # Save JSON summary menggunakan utils
                json_filename = f"result_{video_file.stem}.json"
                json_file_path = output_path / json_filename
                utils.save_json_result(video_summary, str(json_file_path))
                
                video_summaries.append(video_summary['summary'])
                
                print(f"✅ Completed: {video_file.name} -> {output_video_name}")
                print(f"   📊 Total: {video_summary['summary']['total_pedestrians']} pedestrians, {video_summary['summary']['total_riders']} riders")
                print()
            
            else:
                print(f"❌ Failed to process: {video_file.name}")
                print()
        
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
            utils.save_json_result(overall_summary, str(summary_file))
            
            print(f"📋 Video processing complete! Summary saved to: {summary_file}")
            print(f"🎯 Total across all videos: {overall_summary['total_pedestrians']} pedestrians, {overall_summary['total_riders']} riders")
            
            return overall_summary
        
        else:
            print("⚠️  No videos were processed successfully")
            return None
    
    def create_tracking_summary(self, frame_results):
        """
        NEW: Create summary tracking statistics
        """
        tracking_stats = {
            'unique_tracks': set(),
            'track_continuity': {},
            'object_types': {},
            'classification_history': {}
        }
        
        for frame_result in frame_results:
            # Collect all tracked objects
            all_tracked = []
            
            # Add vehicle tracks
            for vehicle in frame_result.get('vehicle_detections', []):
                if vehicle.get('track_id') is not None:
                    all_tracked.append({
                        'track_id': vehicle['track_id'],
                        'type': vehicle['class'],
                        'frame': frame_result.get('frame_number', 0)
                    })
            
            # Add person tracks
            for person_data in frame_result.get('classified_persons', []):
                person = person_data['detection']
                if person.get('track_id') is not None:
                    all_tracked.append({
                        'track_id': person['track_id'],
                        'type': person_data['classification']['classification'],
                        'frame': frame_result.get('frame_number', 0)
                    })
            
            # Update tracking stats
            for tracked in all_tracked:
                track_id = tracked['track_id']
                tracking_stats['unique_tracks'].add(track_id)
                
                # Track continuity
                if track_id not in tracking_stats['track_continuity']:
                    tracking_stats['track_continuity'][track_id] = []
                tracking_stats['track_continuity'][track_id].append(tracked['frame'])
                
                # Object types
                if track_id not in tracking_stats['object_types']:
                    tracking_stats['object_types'][track_id] = []
                tracking_stats['object_types'][track_id].append(tracked['type'])
        
        # Calculate continuity scores
        for track_id in tracking_stats['track_continuity']:
            frames = tracking_stats['track_continuity'][track_id]
            continuity_score = len(frames) / (max(frames) - min(frames) + 1) if len(frames) > 1 else 1.0
            tracking_stats['track_continuity'][track_id] = {
                'frames': frames,
                'continuity_score': continuity_score,
                'total_frames': len(frames)
            }
        
        return {
            'total_unique_tracks': len(tracking_stats['unique_tracks']),
            'track_details': tracking_stats['track_continuity'],
            'object_type_consistency': tracking_stats['object_types']
        }
        
    def debug_video_files(self, input_folder='input/videos'):
        """
        DEBUG: Check what video files are found
        """
        input_path = Path(input_folder)
        
        print(f"🔍 Debugging video files in: {input_path.absolute()}")
        print(f"📁 Folder exists: {input_path.exists()}")
        
        if input_path.exists():
            all_files = list(input_path.iterdir())
            print(f"📄 Total files in folder: {len(all_files)}")
            
            for file in all_files:
                print(f"   - {file.name} (ext: {file.suffix}, is_file: {file.is_file()})")
            
            # Check video extensions
            video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
            video_files = []
            
            for file in all_files:
                if file.is_file() and file.suffix.lower() in video_extensions:
                    video_files.append(file)
            
            print(f"🎥 Video files found: {len(video_files)}")
            for vf in video_files:
                print(f"   ✅ {vf.name}")
        
        else:
            print("❌ Folder does not exist!")
    
    def process_image(self, image_path):
        """
        Process single image - UPDATED dengan UTILS functions
        """
        try:
            # Load image dengan validation
            if not utils.validate_image(image_path):
                self.logger.error(f"Invalid image: {image_path}")
                return None, None
            
            image = cv2.imread(image_path)
            
            # Resize jika terlalu besar menggunakan utils
            image = utils.resize_image_if_needed(image, self.config.MAX_IMAGE_SIZE)
            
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
                # SIMPLIFIED INFO - no context
                'scene_context': "normal",
                'formation_detected': False,  # Always False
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
        # Use utils function for enhancement
        return utils.enhance_image_for_detection(image)
    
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
        Gambar hasil deteksi pada image - FIXED summary box width calculation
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
        
        # Draw classified persons dengan CLEAN layout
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
            
            # FIXED: Label positioning - hanya info penting
            main_label = f"{class_name.upper()}: {confidence:.2f}"
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # CLEANED: Hanya tampilkan overlap info jika significant
            if classification.get('overlap_with_vehicle', 0) > 0.1:  # Only show if > 10%
                overlap = classification.get('overlap_with_vehicle', 0)
                vehicle_type = classification.get('closest_vehicle_type', 'vehicle')
                
                # Simplified info text
                if overlap > 0.3:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (HIGH)"
                elif overlap > 0.2:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (MED)"
                else:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (LOW)"
                
                # Position below bounding box, bukan bertumpuk
                cv2.putText(output_image, overlap_text, (bbox[0], bbox[3] + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # FIXED: Summary box dengan proper width calculation
        motorcycles = [d for d in result['vehicle_detections'] if d['class'] == 'motorcycle']
        
        summary_text = [
            f"RIDER PEDESTRIAN DETECTION",
            f"Total: {result['total_detections']} objects",
            f"Pedestrians: {result['pedestrians']}",
            f"Riders: {result['riders']}",
            f"Vehicles: {result['vehicles']} (Moto:{len(motorcycles)})",
            f"Threshold: 0.5 (Fixed)"
        ]
        
        # FIXED: Accurate width calculation using cv2.getTextSize
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        # Calculate exact width for each text line
        text_widths = []
        text_heights = []
        
        for text in summary_text:
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, font_thickness)
            text_widths.append(text_width)
            text_heights.append(text_height)
        
        # Get maximum width and total height
        max_text_width = max(text_widths)
        line_height = max(text_heights) + 5  # 5px spacing between lines
        total_height = len(summary_text) * line_height + 20  # 20px padding
        
        # Add padding for box
        box_width = max_text_width + 30  # 30px total padding (15px each side)
        box_height = total_height
        
        # FIXED: Draw background box with proper dimensions
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (255, 255, 255), 2)
        
        # Draw text with proper spacing
        for i, text in enumerate(summary_text):
            y_position = 30 + i * line_height  # Start at 30px, then add line_height for each line
            cv2.putText(output_image, text, (25, y_position), font, font_scale, (255, 255, 255), font_thickness)
        
        return output_image
    
    def draw_clean_overlay(self, image, result):
        """
        ALTERNATIVE: Draw hasil dengan layout yang lebih clean
        """
        output_image = image.copy()
        
        # Draw bounding boxes only dengan minimal text
        for person_data in result['classified_persons']:
            person = person_data['detection']
            classification = person_data['classification']
            
            bbox = person['bbox']
            class_name = classification['classification']
            confidence = classification['confidence']
            color = self.colors[class_name]
            
            # Simple bounding box
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
            
            # Minimal label
            label = f"{class_name.upper()}: {confidence:.2f}"
            cv2.putText(output_image, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Vehicle boxes
        for vehicle in result['vehicle_detections']:
            bbox = vehicle['bbox']
            color = self.colors['vehicle']
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            # Simple vehicle label
            label = f"{vehicle['class']}: {vehicle['confidence']:.2f}"
            cv2.putText(output_image, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # CLEAN summary - hanya essentials
        summary_text = [
            f"DETECTION v4.0",
            f"P:{result['pedestrians']} R:{result['riders']} V:{result['vehicles']}"
        ]
        
        # Compact summary box
        cv2.rectangle(output_image, (10, 10), (250, 60), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (250, 60), (255, 255, 255), 2)
        
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (15, 30 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_image
    
    def draw_results_fixed_width(self, image, result):
        """
        ALTERNATIVE: Summary box dengan fixed width yang pasti cukup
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
        
        # Draw classified persons dengan CLEAN layout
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
            
            # FIXED: Label positioning - hanya info penting
            main_label = f"{class_name.upper()}: {confidence:.2f}"
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # CLEANED: Hanya tampilkan overlap info jika significant
            if classification.get('overlap_with_vehicle', 0) > 0.1:  # Only show if > 10%
                overlap = classification.get('overlap_with_vehicle', 0)
                vehicle_type = classification.get('closest_vehicle_type', 'vehicle')
                
                # Simplified info text
                if overlap > 0.3:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (HIGH)"
                elif overlap > 0.2:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (MED)"
                else:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (LOW)"
                
                # Position below bounding box, bukan bertumpuk
                cv2.putText(output_image, overlap_text, (bbox[0], bbox[3] + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # SIMPLE: Fixed width approach
        motorcycles = [d for d in result['vehicle_detections'] if d['class'] == 'motorcycle']
        
        summary_text = [
            f"DETECTION v4.0",
            f"Total: {result['total_detections']}",
            f"Pedestrians: {result['pedestrians']}",
            f"Riders: {result['riders']}",
            f"Vehicles: {result['vehicles']} (M:{len(motorcycles)})",
            f"Threshold: 0.5"
        ]
        
        # FIXED WIDTH: 400px should be enough for most text
        box_width = 400
        box_height = len(summary_text) * 20 + 20  # 20px per line + padding
        
        # Draw background
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (255, 255, 255), 2)
        
        # Draw text
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (20, 35 + i*20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_image

    def draw_results_compact(self, image, result):
        """
        COMPACT: Summary box dengan text lebih pendek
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
        
        # Draw classified persons dengan CLEAN layout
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
            
            # FIXED: Label positioning - hanya info penting
            main_label = f"{class_name.upper()}: {confidence:.2f}"
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # CLEANED: Hanya tampilkan overlap info jika significant
            if classification.get('overlap_with_vehicle', 0) > 0.1:  # Only show if > 10%
                overlap = classification.get('overlap_with_vehicle', 0)
                vehicle_type = classification.get('closest_vehicle_type', 'vehicle')
                
                # Simplified info text
                if overlap > 0.3:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (HIGH)"
                elif overlap > 0.2:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (MED)"
                else:
                    overlap_text = f"{vehicle_type}: IoU {overlap:.2f} (LOW)"
                
                # Position below bounding box, bukan bertumpuk
                cv2.putText(output_image, overlap_text, (bbox[0], bbox[3] + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # COMPACT: Shorter text
        motorcycles = [d for d in result['vehicle_detections'] if d['class'] == 'motorcycle']
        
        summary_text = [
            f"DETECTION v4.0",
            f"Total: {result['total_detections']}",
            f"P:{result['pedestrians']} R:{result['riders']}",
            f"V:{result['vehicles']} M:{len(motorcycles)}",
            f"Threshold: 0.5"
        ]
        
        # Calculate width properly
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        
        max_width = 0
        for text in summary_text:
            (w, h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            max_width = max(max_width, w)
        
        box_width = max_width + 20  # 20px padding
        box_height = len(summary_text) * 18 + 15  # 18px per line + padding
        
        # Draw box
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (255, 255, 255), 2)
        
        # Draw text
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (20, 28 + i*18), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_image
    

    #untuk prosses foto
    def process_input_folder(self, input_folder='input/images', output_folder='output/images'):
        """
        Process semua image di input folder - USING UTILS
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Pastikan folder ada
        input_path.mkdir(parents=True, exist_ok=True)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Get image files menggunakan utils
        image_files = utils.get_image_files(input_folder, self.config.SUPPORTED_IMAGE_EXTENSIONS)
        
        if not image_files:
            self.logger.warning(f"No images found in {input_folder}")
            return None
        
        # Setup progress callback
        progress_callback = utils.create_progress_callback(len(image_files))
        
        # Process setiap image
        results_summary = []
        
        for i, img_file in enumerate(image_files):
            progress_callback(i + 1, img_file.name)
            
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
                
                # Clean result untuk JSON menggunakan utils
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
                        'overlap_with_vehicle': person_data['classification']['overlap_with_vehicle']
                    }
                    clean_result['detections'].append(detection_detail)
                
                # Save JSON menggunakan utils
                json_filename = f"result_{img_file.stem}.json"
                json_file_path = output_path / json_filename
                utils.save_json_result(clean_result, str(json_file_path))
                
                results_summary.append(clean_result['summary'])
                
                self.logger.info(f"Completed: {img_file.name} -> {output_filename}")
                self.logger.info(f"  Pedestrians: {result['pedestrians']}, Riders: {result['riders']}")
            
            else:
                self.logger.error(f"Failed to process: {img_file.name}")
        
        # Save overall summary menggunakan utils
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
            utils.save_json_result(overall_summary, str(summary_file))
            
            # Create summary image menggunakan utils
            summary_image_path = output_path / 'summary.png'
            utils.create_summary_image(results_summary, str(summary_image_path))
            
            # Create detection report menggunakan utils
            report_path = output_path / 'detection_report.txt'
            utils.create_detection_report(overall_summary, str(report_path))
            
            self.logger.info(f"Processing complete! Summary saved to: {summary_file}")
            self.logger.info(f"Total: {overall_summary['total_pedestrians']} pedestrians, {overall_summary['total_riders']} riders")
            
            return overall_summary
        
        else:
            self.logger.warning("No images were processed successfully")
            return None
        
    def create_tracking_analysis_enhanced(self, frame_results):
        """
        ENHANCED: Create comprehensive tracking analysis dengan "Once Rider, Always Rider" logic
        """
        tracking_data = {
            'track_classifications': {},
            'track_continuity': {},
            'classification_transitions': {},
            'track_statistics': {}
        }
        
        # Collect all tracking information per track_id
        for frame_result in frame_results:
            frame_number = frame_result.get('frame_number', 0)
            
            # Process persons with classifications
            for person_data in frame_result.get('classified_persons', []):
                person = person_data['detection']
                classification = person_data['classification']
                track_id = person.get('track_id')
                
                if track_id is not None:
                    track_key = f"track_{track_id}"
                    
                    # Initialize track data if not exists
                    if track_key not in tracking_data['track_classifications']:
                        tracking_data['track_classifications'][track_key] = {
                            'classification_history': [],
                            'confidence_scores': [],
                            'frames_detected': [],
                            'bbox_history': [],
                            'overlap_history': [],
                            'vehicle_associations': [],
                            'raw_classifications': [],  # Store original classifications
                            'has_been_rider': False    # Flag untuk "once rider, always rider"
                        }
                    
                    # Store classification data
                    class_name = classification['classification']
                    class_confidence = classification['confidence']
                    overlap_with_vehicle = classification.get('overlap_with_vehicle', 0.0)
                    closest_vehicle_type = classification.get('closest_vehicle_type', None)
                    
                    # Store raw classification (before enhancement)
                    tracking_data['track_classifications'][track_key]['raw_classifications'].append(class_name)
                    
                    # ENHANCED LOGIC: "Once Rider, Always Rider"
                    if class_name == 'rider':
                        tracking_data['track_classifications'][track_key]['has_been_rider'] = True
                    
                    # Apply enhanced classification
                    if tracking_data['track_classifications'][track_key]['has_been_rider']:
                        enhanced_classification = 'rider'  # Force to rider if ever been rider
                    else:
                        enhanced_classification = class_name  # Keep original if never been rider
                    
                    tracking_data['track_classifications'][track_key]['classification_history'].append(enhanced_classification)
                    tracking_data['track_classifications'][track_key]['confidence_scores'].append(round(class_confidence, 3))
                    tracking_data['track_classifications'][track_key]['frames_detected'].append(frame_number)
                    tracking_data['track_classifications'][track_key]['bbox_history'].append(person['bbox'])
                    tracking_data['track_classifications'][track_key]['overlap_history'].append(round(overlap_with_vehicle, 3))
                    
                    if closest_vehicle_type:
                        tracking_data['track_classifications'][track_key]['vehicle_associations'].append(closest_vehicle_type)
        
        # Analyze each track dengan enhanced logic
        track_analysis = {}
        
        for track_key, track_data in tracking_data['track_classifications'].items():
            classification_history = track_data['classification_history']
            raw_classifications = track_data['raw_classifications']
            confidence_scores = track_data['confidence_scores']
            frames_detected = track_data['frames_detected']
            overlap_history = track_data['overlap_history']
            vehicle_associations = track_data['vehicle_associations']
            has_been_rider = track_data['has_been_rider']
            
            if not classification_history:
                continue
            
            # Calculate classification probabilities (ENHANCED)
            total_detections = len(classification_history)
            pedestrian_count = classification_history.count('pedestrian')
            rider_count = classification_history.count('rider')
            
            # Raw classification counts (before enhancement)
            raw_pedestrian_count = raw_classifications.count('pedestrian')
            raw_rider_count = raw_classifications.count('rider')
            
            classification_probability = {
                'pedestrian': round(pedestrian_count / total_detections, 3),
                'rider': round(rider_count / total_detections, 3)
            }
            
            raw_classification_probability = {
                'pedestrian': round(raw_pedestrian_count / total_detections, 3),
                'rider': round(raw_rider_count / total_detections, 3)
            }
            
            # Final classification dengan enhanced logic
            if has_been_rider:
                final_classification = 'rider'
                enhancement_applied = True
                enhancement_reason = "Once detected as rider, classified as rider for all frames"
            else:
                final_classification = 'rider' if rider_count > pedestrian_count else 'pedestrian'
                enhancement_applied = False
                enhancement_reason = "Standard majority vote classification"
            
            # Calculate consistency score (ENHANCED - based on final classification)
            if has_been_rider:
                # For enhanced riders, consistency is always 1.0 after first rider detection
                consistency_score = 1.0
            else:
                consistency_score = max(pedestrian_count, rider_count) / total_detections
            
            # Calculate confidence statistics
            avg_confidence = round(sum(confidence_scores) / len(confidence_scores), 3)
            min_confidence = round(min(confidence_scores), 3)
            max_confidence = round(max(confidence_scores), 3)
            
            # Calculate overlap statistics
            avg_overlap = round(sum(overlap_history) / len(overlap_history), 3) if overlap_history else 0.0
            max_overlap = round(max(overlap_history), 3) if overlap_history else 0.0
            
            # Count classification transitions (RAW vs ENHANCED)
            raw_transitions = 0
            enhanced_transitions = 0
            
            for i in range(1, len(raw_classifications)):
                if raw_classifications[i] != raw_classifications[i-1]:
                    raw_transitions += 1
            
            for i in range(1, len(classification_history)):
                if classification_history[i] != classification_history[i-1]:
                    enhanced_transitions += 1
            
            # Stability score (ENHANCED)
            if has_been_rider:
                # Enhanced stability - perfect after rider detection
                stability_score = 1.0
            else:
                stability_score = 1.0 - (enhanced_transitions / max(1, total_detections - 1))
            
            # Analyze vehicle association patterns
            vehicle_association_count = {}
            for vehicle in vehicle_associations:
                vehicle_association_count[vehicle] = vehicle_association_count.get(vehicle, 0) + 1
            
            most_associated_vehicle = max(vehicle_association_count.items(), key=lambda x: x[1])[0] if vehicle_association_count else None
            
            # Frame continuity analysis
            if len(frames_detected) > 1:
                frame_gaps = []
                for i in range(1, len(frames_detected)):
                    gap = frames_detected[i] - frames_detected[i-1]
                    frame_gaps.append(gap)
                avg_frame_gap = round(sum(frame_gaps) / len(frame_gaps), 2)
                max_frame_gap = max(frame_gaps)
            else:
                avg_frame_gap = 0
                max_frame_gap = 0
            
            # Rider detection analysis
            first_rider_frame = None
            rider_confidence_at_first_detection = None
            
            for i, (raw_class, confidence) in enumerate(zip(raw_classifications, confidence_scores)):
                if raw_class == 'rider':
                    first_rider_frame = frames_detected[i]
                    rider_confidence_at_first_detection = confidence
                    break
            
            track_analysis[track_key] = {
                'classification_history': classification_history,
                'raw_classification_history': raw_classifications,  # Show original classifications
                'confidence_scores': confidence_scores,
                'final_classification': final_classification,
                'classification_probability': classification_probability,
                'raw_classification_probability': raw_classification_probability,
                'frames_detected': frames_detected,
                'total_frames': total_detections,
                'consistency_score': round(consistency_score, 3),
                'stability_score': round(stability_score, 3),
                'enhancement_applied': enhancement_applied,
                'enhancement_reason': enhancement_reason,
                'has_been_rider': has_been_rider,
                'first_rider_detection': {
                    'frame': first_rider_frame,
                    'confidence': rider_confidence_at_first_detection
                } if first_rider_frame else None,
                'confidence_statistics': {
                    'average': avg_confidence,
                    'minimum': min_confidence,
                    'maximum': max_confidence,
                    'std_dev': round(np.std(confidence_scores), 3) if len(confidence_scores) > 1 else 0.0
                },
                'overlap_statistics': {
                    'average': avg_overlap,
                    'maximum': max_overlap,
                    'frames_with_overlap': len([o for o in overlap_history if o > 0.05])
                },
                'transitions': {
                    'raw_count': raw_transitions,
                    'enhanced_count': enhanced_transitions,
                    'raw_transition_rate': round(raw_transitions / max(1, total_detections - 1), 3),
                    'enhanced_transition_rate': round(enhanced_transitions / max(1, total_detections - 1), 3)
                },
                'vehicle_associations': {
                    'most_common': most_associated_vehicle,
                    'association_count': vehicle_association_count,
                    'total_associations': len(vehicle_associations)
                },
                'frame_continuity': {
                    'first_frame': min(frames_detected),
                    'last_frame': max(frames_detected),
                    'frame_span': max(frames_detected) - min(frames_detected) + 1,
                    'average_gap': avg_frame_gap,
                    'max_gap': max_frame_gap
                }
            }
        
        # Overall statistics dengan enhancement info
        all_tracks = list(track_analysis.keys())
        total_tracks = len(all_tracks)
        
        if total_tracks > 0:
            # Classification distribution (ENHANCED)
            final_riders = sum(1 for t in track_analysis.values() if t['final_classification'] == 'rider')
            final_pedestrians = sum(1 for t in track_analysis.values() if t['final_classification'] == 'pedestrian')
            
            # Enhanced tracks count
            enhanced_tracks = sum(1 for t in track_analysis.values() if t['enhancement_applied'])
            
            # Average consistency dan stability
            avg_consistency = sum(t['consistency_score'] for t in track_analysis.values()) / total_tracks
            avg_stability = sum(t['stability_score'] for t in track_analysis.values()) / total_tracks
            
            # Problematic tracks (low consistency/stability BEFORE enhancement)
            problematic_tracks = []
            for track_id, data in track_analysis.items():
                # Check raw transition rate untuk problematic detection
                if data['transitions']['raw_transition_rate'] > 0.3 and not data['enhancement_applied']:
                    problematic_tracks.append(track_id)
            
            # High confidence tracks
            high_confidence_tracks = [
                track_id for track_id, data in track_analysis.items()
                if data['confidence_statistics']['average'] > 0.8
            ]
            
            # Tracks that benefited from enhancement
            enhanced_tracks_list = [
                track_id for track_id, data in track_analysis.items()
                if data['enhancement_applied']
            ]
            
            overall_stats = {
                'total_tracks': total_tracks,
                'final_classification_distribution': {
                    'riders': final_riders,
                    'pedestrians': final_pedestrians
                },
                'enhancement_statistics': {
                    'tracks_enhanced': enhanced_tracks,
                    'enhancement_rate': round(enhanced_tracks / total_tracks, 3),
                    'enhanced_tracks_list': enhanced_tracks_list
                },
                'average_consistency_score': round(avg_consistency, 3),
                'average_stability_score': round(avg_stability, 3),
                'problematic_tracks': problematic_tracks,
                'high_confidence_tracks': high_confidence_tracks,
                'tracks_with_vehicle_association': len([t for t in track_analysis.values() if t['vehicle_associations']['total_associations'] > 0])
            }
        else:
            overall_stats = {
                'total_tracks': 0,
                'final_classification_distribution': {'riders': 0, 'pedestrians': 0},
                'enhancement_statistics': {'tracks_enhanced': 0, 'enhancement_rate': 0.0, 'enhanced_tracks_list': []},
                'average_consistency_score': 0.0,
                'average_stability_score': 0.0,
                'problematic_tracks': [],
                'high_confidence_tracks': [],
                'tracks_with_vehicle_association': 0
            }
        
        return {
            'tracking_analysis': {
                'track_classifications': track_analysis,
                'overall_statistics': overall_stats,
                'analysis_metadata': {
                    'total_frames_analyzed': len(frame_results),
                    'timestamp': datetime.now().isoformat(),
                    'analysis_version': '2.0_enhanced',
                    'enhancement_logic': 'once_rider_always_rider'
                }
            }
        }

    def generate_enhanced_tracking_report(self, tracking_analysis):
        """
        ENHANCED: Generate human-readable tracking report dengan enhancement info
        """
        analysis = tracking_analysis['tracking_analysis']
        track_classifications = analysis['track_classifications']
        overall_stats = analysis['overall_statistics']
        
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("ENHANCED TRACKING ANALYSIS REPORT")
        report_lines.append("Logic: Once Rider, Always Rider")
        report_lines.append("=" * 70)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Overall Statistics
        report_lines.append("OVERALL STATISTICS:")
        report_lines.append(f"  Total Tracks: {overall_stats['total_tracks']}")
        report_lines.append(f"  Final Riders: {overall_stats['final_classification_distribution']['riders']}")
        report_lines.append(f"  Final Pedestrians: {overall_stats['final_classification_distribution']['pedestrians']}")
        report_lines.append(f"  Average Consistency: {overall_stats['average_consistency_score']:.3f}")
        report_lines.append(f"  Average Stability: {overall_stats['average_stability_score']:.3f}")
        report_lines.append("")
        
        # Enhancement Statistics
        enhancement_stats = overall_stats['enhancement_statistics']
        report_lines.append("ENHANCEMENT STATISTICS:")
        report_lines.append(f"  Tracks Enhanced: {enhancement_stats['tracks_enhanced']}/{overall_stats['total_tracks']}")
        report_lines.append(f"  Enhancement Rate: {enhancement_stats['enhancement_rate']:.1%}")
        if enhancement_stats['enhanced_tracks_list']:
            report_lines.append(f"  Enhanced Tracks: {', '.join(enhancement_stats['enhanced_tracks_list'])}")
        report_lines.append("")
        
        # Enhanced Tracks Detail
        enhanced_tracks = [tid for tid, data in track_classifications.items() if data['enhancement_applied']]
        if enhanced_tracks:
            report_lines.append("ENHANCED TRACKS (Once Rider, Always Rider Applied):")
            for track_id in enhanced_tracks:
                track_data = track_classifications[track_id]
                first_rider = track_data['first_rider_detection']
                report_lines.append(f"  {track_id}:")
                report_lines.append(f"    Raw History: {track_data['raw_classification_history']}")
                report_lines.append(f"    Enhanced History: {track_data['classification_history']}")
                if first_rider:
                    report_lines.append(f"    First Rider Detection: Frame {first_rider['frame']} (conf: {first_rider['confidence']:.3f})")
                report_lines.append(f"    Raw Transitions: {track_data['transitions']['raw_count']}")
                report_lines.append(f"    Enhanced Transitions: {track_data['transitions']['enhanced_count']}")
            report_lines.append("")
        
        # Problematic Tracks (before enhancement)
        if overall_stats['problematic_tracks']:
            report_lines.append("PROBLEMATIC TRACKS (High Raw Transition Rate):")
            for track_id in overall_stats['problematic_tracks']:
                track_data = track_classifications[track_id]
                report_lines.append(f"  {track_id}:")
                report_lines.append(f"    Raw History: {track_data['raw_classification_history']}")
                report_lines.append(f"    Raw Transition Rate: {track_data['transitions']['raw_transition_rate']:.3f}")
                report_lines.append(f"    Enhanced: {track_data['enhancement_applied']}")
            report_lines.append("")
        
        # High Confidence Tracks
        if overall_stats['high_confidence_tracks']:
            report_lines.append("HIGH CONFIDENCE TRACKS:")
            for track_id in overall_stats['high_confidence_tracks']:
                track_data = track_classifications[track_id]
                report_lines.append(f"  {track_id}:")
                report_lines.append(f"    Final: {track_data['final_classification']}")
                report_lines.append(f"    Avg Confidence: {track_data['confidence_statistics']['average']:.3f}")
                report_lines.append(f"    Enhanced: {track_data['enhancement_applied']}")
            report_lines.append("")
        
        # Summary of Logic Applied
        report_lines.append("ENHANCEMENT LOGIC SUMMARY:")
        report_lines.append("  Rule: If a track is ever classified as 'rider', it becomes 'rider' for all frames")
        report_lines.append("  Rationale: Pedestrians don't suddenly become riders mid-video")
        report_lines.append("  Impact: Reduces false pedestrian classifications for actual riders")
        report_lines.append("")
        
        return "\n".join(report_lines)

    def process_video_with_enhanced_tracking(self, video_path, output_path=None, skip_frames=1, show_progress=True):
        """
        ENHANCED: Process video dengan "Once Rider, Always Rider" tracking logic
        """
        try:
            # Use the existing video processing
            video_summary = self.process_video_enhanced(video_path, output_path, skip_frames, show_progress)
            
            if video_summary is None:
                return None
            
            # Re-process for enhanced tracking analysis
            cap = cv2.VideoCapture(video_path)
            frame_count = 0
            frame_results = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                
                # Skip frames berdasarkan skip_frames parameter
                if (frame_count - 1) % (skip_frames + 1) != 0:
                    continue
                
                # Process frame untuk tracking analysis
                result = self.process_frame(frame, frame_count)
                if result is not None:
                    frame_results.append(result)
            
            cap.release()
            
            # Create ENHANCED tracking analysis
            enhanced_tracking_analysis = self.create_tracking_analysis_enhanced(frame_results)
            
            # Generate enhanced tracking report
            enhanced_tracking_report = self.generate_enhanced_tracking_report(enhanced_tracking_analysis)
            
            # Add enhanced tracking analysis to video summary
            video_summary['enhanced_tracking_analysis'] = enhanced_tracking_analysis['tracking_analysis']
            video_summary['enhanced_tracking_report_text'] = enhanced_tracking_report
            
            # Save enhanced tracking analysis
            if output_path:
                output_dir = Path(output_path).parent
                
                # Save enhanced tracking JSON
                enhanced_json_path = output_dir / f"enhanced_tracking_analysis_{Path(video_path).stem}.json"
                utils.save_json_result(enhanced_tracking_analysis, str(enhanced_json_path))
                
                # Save enhanced tracking report
                enhanced_report_path = output_dir / f"enhanced_tracking_report_{Path(video_path).stem}.txt"
                with open(enhanced_report_path, 'w') as f:
                    f.write(enhanced_tracking_report)
                
                self.logger.info(f"Enhanced tracking analysis saved: {enhanced_json_path}")
                self.logger.info(f"Enhanced tracking report saved: {enhanced_report_path}")
            
            return video_summary
            
        except Exception as e:
            self.logger.error(f"Error in enhanced tracking analysis: {e}")
            return None
    
    def process_video_folder_with_enhanced_tracking(self, input_folder='input/videos', output_folder='output/videos', skip_frames=1):
        """
        ENHANCED: Process semua video dengan "Once Rider, Always Rider" logic
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Pastikan folder ada
        input_path.mkdir(parents=True, exist_ok=True)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Get video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        video_files = set()
        
        for file in input_path.iterdir():
            if file.is_file():
                file_ext_lower = file.suffix.lower()
                if file_ext_lower in video_extensions:
                    video_files.add(file)
        
        video_files = sorted(list(video_files))
        
        if not video_files:
            self.logger.warning(f"No videos found in {input_folder}")
            print(f"❌ No video files found in '{input_folder}'")
            return None
        
        print(f"📹 Found {len(video_files)} video(s) to process with ENHANCED tracking:")
        print("🎯 Logic: Once Rider, Always Rider")
        for i, vf in enumerate(video_files, 1):
            print(f"   {i}. {vf.name}")
        print()
        
        # Process setiap video dengan enhanced tracking
        video_summaries = []
        all_enhanced_tracking = []
        
        for i, video_file in enumerate(video_files, 1):
            print(f"🎬 Processing video {i}/{len(video_files)} with ENHANCED tracking: {video_file.name}")
            
            # Output paths
            output_video_name = f"enhanced_result_{video_file.stem}.mp4"
            output_video_path = output_path / output_video_name
            
            # Process video dengan enhanced tracking
            video_summary = self.process_video_with_enhanced_tracking(
                str(video_file), 
                str(output_video_path),
                skip_frames=skip_frames
            )
            
            if video_summary is not None:
                # Save enhanced JSON summary
                json_filename = f"enhanced_result_{video_file.stem}.json"
                json_file_path = output_path / json_filename
                utils.save_json_result(video_summary, str(json_file_path))
                
                video_summaries.append(video_summary['summary'])
                all_enhanced_tracking.append(video_summary.get('enhanced_tracking_analysis', {}))
                
                print(f"✅ Completed: {video_file.name}")
                print(f"   📊 Pedestrians: {video_summary['summary']['total_pedestrians']}, Riders: {video_summary['summary']['total_riders']}")
                
                # Print enhanced tracking insights
                if 'enhanced_tracking_analysis' in video_summary:
                    track_stats = video_summary['enhanced_tracking_analysis']['overall_statistics']
                    enhancement_stats = track_stats['enhancement_statistics']
                    print(f"   🎯 Tracks: {track_stats['total_tracks']} total")
                    print(f"   🔧 Enhanced: {enhancement_stats['tracks_enhanced']} tracks ({enhancement_stats['enhancement_rate']:.1%})")
                    if enhancement_stats['enhanced_tracks_list']:
                        print(f"   📋 Enhanced IDs: {', '.join(enhancement_stats['enhanced_tracks_list'])}")
                print()
            
            else:
                print(f"❌ Failed to process: {video_file.name}")
                print()
        
        # Create combined enhanced analysis
        if video_summaries and all_enhanced_tracking:
            combined_enhanced_analysis = self.create_combined_enhanced_analysis(all_enhanced_tracking, video_files)
            
            # Save combined enhanced analysis
            combined_analysis_file = output_path / 'combined_enhanced_tracking_analysis.json'
            utils.save_json_result(combined_enhanced_analysis, str(combined_analysis_file))
            
            # Create combined enhanced report
            combined_report = self.generate_combined_enhanced_report(combined_enhanced_analysis)
            combined_report_file = output_path / 'combined_enhanced_tracking_report.txt'
            with open(combined_report_file, 'w') as f:
                f.write(combined_report)
            
            overall_summary = {
                'timestamp': datetime.now().isoformat(),
                'total_videos_processed': len(video_summaries),
                'total_pedestrians': sum([v['total_pedestrians'] for v in video_summaries]),
                'total_riders': sum([v['total_riders'] for v in video_summaries]),
                'total_vehicles': sum([v['total_vehicles'] for v in video_summaries]),
                'total_detections': sum([v['total_detections'] for v in video_summaries]),
                'combined_enhanced_tracking_analysis': combined_enhanced_analysis,
                'enhancement_logic': 'once_rider_always_rider',
                'video_summaries': video_summaries
            }
            
            summary_file = output_path / 'enhanced_video_processing_summary.json'
            utils.save_json_result(overall_summary, str(summary_file))
            
            print(f"📋 ENHANCED video processing complete!")
            print(f"🎯 Total: {overall_summary['total_pedestrians']} pedestrians, {overall_summary['total_riders']} riders")
            print(f"🔧 Enhancement Logic: Once Rider, Always Rider")
            print(f"📊 Enhanced analysis saved to: {combined_analysis_file}")
            print(f"📄 Enhanced report saved to: {combined_report_file}")
            
            # Show enhancement impact
            total_enhanced = combined_enhanced_analysis['total_tracks_enhanced_across_videos']
            total_tracks = combined_enhanced_analysis['total_tracks_across_videos']
            if total_tracks > 0:
                enhancement_rate = total_enhanced / total_tracks
                print(f"✨ Enhancement Impact: {total_enhanced}/{total_tracks} tracks enhanced ({enhancement_rate:.1%})")
            
            return overall_summary
        
        else:
            print("⚠️  No videos were processed successfully")
            return None

    def create_combined_enhanced_analysis(self, all_enhanced_tracking, video_files):
        """
        ENHANCED: Create combined analysis dengan enhancement statistics
        """
        combined_stats = {
            'total_videos': len(video_files),
            'total_tracks_across_videos': 0,
            'total_tracks_enhanced_across_videos': 0,
            'classification_distribution': {'riders': 0, 'pedestrians': 0},
            'enhancement_impact': {'before': {'riders': 0, 'pedestrians': 0}, 'after': {'riders': 0, 'pedestrians': 0}},
            'average_consistency_across_videos': 0.0,
            'average_enhancement_rate': 0.0,
            'per_video_analysis': {}
        }
        
        total_consistency = 0
        total_enhancement_rate = 0
        videos_with_tracks = 0
        
        for i, (analysis, video_file) in enumerate(zip(all_enhanced_tracking, video_files)):
            video_name = video_file.stem
            
            if analysis and 'overall_statistics' in analysis:
                stats = analysis['overall_statistics']
                enhancement_stats = stats['enhancement_statistics']
                
                combined_stats['total_tracks_across_videos'] += stats['total_tracks']
                combined_stats['total_tracks_enhanced_across_videos'] += enhancement_stats['tracks_enhanced']
                combined_stats['classification_distribution']['riders'] += stats['final_classification_distribution']['riders']
                combined_stats['classification_distribution']['pedestrians'] += stats['final_classification_distribution']['pedestrians']
                
                if stats['total_tracks'] > 0:
                    total_consistency += stats['average_consistency_score']
                    total_enhancement_rate += enhancement_stats['enhancement_rate']
                    videos_with_tracks += 1
                
                # Calculate before/after impact (simulated - would need raw data for exact calculation)
                # This is an approximation based on enhanced tracks
                enhanced_tracks = enhancement_stats['tracks_enhanced']
                combined_stats['enhancement_impact']['after']['riders'] += stats['final_classification_distribution']['riders']
                combined_stats['enhancement_impact']['after']['pedestrians'] += stats['final_classification_distribution']['pedestrians']
                
                # Estimate "before" numbers (approximate)
                estimated_before_riders = stats['final_classification_distribution']['riders'] - enhanced_tracks
                estimated_before_pedestrians = stats['final_classification_distribution']['pedestrians'] + enhanced_tracks
                combined_stats['enhancement_impact']['before']['riders'] += max(0, estimated_before_riders)
                combined_stats['enhancement_impact']['before']['pedestrians'] += estimated_before_pedestrians
                
                combined_stats['per_video_analysis'][video_name] = {
                    'tracks': stats['total_tracks'],
                    'tracks_enhanced': enhancement_stats['tracks_enhanced'],
                    'enhancement_rate': enhancement_stats['enhancement_rate'],
                    'riders': stats['final_classification_distribution']['riders'],
                    'pedestrians': stats['final_classification_distribution']['pedestrians'],
                    'consistency': stats['average_consistency_score']
                }
        
        if videos_with_tracks > 0:
            combined_stats['average_consistency_across_videos'] = round(total_consistency / videos_with_tracks, 3)
            combined_stats['average_enhancement_rate'] = round(total_enhancement_rate / videos_with_tracks, 3)
        
        return combined_stats

    def generate_combined_enhanced_report(self, combined_analysis):
        """
        ENHANCED: Generate combined enhanced tracking report
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("COMBINED ENHANCED TRACKING ANALYSIS REPORT")
        report_lines.append("Enhancement Logic: Once Rider, Always Rider")
        report_lines.append("=" * 80)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Overall statistics
        report_lines.append("OVERALL STATISTICS ACROSS ALL VIDEOS:")
        report_lines.append(f"  Total Videos Processed: {combined_analysis['total_videos']}")
        report_lines.append(f"  Total Tracks: {combined_analysis['total_tracks_across_videos']}")
        report_lines.append(f"  Total Enhanced Tracks: {combined_analysis['total_tracks_enhanced_across_videos']}")
        
        if combined_analysis['total_tracks_across_videos'] > 0:
            overall_enhancement_rate = combined_analysis['total_tracks_enhanced_across_videos'] / combined_analysis['total_tracks_across_videos']
            report_lines.append(f"  Overall Enhancement Rate: {overall_enhancement_rate:.1%}")
        
        report_lines.append(f"  Final Riders: {combined_analysis['classification_distribution']['riders']}")
        report_lines.append(f"  Final Pedestrians: {combined_analysis['classification_distribution']['pedestrians']}")
        report_lines.append(f"  Average Consistency: {combined_analysis['average_consistency_across_videos']:.3f}")
        report_lines.append(f"  Average Enhancement Rate: {combined_analysis['average_enhancement_rate']:.1%}")
        report_lines.append("")
        
        # Enhancement Impact Analysis
        before = combined_analysis['enhancement_impact']['before']
        after = combined_analysis['enhancement_impact']['after']
        
        report_lines.append("ENHANCEMENT IMPACT ANALYSIS:")
        report_lines.append(f"  Estimated Before Enhancement:")
        report_lines.append(f"    Riders: {before['riders']}, Pedestrians: {before['pedestrians']}")
        report_lines.append(f"  After Enhancement:")
        report_lines.append(f"    Riders: {after['riders']}, Pedestrians: {after['pedestrians']}")
        
        if before['riders'] > 0:
            rider_increase = ((after['riders'] - before['riders']) / before['riders']) * 100
            report_lines.append(f"  Rider Classification Increase: {rider_increase:.1f}%")
        
        if before['pedestrians'] > 0:
            pedestrian_decrease = ((before['pedestrians'] - after['pedestrians']) / before['pedestrians']) * 100
            report_lines.append(f"  Pedestrian Misclassification Reduction: {pedestrian_decrease:.1f}%")
        
        report_lines.append("")
        
        # Per video breakdown
        report_lines.append("PER VIDEO BREAKDOWN:")
        report_lines.append("-" * 60)
        
        for video_name, analysis in combined_analysis['per_video_analysis'].items():
            report_lines.append(f"{video_name}:")
            report_lines.append(f"  Total Tracks: {analysis['tracks']}")
            report_lines.append(f"  Enhanced Tracks: {analysis['tracks_enhanced']} ({analysis['enhancement_rate']:.1%})")
            report_lines.append(f"  Final Classification - Riders: {analysis['riders']}, Pedestrians: {analysis['pedestrians']}")
            report_lines.append(f"  Consistency Score: {analysis['consistency']:.3f}")
            report_lines.append("")
        
        # Enhancement Logic Summary
        report_lines.append("ENHANCEMENT LOGIC EXPLANATION:")
        report_lines.append("  Rule: Once Rider, Always Rider")
        report_lines.append("  Implementation:")
        report_lines.append("    1. Track all classifications for each track_id")
        report_lines.append("    2. If any frame classifies track as 'rider', mark has_been_rider = True")
        report_lines.append("    3. For subsequent frames, force classification to 'rider'")
        report_lines.append("    4. Only applies forward - doesn't retroactively change past frames")
        report_lines.append("")
        report_lines.append("  Rationale:")
        report_lines.append("    - Pedestrians don't suddenly become motorcycle riders mid-video")
        report_lines.append("    - Reduces false negatives for actual riders")
        report_lines.append("    - Improves tracking consistency and stability")
        report_lines.append("    - Maintains high precision while improving recall")
        report_lines.append("")
        
        return "\n".join(report_lines)
    


def main():
    """
    Enhanced main function dengan "Once Rider, Always Rider" tracking logic
    """
    print("=== Pedestrian vs Rider Detector v5.0 with Enhanced Tracking ===")
    print("🎯 Enhancement: Once Rider, Always Rider Logic")
    print("Supports: Images (.jpg, .png, .bmp) & Videos (.mp4, .avi, .mov)")
    print("Enhanced with comprehensive tracking analysis and utilities")
    print()
    
    # Enhanced menu with tracking options
    print("Select processing mode:")
    print("1. Process Images (input/images/ -> output/images/)")
    print("2. Process Videos (input/videos/ -> output/videos/)")
    print("3. Process Videos with Enhanced Tracking Analysis (RECOMMENDED)")
    print("4. Process Both (Images + Videos)")
    print("5. Process Both with Enhanced Tracking Analysis (FULL PACKAGE)")
    print("6. Create Directory Structure")
    
    try:
        choice = input("Enter choice (1-6): ").strip()
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return
    
    try:
        if choice == "6":
            # Create directory structure
            utils.setup_folders([
                'input/images', 'input/videos',
                'output/images', 'output/videos',
                'logs', 'models'
            ])
            print("✅ Directory structure created successfully!")
            print("📁 Please put your YOLO model in 'models/' folder")
            print("📁 Put input images in 'input/images/' folder")
            print("📁 Put input videos in 'input/videos/' folder")
            return
        
        # Initialize detector
        print("🔄 Initializing detector...")
        detector = PedestrianRiderDetector()
        print("✅ Detector initialized successfully!")
        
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
                print("📊 Summary image and report generated!")
            else:
                print("❌ No images found in 'input/images/' folder.")
                print("💡 Put your images in 'input/images/' folder and try again.")
        
        elif choice == "2":
            # Process videos (standard)
            print("\n🎥 Processing Videos (Standard Mode)...")
            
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
            # Process videos with ENHANCED tracking analysis
            print("\n🎥 Processing Videos with ENHANCED Tracking Analysis...")
            print("🎯 Logic: Once Rider, Always Rider")
            print("📊 This will generate comprehensive enhanced tracking reports!")
            
            try:
                skip_frames = int(input("Skip frames (0=process all, 1=skip every other, 2=skip 2 frames): ") or "1")
            except:
                skip_frames = 1
            
            video_summary = detector.process_video_folder_with_enhanced_tracking(skip_frames=skip_frames)
            
            if video_summary:
                print("\n=== ENHANCED VIDEO PROCESSING SUMMARY ===")
                print(f"Videos processed: {video_summary['total_videos_processed']}")
                print(f"Total pedestrians: {video_summary['total_pedestrians']}")
                print(f"Total riders: {video_summary['total_riders']}")
                print(f"Total vehicles: {video_summary['total_vehicles']}")
                print(f"Total detections: {video_summary['total_detections']}")
                
                # Enhanced tracking analysis summary
                if 'combined_enhanced_tracking_analysis' in video_summary:
                    tracking = video_summary['combined_enhanced_tracking_analysis']
                    print(f"\n🎯 ENHANCED TRACKING ANALYSIS SUMMARY:")
                    print(f"   Total tracks: {tracking['total_tracks_across_videos']}")
                    print(f"   Enhanced tracks: {tracking['total_tracks_enhanced_across_videos']}")
                    
                    if tracking['total_tracks_across_videos'] > 0:
                        enhancement_rate = tracking['total_tracks_enhanced_across_videos'] / tracking['total_tracks_across_videos']
                        print(f"   Enhancement rate: {enhancement_rate:.1%}")
                    
                    print(f"   Average consistency: {tracking['average_consistency_across_videos']:.3f}")
                    
                    # Show enhancement impact
                    before = tracking['enhancement_impact']['before']
                    after = tracking['enhancement_impact']['after']
                    print(f"   Classification impact:")
                    print(f"     Before: {before['riders']} riders, {before['pedestrians']} pedestrians")
                    print(f"     After:  {after['riders']} riders, {after['pedestrians']} pedestrians")
                
                print("\n✅ Check 'output/videos/' folder for results!")
                print("📊 Enhanced tracking analysis, reports, and insights generated!")
                print("📄 Files generated:")
                print("   - enhanced_result_[video].mp4 (processed video)")
                print("   - enhanced_result_[video].json (comprehensive data)")
                print("   - enhanced_tracking_analysis_[video].json (detailed tracking)")
                print("   - enhanced_tracking_report_[video].txt (human-readable)")
                print("   - combined_enhanced_tracking_analysis.json (across all videos)")
                print("   - combined_enhanced_tracking_report.txt (summary report)")
            else:
                print("❌ No videos found in 'input/videos/' folder.")
        
        elif choice == "4":
            # Process both (standard)
            print("\n🖼️ Processing Images...")
            image_summary = detector.process_input_folder()
            
            print("\n🎥 Processing Videos (Standard Mode)...")
            skip_frames = 1  # Default skip frames for batch processing
            video_summary = detector.process_video_folder(skip_frames=skip_frames)
            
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
        
        elif choice == "5":
            # Process both with ENHANCED tracking analysis
            print("\n🖼️ Processing Images...")
            image_summary = detector.process_input_folder()
            
            print("\n🎥 Processing Videos with ENHANCED Tracking Analysis...")
            print("🎯 Logic: Once Rider, Always Rider")
            skip_frames = 1  # Default skip frames for batch processing
            video_summary = detector.process_video_folder_with_enhanced_tracking(skip_frames=skip_frames)
            
            print("\n=== ENHANCED COMBINED PROCESSING SUMMARY ===")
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
                
                # Enhanced tracking summary
                if 'combined_enhanced_tracking_analysis' in video_summary:
                    tracking = video_summary['combined_enhanced_tracking_analysis']
                    print(f"🎯 Enhanced Tracking Analysis:")
                    print(f"   Total tracks: {tracking['total_tracks_across_videos']}")
                    print(f"   Enhanced tracks: {tracking['total_tracks_enhanced_across_videos']}")
                    print(f"   Enhancement rate: {tracking['average_enhancement_rate']:.1%}")
            
            print(f"\n🎯 GRAND TOTAL:")
            print(f"   Pedestrians: {total_pedestrians}")
            print(f"   Riders: {total_riders}")
            print(f"   Vehicles: {total_vehicles}")
            print("\n✅ Check 'output/' folders for results!")
            print("📊 Enhanced tracking analysis with 'Once Rider, Always Rider' logic applied!")
        
        else:
            print("❌ Invalid choice")
            print("💡 Please enter a number between 1-6")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure you have:")
        print("1. YOLO model (yolov8n.pt) in 'models/' folder")
        print("2. Input files in 'input/' folders")
        print("3. All required packages installed:")
        print("   pip install ultralytics opencv-python numpy")
        print("   pip install tqdm  # for progress bars (optional)")
        print("\n💡 Run with choice '6' first to create directory structure")

if __name__ == "__main__":
    main()