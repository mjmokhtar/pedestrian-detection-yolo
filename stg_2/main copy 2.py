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

class TrackStabilizer:
    """
    Stabilize track IDs untuk mengatasi inconsistency
    """
    
    def __init__(self, iou_threshold=0.3, max_missing_frames=5):
        self.track_memory = {}  # Store track history
        self.stable_id_counter = 1
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames
        self.current_frame = 0
        
    def update_frame(self, frame_number):
        """Update current frame number"""
        self.current_frame = frame_number
        
    def stabilize_tracks(self, detections):
        """
        Main method untuk stabilize track IDs
        """
        stable_detections = []
        
        # Group person+motorcycle yang kemungkinan sama
        groups = self.group_related_detections(detections)
        
        for detection in detections:
            # Get basic info
            track_id = detection.get('track_id')
            bbox = detection['bbox']
            obj_class = detection['class']
            
            # Find stable ID
            stable_id = self.find_or_create_stable_id(detection, groups)
            
            # Update detection dengan stable info
            detection['stable_track_id'] = stable_id
            detection['original_track_id'] = track_id
            detection['track_stability'] = self.calculate_stability(stable_id)
            
            stable_detections.append(detection)
        
        # Cleanup old tracks
        self.cleanup_old_tracks()
        
        return stable_detections
    
    def group_related_detections(self, detections):
        """
        Group person dan motorcycle yang kemungkinan sama
        """
        groups = []
        persons = [d for d in detections if d['class'] == 'person']
        motorcycles = [d for d in detections if d['class'] == 'motorcycle']
        
        for person in persons:
            for motorcycle in motorcycles:
                # Calculate relationship strength
                relationship_score = self.calculate_relationship_score(person, motorcycle)
                
                if relationship_score > 0.5:  # Threshold untuk relationship
                    group = {
                        'person': person,
                        'motorcycle': motorcycle,
                        'score': relationship_score,
                        'group_type': 'rider_vehicle'
                    }
                    groups.append(group)
        
        return groups
    
    def calculate_relationship_score(self, person, motorcycle):
        """
        Calculate likelihood bahwa person dan motorcycle adalah sama
        """
        # Spatial proximity
        person_center = utils.get_bbox_center(person['bbox'])
        motorcycle_center = utils.get_bbox_center(motorcycle['bbox'])
        distance = utils.calculate_distance(person_center, motorcycle_center)
        
        # IoU overlap
        iou = utils.calculate_iou(person['bbox'], motorcycle['bbox'])
        
        # Size relationship (person should be smaller than motorcycle)
        person_area = utils.get_bbox_area(person['bbox'])
        motorcycle_area = utils.get_bbox_area(motorcycle['bbox'])
        size_ratio = person_area / max(motorcycle_area, 1)
        
        # Track ID similarity (if both have track IDs)
        track_similarity = 0
        if person.get('track_id') and motorcycle.get('track_id'):
            # Check if track IDs are sequential or related
            pid = person.get('track_id')
            mid = motorcycle.get('track_id')
            if abs(pid - mid) <= 2:  # Sequential or close IDs
                track_similarity = 0.3
        
        # Combine scores
        spatial_score = max(0, 1 - distance / 100)  # Closer = higher score
        overlap_score = iou * 2  # IoU weight
        size_score = min(size_ratio, 0.8) if size_ratio < 1 else 0  # Person should be smaller
        
        total_score = (spatial_score * 0.4 + 
                      overlap_score * 0.4 + 
                      size_score * 0.1 + 
                      track_similarity * 0.1)
        
        return min(total_score, 1.0)
    
    def find_or_create_stable_id(self, detection, groups):
        """
        Find existing stable ID atau create new one
        """
        bbox = detection['bbox']
        obj_class = detection['class']
        track_id = detection.get('track_id')
        
        # First, check if this detection is part of a group
        for group in groups:
            if (detection == group['person'] or detection == group['motorcycle']):
                # Use group-based stable ID
                return self.get_group_stable_id(group)
        
        # Find best matching existing track
        best_match = None
        best_score = 0
        
        for stable_id, track_info in self.track_memory.items():
            if track_info['last_frame'] < self.current_frame - self.max_missing_frames:
                continue  # Skip old tracks
            
            # Calculate match score
            match_score = self.calculate_match_score(detection, track_info)
            
            if match_score > best_score and match_score > 0.5:  # Threshold
                best_score = match_score
                best_match = stable_id
        
        if best_match:
            # Update existing track
            self.update_track_memory(best_match, detection)
            return best_match
        else:
            # Create new stable ID
            new_stable_id = self.create_new_stable_id(detection)
            return new_stable_id
    
    def get_group_stable_id(self, group):
        """
        Get atau create stable ID untuk group
        """
        person = group['person']
        motorcycle = group['motorcycle']
        
        # Create group signature
        group_key = f"group_{person.get('track_id', 'X')}_{motorcycle.get('track_id', 'X')}"
        
        # Check if group already has stable ID
        for stable_id, track_info in self.track_memory.items():
            if track_info.get('group_key') == group_key:
                # Update group
                self.update_group_memory(stable_id, group)
                return stable_id
        
        # Create new group stable ID
        stable_id = self.create_new_stable_id(person, is_group=True)
        self.track_memory[stable_id]['group_key'] = group_key
        self.track_memory[stable_id]['group_info'] = group
        
        return stable_id
    
    def calculate_match_score(self, detection, track_info):
        """
        Calculate match score antara detection dan existing track
        """
        bbox = detection['bbox']
        obj_class = detection['class']
        
        # Spatial similarity
        if 'last_bbox' in track_info:
            iou = utils.calculate_iou(bbox, track_info['last_bbox'])
            spatial_score = iou
        else:
            spatial_score = 0
        
        # Class consistency
        class_score = 1.0 if obj_class == track_info['class'] else 0.0
        
        # Track ID consistency (if available)
        track_score = 0
        if detection.get('track_id') and 'track_ids' in track_info:
            if detection['track_id'] in track_info['track_ids']:
                track_score = 0.5
        
        # Temporal consistency
        frame_gap = self.current_frame - track_info['last_frame']
        temporal_score = max(0, 1 - frame_gap / self.max_missing_frames)
        
        # Combine scores
        total_score = (spatial_score * 0.5 + 
                      class_score * 0.3 + 
                      track_score * 0.1 + 
                      temporal_score * 0.1)
        
        return total_score
    
    def update_track_memory(self, stable_id, detection):
        """
        Update track memory dengan detection baru
        """
        track_info = self.track_memory[stable_id]
        
        # Update basic info
        track_info['last_bbox'] = detection['bbox']
        track_info['last_frame'] = self.current_frame
        track_info['detection_count'] += 1
        
        # Track ID history
        if 'track_ids' not in track_info:
            track_info['track_ids'] = set()
        
        if detection.get('track_id'):
            track_info['track_ids'].add(detection['track_id'])
    
    def update_group_memory(self, stable_id, group):
        """
        Update group memory dengan group baru
        """
        track_info = self.track_memory[stable_id]
        track_info['last_frame'] = self.current_frame
        track_info['detection_count'] += 1
        track_info['group_info'] = group
    
    def create_new_stable_id(self, detection, is_group=False):
        """
        Create new stable ID
        """
        stable_id = f"ST_{self.stable_id_counter}"
        self.stable_id_counter += 1
        
        # Initialize track memory
        self.track_memory[stable_id] = {
            'class': detection['class'],
            'first_frame': self.current_frame,
            'last_frame': self.current_frame,
            'last_bbox': detection['bbox'],
            'detection_count': 1,
            'track_ids': {detection.get('track_id')} if detection.get('track_id') else set(),
            'is_group': is_group,
            'stability_score': 1.0
        }
        
        return stable_id
    
    def calculate_stability(self, stable_id):
        """
        Calculate stability score untuk track
        """
        if stable_id not in self.track_memory:
            return 0.0
        
        track_info = self.track_memory[stable_id]
        
        # Factors affecting stability:
        # 1. Detection consistency (how many frames detected)
        frame_span = track_info['last_frame'] - track_info['first_frame'] + 1
        detection_ratio = track_info['detection_count'] / max(frame_span, 1)
        
        # 2. Track ID consistency (fewer different track IDs = more stable)
        track_id_consistency = 1.0 / max(len(track_info.get('track_ids', {1})), 1)
        
        # 3. Recent activity
        recency = max(0, 1 - (self.current_frame - track_info['last_frame']) / self.max_missing_frames)
        
        stability = (detection_ratio * 0.5 + 
                    track_id_consistency * 0.3 + 
                    recency * 0.2)
        
        return min(stability, 1.0)
    
    def cleanup_old_tracks(self):
        """
        Remove tracks yang sudah tidak terdeteksi lama
        """
        old_tracks = []
        
        for stable_id, track_info in self.track_memory.items():
            if self.current_frame - track_info['last_frame'] > self.max_missing_frames:
                old_tracks.append(stable_id)
        
        for stable_id in old_tracks:
            del self.track_memory[stable_id]
    
    def get_track_summary(self):
        """
        Get summary dari semua tracks
        """
        summary = {
            'total_stable_tracks': len(self.track_memory),
            'active_tracks': len([t for t in self.track_memory.values() 
                                if self.current_frame - t['last_frame'] <= 2]),
            'track_details': {}
        }
        
        for stable_id, track_info in self.track_memory.items():
            summary['track_details'][stable_id] = {
                'class': track_info['class'],
                'frames_detected': track_info['detection_count'],
                'frame_span': track_info['last_frame'] - track_info['first_frame'] + 1,
                'stability_score': self.calculate_stability(stable_id),
                'track_ids_used': list(track_info.get('track_ids', [])),
                'is_group': track_info.get('is_group', False)
            }
        
        return summary

# UPDATED PedestrianRiderDetector class methods:

class PedestrianRiderDetector:
    def __init__(self, model_path=None):
        """
        Initialize detector dengan YOLO model, Config, dan TrackStabilizer
        """
        # ... existing initialization code ...
        
        # BARU: Initialize track stabilizer
        self.track_stabilizer = TrackStabilizer(
            iou_threshold=0.3, 
            max_missing_frames=5
        )
        
        # ... rest of existing initialization ...
    
    def detect_objects(self, image):
        """
        UPDATED: Deteksi objek dengan TRACKING support dan stabilization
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
    
    def process_frame(self, frame, frame_number=0):
        """
        UPDATED: Process single video frame dengan track stabilization
        """
        try:
            # Update track stabilizer frame number
            self.track_stabilizer.update_frame(frame_number)
            
            # Store current frame untuk context analysis
            self.current_image = frame
            
            # Detect objects
            all_detections = self.detect_objects(frame)
            
            # BARU: Apply track stabilization
            all_detections = self.track_stabilizer.stabilize_tracks(all_detections)
            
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
            
            # Get track stabilization summary
            track_summary = self.track_stabilizer.get_track_summary()
            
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
                'motorcycles_count': len([d for d in all_detections if d.get('class') == 'motorcycle']),
                # TRACKING INFO
                'tracking_summary': track_summary,
                'stable_tracks_count': track_summary['total_stable_tracks'],
                'active_tracks_count': track_summary['active_tracks']
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing frame {frame_number}: {e}")
            return None
    
    def draw_results_with_stabilized_tracking(self, image, result):
        """
        UPDATED: Gambar hasil deteksi dengan STABLE TRACK_ID support
        """
        output_image = image.copy()
        
        # Draw vehicle detections dengan STABLE TRACK_ID info
        for vehicle in result['vehicle_detections']:
            bbox = vehicle['bbox']
            track_id = vehicle.get('track_id', 'N/A')
            stable_id = vehicle.get('stable_track_id', 'N/A')
            stability = vehicle.get('track_stability', 0.0)
            
            # Enhanced label dengan stable_id dan original track_id
            base_label = f"{vehicle['class']}: {vehicle['confidence']:.2f}"
            
            if stable_id != 'N/A':
                if track_id != 'N/A':
                    # Show both stable and original IDs
                    label = f"{stable_id} ({track_id}) {base_label}"
                else:
                    label = f"{stable_id} {base_label}"
                
                # Add stability indicator
                if stability > 0.8:
                    label += " ★"  # High stability
                elif stability > 0.6:
                    label += " ◆"  # Medium stability
                else:
                    label += " ◇"  # Low stability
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
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw classified persons dengan STABLE TRACK_ID info
        for person_data in result['classified_persons']:
            person = person_data['detection']
            classification = person_data['classification']
            
            bbox = person['bbox']
            track_id = person.get('track_id', 'N/A')
            stable_id = person.get('stable_track_id', 'N/A')
            stability = person.get('track_stability', 0.0)
            class_name = classification['classification']
            confidence = classification['confidence']
            
            # Pilih warna berdasarkan klasifikasi
            color = self.colors[class_name]
            
            # Draw bounding box
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
            
            # Enhanced label dengan stable track_id
            if stable_id != 'N/A':
                if track_id != 'N/A':
                    main_label = f"{stable_id} ({track_id}) {class_name.upper()}: {confidence:.2f}"
                else:
                    main_label = f"{stable_id} {class_name.upper()}: {confidence:.2f}"
                
                # Add stability indicator
                if stability > 0.8:
                    main_label += " ★"
                elif stability > 0.6:
                    main_label += " ◆"
                else:
                    main_label += " ◇"
            else:
                main_label = f"{class_name.upper()}: {confidence:.2f}"
            
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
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
        tracking_summary = result.get('tracking_summary', {})
        
        summary_text = [
            f"STABLE TRACKING v4.0",
            f"Total: {result['total_detections']} objects",
            f"Stable Tracks: {tracking_summary.get('total_stable_tracks', 0)}",
            f"Active: {tracking_summary.get('active_tracks', 0)}",
            f"Pedestrians: {result['pedestrians']}",
            f"Riders: {result['riders']}",
            f"Vehicles: {result['vehicles']} (M:{len(motorcycles)})",
            f"Legend: ★High ◆Med ◇Low stability"
        ]
        
        # Calculate width properly
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        font_thickness = 1
        
        max_width = 0
        for text in summary_text:
            (w, h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            max_width = max(max_width, w)
        
        box_width = max_width + 20  # 20px padding
        box_height = len(summary_text) * 16 + 15  # 16px per line + padding
        
        # Draw box
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (10 + box_width, 10 + box_height), (255, 255, 255), 2)
        
        # Draw text
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (20, 26 + i*16), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)
        
        return output_image
    
    def draw_video_results(self, frame, result, show_frame_info=True):
        """
        UPDATED: Draw results dengan STABLE TRACKING support
        """
        output_frame = self.draw_results_with_stabilized_tracking(frame, result)
        
        if show_frame_info and 'frame_number' in result:
            # Position frame info di bawah summary box
            frame_text = f"Frame: {result['frame_number']}"
            
            # Background untuk frame info
            text_size = cv2.getTextSize(frame_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = output_frame.shape[1] - text_size[0] - 15
            text_y = 70  # Di bawah summary area
            
            # Background hitam untuk readability
            cv2.rectangle(output_frame, 
                        (text_x - 5, text_y - 20), 
                        (text_x + text_size[0] + 5, text_y + 5), 
                        (0, 0, 0), -1)
            
            # Draw frame text
            cv2.putText(output_frame, frame_text, (text_x, text_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return output_frame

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
        
    def process_video_with_stabilized_tracking(self, video_path, output_path=None, skip_frames=1, show_progress=True):
        """
        ENHANCED: Process video dengan stable tracking support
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
                    progress_bar = tqdm(total=total_frames, desc="Processing with stable tracking")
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
                
                # Process frame dengan stabilized tracking
                result = self.process_frame(frame, frame_count)
                
                if result is not None:
                    # Draw results with stabilized tracking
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
                        tracking_summary = result.get('tracking_summary', {})
                        progress_bar.set_postfix({
                            'Processed': processed_count,
                            'Pedestrians': result['pedestrians'],
                            'Riders': result['riders'],
                            'Stable Tracks': tracking_summary.get('total_stable_tracks', 0),
                            'Active': tracking_summary.get('active_tracks', 0)
                        })
            
            # Cleanup
            cap.release()
            if out is not None:
                out.release()
            
            if show_progress and progress_bar:
                progress_bar.close()
            
            # ENHANCED: Analyze tracking performance
            tracking_performance = utils.analyze_track_performance({'frame_results': frame_results})
            
            # Create comprehensive video summary dengan tracking analysis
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
                'tracking_performance': tracking_performance,  # NEW: comprehensive tracking analysis
                'frame_results': frame_results
            }
            
            self.logger.info(f"Video processing complete: {processed_count} frames processed")
            self.logger.info(f"Total: {video_summary['summary']['total_pedestrians']} pedestrians, {video_summary['summary']['total_riders']} riders")
            self.logger.info(f"Tracking: {tracking_performance.get('total_stable_tracks', 0)} stable tracks, {tracking_performance.get('avg_track_stability', 0):.2f} avg stability")
            
            return video_summary
            
        except Exception as e:
            self.logger.error(f"Error processing video {video_path}: {e}")
            return None

    def process_video_folder_with_tracking(self, input_folder='input/videos', output_folder='output/videos', skip_frames=1):
        """
        ENHANCED: Process semua video dengan comprehensive tracking analysis
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Pastikan folder ada
        input_path.mkdir(parents=True, exist_ok=True)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Get video files
        video_files = utils.get_unique_video_files(input_folder)
        
        if not video_files:
            self.logger.warning(f"No videos found in {input_folder}")
            print(f"❌ No video files found in '{input_folder}'")
            return None
        
        print(f"📹 Found {len(video_files)} video(s) to process with stable tracking:")
        for i, vf in enumerate(video_files, 1):
            print(f"   {i}. {vf.name}")
        print()
        
        # Process setiap video
        video_summaries = []
        
        for i, video_file in enumerate(video_files, 1):
            print(f"🎬 Processing video {i}/{len(video_files)}: {video_file.name}")
            
            # Output paths
            output_video_name = f"tracked_{video_file.stem}.mp4"
            output_video_path = output_path / output_video_name
            
            # AUTO OVERWRITE
            if output_video_path.exists():
                print(f"⚠️  Output exists, overwriting: {output_video_name}")
            
            # Process video dengan stabilized tracking
            video_summary = self.process_video_with_stabilized_tracking(
                str(video_file), 
                str(output_video_path),
                skip_frames=skip_frames
            )
            
            if video_summary is not None:
                # Save comprehensive JSON summary
                json_filename = f"tracked_{video_file.stem}.json"
                json_file_path = output_path / json_filename
                utils.save_json_result_with_tracking(video_summary, str(json_file_path))
                
                # ENHANCED: Generate tracking analysis files
                base_name = f"tracked_{video_file.stem}"
                
                # Tracking summary image
                tracking_img_path = output_path / f"{base_name}_tracking_summary.png"
                utils.create_tracking_summary_image([video_summary], str(tracking_img_path))
                
                # Tracking report
                report_path = output_path / f"{base_name}_tracking_report.txt"
                utils.create_tracking_report(video_summary['tracking_performance'], str(report_path))
                
                # Track timeline visualization
                timeline_path = output_path / f"{base_name}_timeline.png"
                utils.visualize_track_timeline(video_summary, str(timeline_path))
                
                # Export tracking data to CSV
                csv_path = output_path / f"{base_name}_tracking_data.csv"
                utils.export_tracking_data_csv(video_summary, str(csv_path))
                
                video_summaries.append(video_summary['summary'])
                tracking_perf = video_summary['tracking_performance']
                
                print(f"✅ Completed: {video_file.name} -> {output_video_name}")
                print(f"   📊 Detection: {video_summary['summary']['total_pedestrians']} pedestrians, {video_summary['summary']['total_riders']} riders")
                print(f"   🎯 Tracking: {tracking_perf.get('total_stable_tracks', 0)} stable tracks, stability: {tracking_perf.get('avg_track_stability', 0):.2f}")
                print(f"   📈 Files: video, JSON, summary image, report, timeline, CSV")
                print()
            
            else:
                print(f"❌ Failed to process: {video_file.name}")
                print()
        
        # Save overall summary dengan tracking analysis
        if video_summaries:
            # Collect overall tracking statistics
            all_tracking_performances = []
            total_stable_tracks = 0
            total_id_switches = 0
            all_stabilities = []
            
            # Re-read the video summaries to get tracking performance
            for video_file in video_files:
                json_filename = f"tracked_{video_file.stem}.json"
                json_file_path = output_path / json_filename
                
                if json_file_path.exists():
                    video_data = utils.load_json_result(str(json_file_path))
                    if video_data and 'tracking_performance' in video_data:
                        tracking_perf = video_data['tracking_performance']
                        all_tracking_performances.append(tracking_perf)
                        
                        total_stable_tracks += tracking_perf.get('total_stable_tracks', 0)
                        total_id_switches += tracking_perf.get('id_switches', 0)
                        
                        if tracking_perf.get('avg_track_stability'):
                            all_stabilities.append(tracking_perf['avg_track_stability'])
            
            # Calculate overall metrics
            overall_avg_stability = sum(all_stabilities) / len(all_stabilities) if all_stabilities else 0
            
            overall_summary = {
                'timestamp': datetime.now().isoformat(),
                'total_videos_processed': len(video_summaries),
                'total_pedestrians': sum([v['total_pedestrians'] for v in video_summaries]),
                'total_riders': sum([v['total_riders'] for v in video_summaries]),
                'total_vehicles': sum([v['total_vehicles'] for v in video_summaries]),
                'total_detections': sum([v['total_detections'] for v in video_summaries]),
                # ENHANCED: Overall tracking statistics
                'tracking_summary': {
                    'total_stable_tracks_across_videos': total_stable_tracks,
                    'total_id_switches': total_id_switches,
                    'overall_avg_stability': overall_avg_stability,
                    'tracking_quality': 'High' if overall_avg_stability > 0.8 else 'Medium' if overall_avg_stability > 0.6 else 'Low',
                    'individual_performances': all_tracking_performances
                },
                'video_summaries': video_summaries
            }
            
            # Save overall summary
            summary_file = output_path / 'video_processing_tracking_summary.json'
            utils.save_json_result_with_tracking(overall_summary, str(summary_file))
            
            # Create overall tracking analysis
            overall_tracking_img = output_path / 'overall_tracking_analysis.png'
            utils.create_tracking_summary_image([overall_summary], str(overall_tracking_img))
            
            # Overall tracking report
            overall_report = output_path / 'overall_tracking_report.txt'
            utils.create_tracking_report(overall_summary['tracking_summary'], str(overall_report))
            
            print(f"📋 Video processing with tracking complete!")
            print(f"📁 Summary saved to: {summary_file}")
            print(f"🎯 Overall Results:")
            print(f"   Detection: {overall_summary['total_pedestrians']} pedestrians, {overall_summary['total_riders']} riders")
            print(f"   Tracking: {total_stable_tracks} stable tracks, {overall_avg_stability:.2f} avg stability")
            print(f"   Quality: {overall_summary['tracking_summary']['tracking_quality']}")
            print(f"   ID Switches: {total_id_switches}")
            print()
            print(f"📊 Generated files per video:")
            print(f"   - tracked_[name].mp4 (video with stable tracking)")
            print(f"   - tracked_[name].json (detailed results)")
            print(f"   - tracked_[name]_tracking_summary.png (tracking metrics)")
            print(f"   - tracked_[name]_tracking_report.txt (detailed report)")
            print(f"   - tracked_[name]_timeline.png (track timeline)")
            print(f"   - tracked_[name]_tracking_data.csv (raw tracking data)")
            
            return overall_summary
        
        else:
            print("⚠️  No videos were processed successfully")
            return None

def main():
    """
    UPDATED: Main function dengan tracking support
    """
    print("=== Pedestrian vs Rider Detector v4.0 with Stable Tracking ===")
    print("Enhanced with track stabilization to handle ID switching")
    print("Supports: Images (.jpg, .png, .bmp) & Videos (.mp4, .avi, .mov)")
    print("🎯 NEW: Stable track IDs prevent ID switching issues")
    print()
    
    # Menu selection
    print("Select processing mode:")
    print("1. Process Images (input/images/ -> output/images/)")
    print("2. Process Videos with Stable Tracking (input/videos/ -> output/videos/)")
    print("3. Process Both")
    print("4. Create Directory Structure")
    print("5. Debug Video Files")
    
    try:
        choice = input("Enter choice (1-5): ").strip()
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return
    
    try:
        if choice == "4":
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
        
        elif choice == "5":
            # Debug video files
            utils.debug_video_folder('input/videos')
            return
        
        # Initialize detector
        print("🔄 Initializing detector with tracking...")
        detector = PedestrianRiderDetector()
        print("✅ Detector with stable tracking initialized!")
        
        if choice == "1":
            # Process images only (no tracking needed for images)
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
            # Process videos with stable tracking
            print("\n🎥 Processing Videos with Stable Tracking...")
            
            # Get skip frames setting
            try:
                skip_frames = int(input("Skip frames (0=process all, 1=skip every other, 2=skip 2 frames): ") or "1")
            except:
                skip_frames = 1
            
            print(f"🎯 Using stable tracking to prevent ID switching...")
            video_summary = detector.process_video_folder_with_tracking(skip_frames=skip_frames)
            
            if video_summary:
                tracking_summary = video_summary['tracking_summary']
                print("\n=== VIDEO PROCESSING WITH TRACKING SUMMARY ===")
                print(f"Videos processed: {video_summary['total_videos_processed']}")
                print(f"Total pedestrians: {video_summary['total_pedestrians']}")
                print(f"Total riders: {video_summary['total_riders']}")
                print(f"Total vehicles: {video_summary['total_vehicles']}")
                print(f"🎯 TRACKING PERFORMANCE:")
                print(f"   Stable tracks: {tracking_summary['total_stable_tracks_across_videos']}")
                print(f"   Avg stability: {tracking_summary['overall_avg_stability']:.2f}")
                print(f"   Quality: {tracking_summary['tracking_quality']}")
                print(f"   ID switches: {tracking_summary['total_id_switches']}")
                print("\n✅ Check 'output/videos/' folder for comprehensive results!")
            else:
                print("❌ No videos found in 'input/videos/' folder.")
        
        elif choice == "3":
            # Process both
            print("\n🖼️ Processing Images...")
            image_summary = detector.process_input_folder()
            
            print("\n🎥 Processing Videos with Stable Tracking...")
            skip_frames = 1  # Default for batch processing
            video_summary = detector.process_video_folder_with_tracking(skip_frames=skip_frames)
            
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
                tracking_summary = video_summary['tracking_summary']
                print(f"🎬 Videos: {video_summary['total_videos_processed']} processed")
                print(f"   🎯 Tracking quality: {tracking_summary['tracking_quality']}")
                print(f"   🎯 Stable tracks: {tracking_summary['total_stable_tracks_across_videos']}")
                total_pedestrians += video_summary['total_pedestrians']
                total_riders += video_summary['total_riders']
                total_vehicles += video_summary['total_vehicles']
            
            print(f"\n🎯 GRAND TOTAL:")
            print(f"   Pedestrians: {total_pedestrians}")
            print(f"   Riders: {total_riders}")
            print(f"   Vehicles: {total_vehicles}")
            print("\n✅ Check 'output/' folders for comprehensive results!")
        
        else:
            print("❌ Invalid choice")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nMake sure you have:")
        print("1. YOLO model (yolov8n.pt) in 'models/' folder")
        print("2. Input files in 'input/' folders")
        print("3. All required packages installed:")
        print("   pip install ultralytics opencv-python numpy")
        print("   pip install tqdm pandas  # for progress bars and CSV export")


if __name__ == "__main__":
    main()