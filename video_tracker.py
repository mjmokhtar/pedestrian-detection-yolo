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
import utils
from collections import defaultdict

class PedestrianRiderTrackerEnhanced:
    def __init__(self, model_path=None):
        """
        Enhanced detector with TRACKING and STABILITY ANALYSIS
        """
        # Setup logging
        self.logger = utils.setup_logger(__name__, 'logs/tracker.log')
        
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
        
        # Target classes
        self.target_classes = self.config.TARGET_CLASSES
        self.colors = self.config.COLORS
        
        # TRACKING STATE
        self.track_history = defaultdict(list)  # Store track history
        self.track_classifications = defaultdict(list)  # Store classifications per track
        self.track_overlaps = defaultdict(list)  # Store overlap history per track
        
        # Setup folders
        utils.setup_folders(['output/images', 'output/videos', 'input/images', 'input/videos', 'logs', 'models'])
        
        # COCO Classes mapping
        self.COCO_CLASSES = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        ]
    
    def track_and_detect(self, frame, frame_number):
        """
        ENHANCED: Track objects dan detect dengan overlap analysis
        """
        try:
            # Use YOLO tracking (persist=True untuk maintain track IDs)
            results = self.model.track(frame, persist=True, verbose=False, 
                                     conf=0.4, iou=0.5, imgsz=640)[0]
            
            # Store tracking results untuk frame ini
            frame_tracks = []
            person_tracks = []
            vehicle_tracks = []
            
            if results.boxes is not None:
                for box in results.boxes:
                    # Extract information
                    class_id = int(box.cls[0])
                    class_name = self.COCO_CLASSES[class_id]
                    track_id = int(box.id[0]) if box.id is not None else None
                    conf = float(box.conf[0])
                    bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                    
                    # Filter target classes
                    if class_id in self.target_classes:
                        track_data = {
                            "frame": frame_number,
                            "class_id": class_id,
                            "class_name": class_name,
                            "track_id": track_id,
                            "confidence": conf,
                            "bbox": [int(x) for x in bbox]
                        }
                        
                        frame_tracks.append(track_data)
                        
                        # Separate persons dan vehicles
                        if class_name == "person":
                            person_tracks.append(track_data)
                        else:
                            vehicle_tracks.append(track_data)
                        
                        # Store dalam track history jika ada track_id
                        if track_id is not None:
                            self.track_history[track_id].append({
                                'frame': frame_number,
                                'bbox': track_data['bbox'],
                                'confidence': conf,
                                'class_name': class_name
                            })
            
            # ANALYZE OVERLAPS untuk setiap person
            for person in person_tracks:
                if person['track_id'] is not None:
                    overlap_info = self.analyze_person_overlap(person, vehicle_tracks)
                    
                    # Store overlap history
                    self.track_overlaps[person['track_id']].append({
                        'frame': frame_number,
                        'has_overlap': overlap_info['has_overlap'],
                        'max_overlap': overlap_info['max_overlap'],
                        'vehicle_type': overlap_info['vehicle_type']
                    })
                    
                    # Classification based on overlap
                    classification = self.classify_based_on_overlap(overlap_info)
                    
                    # Store classification history
                    self.track_classifications[person['track_id']].append({
                        'frame': frame_number,
                        'classification': classification,
                        'overlap_info': overlap_info
                    })
            
            return {
                'frame_number': frame_number,
                'all_tracks': frame_tracks,
                'person_tracks': person_tracks,
                'vehicle_tracks': vehicle_tracks,
                'total_persons': len(person_tracks),
                'total_vehicles': len(vehicle_tracks)
            }
            
        except Exception as e:
            self.logger.error(f"Error in track_and_detect for frame {frame_number}: {e}")
            return None
    
    def analyze_person_overlap(self, person_track, vehicle_tracks):
        """
        ANALYZE overlap antara person dan vehicles
        """
        person_bbox = person_track['bbox']
        max_overlap = 0.0
        overlapping_vehicle = None
        has_significant_overlap = False
        
        for vehicle in vehicle_tracks:
            vehicle_bbox = vehicle['bbox']
            overlap = utils.calculate_iou(person_bbox, vehicle_bbox)
            
            if overlap > max_overlap:
                max_overlap = overlap
                overlapping_vehicle = vehicle
            
            # Significant overlap threshold
            if overlap > 0.05:  # 5% overlap
                has_significant_overlap = True
        
        return {
            'has_overlap': has_significant_overlap,
            'max_overlap': max_overlap,
            'vehicle_type': overlapping_vehicle['class_name'] if overlapping_vehicle else None,
            'vehicle_confidence': overlapping_vehicle['confidence'] if overlapping_vehicle else 0.0
        }
    
    def classify_based_on_overlap(self, overlap_info):
        """
        CLASSIFY person berdasarkan overlap information
        """
        if not overlap_info['has_overlap']:
            return 'pedestrian'
        
        overlap = overlap_info['max_overlap']
        vehicle_type = overlap_info['vehicle_type']
        
        # Scoring based on overlap dan vehicle type
        score = 0.0
        
        if vehicle_type == 'motorcycle':
            if overlap > 0.3:
                score = 1.0  # Definite rider
            elif overlap > 0.2:
                score = 0.8  # Likely rider
            elif overlap > 0.1:
                score = 0.6  # Possible rider
            else:
                score = 0.4  # Slight chance
        
        elif vehicle_type == 'bicycle':
            if overlap > 0.2:
                score = 0.9
            elif overlap > 0.1:
                score = 0.7
            else:
                score = 0.5
        
        elif vehicle_type == 'car':
            if overlap > 0.2:
                score = 0.5
            elif overlap > 0.1:
                score = 0.3
            else:
                score = 0.2
        
        return 'rider' if score > 0.5 else 'pedestrian'
    
    def analyze_track_stability(self, track_id):
        """
        ANALYZE stability dari sebuah track_id
        """
        if track_id not in self.track_classifications or len(self.track_classifications[track_id]) < 3:
            return {
                'track_id': track_id,
                'final_classification': 'insufficient_data',
                'confidence': 'low',
                'is_stable': False,
                'metrics': {
                    'pedestrian_ratio': 0.0,
                    'rider_ratio': 0.0,
                    'no_overlap_ratio': 0.0,
                    'duration_frames': len(self.track_classifications.get(track_id, [])),
                    'duration_score': 0.0
                },
                'frame_range': [0, 0]
            }
        
        classifications = [c['classification'] for c in self.track_classifications[track_id]]
        overlaps = [o['has_overlap'] for o in self.track_overlaps[track_id]]
        
        # Calculate consistency ratios
        pedestrian_ratio = classifications.count('pedestrian') / len(classifications)
        rider_ratio = classifications.count('rider') / len(classifications)
        no_overlap_ratio = overlaps.count(False) / len(overlaps)
        
        # Duration score (longer tracks are more reliable)
        duration_frames = len(classifications)
        duration_score = min(duration_frames / 30, 1.0)  # Normalize to 30 frames
        
        # Stability analysis
        is_stable_pedestrian = (pedestrian_ratio > 0.8 and no_overlap_ratio > 0.7)
        is_stable_rider = (rider_ratio > 0.8)
        is_flickering = (0.3 < pedestrian_ratio < 0.7)  # Neither clearly pedestrian nor rider
        
        # Final classification
        if is_stable_pedestrian:
            final_classification = 'stable_pedestrian'
            confidence = 'high' if pedestrian_ratio > 0.9 else 'medium'
        elif is_stable_rider:
            final_classification = 'stable_rider'
            confidence = 'high' if rider_ratio > 0.9 else 'medium'
        elif is_flickering:
            final_classification = 'flickering_object'
            confidence = 'low'
        else:
            final_classification = 'uncertain'
            confidence = 'low'
        
        return {
            'track_id': track_id,
            'final_classification': final_classification,
            'confidence': confidence,
            'is_stable': final_classification in ['stable_pedestrian', 'stable_rider'],
            'metrics': {
                'pedestrian_ratio': pedestrian_ratio,
                'rider_ratio': rider_ratio,
                'no_overlap_ratio': no_overlap_ratio,
                'duration_frames': duration_frames,
                'duration_score': duration_score
            },
            'frame_range': [
                min([c['frame'] for c in self.track_classifications[track_id]]),
                max([c['frame'] for c in self.track_classifications[track_id]])
            ]
        }
    
    def create_video_stability_analysis(self, video_path, total_frames):
        """
        CREATE comprehensive stability analysis untuk seluruh video
        """
        # Analyze all tracks
        track_analyses = {}
        for track_id in self.track_classifications.keys():
            analysis = self.analyze_track_stability(track_id)
            track_analyses[f"track_{track_id}"] = analysis
        
        # Count stable pedestrians (yang benar-benar tidak overlap)
        stable_pedestrians = 0
        stable_riders = 0
        flickering_objects = 0
        uncertain_objects = 0
        
        for track_data in track_analyses.values():
            classification = track_data.get('final_classification', 'uncertain')
            if classification == 'stable_pedestrian':
                stable_pedestrians += 1
            elif classification == 'stable_rider':
                stable_riders += 1
            elif classification == 'flickering_object':
                flickering_objects += 1
            else:
                uncertain_objects += 1
        
        # Create comprehensive JSON
        video_analysis = {
            'video_path': video_path,
            'analysis_timestamp': datetime.now().isoformat(),
            'video_info': {
                'total_frames': total_frames,
                'analysis_type': 'track_based_stability'
            },
            'summary_counts': {
                'stable_pedestrians': stable_pedestrians,
                'stable_riders': stable_riders,
                'flickering_objects': flickering_objects,
                'uncertain_objects': uncertain_objects,
                'total_tracked_persons': len(track_analyses)
            },
            'validation': {
                'has_true_pedestrians': stable_pedestrians > 0,
                'pedestrian_confidence': 'high' if stable_pedestrians > 0 else 'low',
                'analysis_reliable': len(track_analyses) > 0
            },
            'track_details': track_analyses,
            'methodology': {
                'stable_pedestrian_criteria': 'pedestrian_ratio > 0.8 AND no_overlap_ratio > 0.7',
                'stable_rider_criteria': 'rider_ratio > 0.8',
                'flickering_criteria': '0.3 < pedestrian_ratio < 0.7',
                'overlap_threshold': '5% IoU',
                'minimum_frames': 3
            }
        }
        
        return video_analysis
    
    def process_video_with_tracking(self, video_path, output_path=None, save_video=True):
        """
        PROCESS video dengan tracking dan stability analysis
        """
        try:
            # Reset tracking state
            self.track_history.clear()
            self.track_classifications.clear()
            self.track_overlaps.clear()
            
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
            
            self.logger.info(f"Processing video: {video_path}")
            self.logger.info(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
            
            # Setup output video writer
            out = None
            if save_video and output_path:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                self.logger.info(f"Output video: {output_path}")
            
            # Process frames
            frame_number = 0
            all_frame_results = []
            
            # Progress bar
            try:
                from tqdm import tqdm
                progress_bar = tqdm(total=total_frames, desc="Tracking video")
            except ImportError:
                progress_bar = None
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_number += 1
                
                # Track and detect
                frame_result = self.track_and_detect(frame, frame_number)
                
                if frame_result is not None:
                    all_frame_results.append(frame_result)
                    
                    # Draw tracking results jika save video
                    if save_video and out is not None:
                        output_frame = self.draw_tracking_results(frame, frame_result)
                        out.write(output_frame)
                
                # Update progress
                if progress_bar:
                    progress_bar.update(1)
                    progress_bar.set_postfix({
                        'Frame': frame_number,
                        'Persons': frame_result['total_persons'] if frame_result else 0,
                        'Vehicles': frame_result['total_vehicles'] if frame_result else 0
                    })
            
            # Cleanup
            cap.release()
            if out is not None:
                out.release()
            
            if progress_bar:
                progress_bar.close()
            
            # CREATE STABILITY ANALYSIS
            video_analysis = self.create_video_stability_analysis(video_path, total_frames)
            
            # Add frame-by-frame results
            video_analysis['frame_results'] = all_frame_results
            
            self.logger.info(f"Video processing complete!")
            self.logger.info(f"Stable pedestrians: {video_analysis['summary_counts']['stable_pedestrians']}")
            self.logger.info(f"Stable riders: {video_analysis['summary_counts']['stable_riders']}")
            self.logger.info(f"Flickering objects: {video_analysis['summary_counts']['flickering_objects']}")
            
            return video_analysis
            
        except Exception as e:
            self.logger.error(f"Error processing video {video_path}: {e}")
            return None
    
    def draw_tracking_results(self, frame, frame_result):
        """
        DRAW tracking results dengan stability info
        """
        output_frame = frame.copy()
        
        # Draw person tracks dengan stability colors
        for person in frame_result['person_tracks']:
            track_id = person['track_id']
            bbox = person['bbox']
            
            if track_id is not None and track_id in self.track_classifications:
                # Get current stability analysis
                stability = self.analyze_track_stability(track_id)
                classification = stability.get('final_classification', 'uncertain')
                confidence = stability.get('confidence', 'low')
                
                # Color based on stability
                if classification == 'stable_pedestrian':
                    color = (0, 255, 0)  # Green
                    label = f"PEDESTRIAN (ID:{track_id})"
                elif classification == 'stable_rider':
                    color = (0, 0, 255)  # Red
                    label = f"RIDER (ID:{track_id})"
                elif classification == 'flickering_object':
                    color = (0, 255, 255)  # Yellow
                    label = f"FLICKERING (ID:{track_id})"
                else:
                    color = (128, 128, 128)  # Gray
                    label = f"UNCERTAIN (ID:{track_id})"
                
                # Draw bounding box
                cv2.rectangle(output_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
                
                # Draw label
                cv2.putText(output_frame, label, (bbox[0], bbox[1]-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Draw confidence
                conf_text = f"Conf: {confidence}"
                cv2.putText(output_frame, conf_text, (bbox[0], bbox[3]+20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            else:
                # No track ID or insufficient data
                color = (128, 128, 128)  # Gray
                label = f"PERSON (No Track)"
                
                cv2.rectangle(output_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                cv2.putText(output_frame, label, (bbox[0], bbox[1]-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw vehicle tracks
        for vehicle in frame_result['vehicle_tracks']:
            bbox = vehicle['bbox']
            track_id = vehicle['track_id']
            
            color = (255, 255, 255)  # White for vehicles
            label = f"{vehicle['class_name'].upper()}"
            if track_id is not None:
                label += f" (ID:{track_id})"
            
            cv2.rectangle(output_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            cv2.putText(output_frame, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw summary
        summary_text = [
            f"TRACKING ANALYSIS - Frame {frame_result['frame_number']}",
            f"Persons: {frame_result['total_persons']} | Vehicles: {frame_result['total_vehicles']}",
            f"Active Tracks: {len(self.track_classifications)}",
            f"Legend: GREEN=Pedestrian, RED=Rider, YELLOW=Flickering"
        ]
        
        # Draw summary box
        for i, text in enumerate(summary_text):
            cv2.putText(output_frame, text, (10, 30 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return output_frame
    
    def save_analysis_json(self, analysis, output_path):
        """
        SAVE analysis ke JSON file
        """
        try:
            with open(output_path, 'w') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"Analysis saved to: {output_path}")
            
            # Print summary
            print(f"\n🎯 VIDEO ANALYSIS SUMMARY:")
            print(f"📊 Stable Pedestrians: {analysis['summary_counts']['stable_pedestrians']}")
            print(f"🏍️  Stable Riders: {analysis['summary_counts']['stable_riders']}")
            print(f"⚡ Flickering Objects: {analysis['summary_counts']['flickering_objects']}")
            print(f"❓ Uncertain Objects: {analysis['summary_counts']['uncertain_objects']}")
            print(f"✅ Has True Pedestrians: {analysis['validation']['has_true_pedestrians']}")
            print(f"📁 JSON saved to: {output_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save analysis: {e}")


def main():
    """
    MAIN function untuk tracking-based analysis
    """
    print("=== Enhanced Pedestrian Rider Tracker with Stability Analysis ===")
    print("🎯 Solves flickering classification problems using track consistency")
    print("📊 Identifies stable pedestrians vs flickering objects")
    print()
    
    # Initialize tracker
    print("🔄 Initializing enhanced tracker...")
    try:
        tracker = PedestrianRiderTrackerEnhanced()
        print("✅ Tracker initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize tracker: {e}")
        return
    
    # Video path (adjust as needed)
    video_path = "input/videos/02_64_6404_00_0605096c000000250104250611094355.mp4"
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        print("💡 Please put your video in the input/videos/ folder")
        return
    
    # Output paths
    output_video_path = "output/videos/tracked_result.mp4"
    output_json_path = "output/videos/stability_analysis.json"
    
    # Create output directory
    os.makedirs("output/videos", exist_ok=True)
    
    print(f"🎬 Processing video: {os.path.basename(video_path)}")
    
    # Process video with tracking
    analysis = tracker.process_video_with_tracking(
        video_path=video_path,
        output_path=output_video_path,
        save_video=True
    )
    
    if analysis is not None:
        # Save analysis JSON
        tracker.save_analysis_json(analysis, output_json_path)
        
        print(f"\n🎉 Processing complete!")
        print(f"📽️  Output video: {output_video_path}")
        print(f"📄 Analysis JSON: {output_json_path}")
        
        # Quick validation check
        if analysis['validation']['has_true_pedestrians']:
            print(f"✅ TRUE PEDESTRIANS DETECTED!")
            print(f"🚶 Found {analysis['summary_counts']['stable_pedestrians']} stable pedestrian(s)")
        else:
            print(f"⚠️  No stable pedestrians detected")
            print(f"🔄 All persons appear to be riders or flickering objects")
    
    else:
        print(f"❌ Failed to process video")


if __name__ == "__main__":
    main()