import cv2
import numpy as np
from ultralytics import YOLO
import math
import os
from pathlib import Path
import json
from datetime import datetime
import logging

class PedestrianRiderDetector:
    def __init__(self, model_path='models/yolov8s.pt'):
        """
        Initialize detector dengan YOLO model
        """
        # Setup logging
        self.setup_logging()
        
        # Load YOLO model
        try:
            self.model = YOLO(model_path)
            self.logger.info(f"Model loaded successfully: {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
        
        # Target classes yang akan dideteksi
        self.target_classes = {
            0: 'person',
            1: 'bicycle', 
            2: 'car',
            3: 'motorcycle'
        }
        
        # Warna untuk visualisasi
        self.colors = {
            'pedestrian': (0, 255, 0),    # Hijau untuk pejalan kaki
            'rider': (0, 0, 255),         # Merah untuk pengendara
            'vehicle': (128, 128, 128),   # Abu-abu untuk kendaraan lain
            'person': (255, 255, 0)       # Kuning untuk person yang belum diklasifikasi
        }
        
        # Buat folder output jika belum ada
        self.create_output_folders()
    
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
        Deteksi objek menggunakan YOLO
        Returns: list of detections
        """
        try:
            results = self.model(image, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box information
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        
                        # Filter hanya class yang kita inginkan dengan confidence > 0.5
                        if cls in self.target_classes and conf > 0.5:
                            detections.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': float(conf),
                                'class': self.target_classes[cls],
                                'class_id': cls
                            })
            
            return detections
            
        except Exception as e:
            self.logger.error(f"Detection failed: {e}")
            return []
    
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
    
    def find_nearby_vehicles(self, person_bbox, all_detections, max_distance=150):
        """
        Cari kendaraan di dekat person - IMPROVED untuk detect rider lebih baik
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
                
                # IMPROVED: Extended range untuk motorcycle (bisa ada passenger)
                if detection['class'] == 'motorcycle':
                    # Untuk motorcycle, terima semua yang reasonable distance
                    # Extended untuk menangkap passenger/driver yang agak jauh
                    if distance < max_distance:
                        nearby_vehicles.append({
                            'detection': detection,
                            'distance': distance,
                            'overlap': overlap
                        })
                elif detection['class'] == 'bicycle':
                    # Bicycle juga bisa ada passenger
                    if distance < max_distance * 0.8:  # Slightly shorter for bicycle
                        nearby_vehicles.append({
                            'detection': detection,
                            'distance': distance,
                            'overlap': overlap
                        })
                else:
                    # Untuk vehicle lain, tetap skip jika terlalu overlap
                    if overlap > 0.3:
                        continue
                    
                    if distance < max_distance * 0.6:  # Shorter for cars
                        nearby_vehicles.append({
                            'detection': detection,
                            'distance': distance,
                            'overlap': overlap
                        })
        
        return sorted(nearby_vehicles, key=lambda x: x['distance'])
    
    def classify_person(self, person_detection, all_detections):
        """
        Klasifikasi apakah person adalah pedestrian atau rider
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
        
        # Cari kendaraan terdekat
        nearby_vehicles = self.find_nearby_vehicles(person_bbox, all_detections)
        
        # Scoring system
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
                
                # IMPROVED SCORING: Lebih agresif dan extended range
                if vehicle_type == 'motorcycle':
                    if distance < 60:  # Very close - definite rider
                        rider_score += 1.0
                    elif distance < 100:  # Close - likely rider
                        rider_score += 0.8
                    elif distance < 150:  # Medium distance - possible rider/passenger
                        rider_score += 0.6
                    
                    # BONUS: Overlap dengan motorcycle = sangat likely rider
                    if overlap > 0.1:  # Ada overlap
                        rider_score += 0.4
                    elif overlap > 0.05:  # Slight overlap
                        rider_score += 0.2
                    
                elif vehicle_type == 'bicycle':
                    if distance < 50:
                        rider_score += 0.9
                    elif distance < 80:
                        rider_score += 0.7
                    elif distance < 120:
                        rider_score += 0.5
                    
                    # BONUS: Overlap dengan bicycle
                    if overlap > 0.1:
                        rider_score += 0.3
                
                elif vehicle_type == 'car':
                    # Car masih konservatif
                    if distance < 30:
                        rider_score += 0.4
                    elif distance < 50:
                        rider_score += 0.2
        
        # Analisis postur (aspect ratio) - IMPROVED
        x1, y1, x2, y2 = person_bbox
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = width / height if height > 0 else 0
        
        # IMPROVED: Lebih sensitif untuk riding posture
        if aspect_ratio > 0.8:  # Very wide = likely sitting
            rider_score += 0.3
        elif aspect_ratio > 0.6:  # Moderately wide
            rider_score += 0.2
        elif aspect_ratio > 0.4:  # Slightly wide
            rider_score += 0.1
        
        # NEW: Traffic context analysis
        # Jika banyak motorcycle di area ini, kemungkinan semua person adalah rider
        motorcycles_nearby = [v for v in nearby_vehicles if v['detection'].get('class') == 'motorcycle']
        total_motorcycles = len([d for d in all_detections if d.get('class') == 'motorcycle'])
        
        if total_motorcycles >= 2:  # Multiple motorcycles = traffic area
            rider_score += 0.2
        
        # NEW: Vertical alignment check untuk motorcycle
        # Person yang sejajar secara vertikal dengan motorcycle kemungkinan rider
        if motorcycles_nearby:
            motorcycle_bbox = motorcycles_nearby[0]['detection']['bbox']
            person_center_y = (y1 + y2) / 2
            motorcycle_center_y = (motorcycle_bbox[1] + motorcycle_bbox[3]) / 2
            
            vertical_diff = abs(person_center_y - motorcycle_center_y)
            if vertical_diff < 50:  # Roughly same height level
                rider_score += 0.2
        
        # BONUS: Person di bagian atas image (biasanya rider lebih tinggi)
        image_height_estimate = max([d['bbox'][3] for d in all_detections if 'bbox' in d], default=480)
        person_vertical_position = (y1 + y2) / 2
        relative_height = person_vertical_position / image_height_estimate
        
        if relative_height < 0.6:  # Person di bagian atas 60% image
            rider_score += 0.1
        
        # ADAPTIVE THRESHOLD berdasarkan context
        threshold = 0.5  # Default
        
        if any(v['detection'].get('class') == 'motorcycle' for v in nearby_vehicles):
            threshold = 0.35  # Much lower threshold untuk motorcycle context
        
        if total_motorcycles >= 2:  # Multiple motorcycles area
            threshold = 0.3  # Even lower in motorcycle-heavy area
        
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
            'motorcycles_in_scene': total_motorcycles,
            'vertical_alignment': abs(person_vertical_position - (motorcycle_bbox[1] + motorcycle_bbox[3])/2) if motorcycles_nearby else None
        }
    
    def process_image(self, image_path):
        """
        Process single image
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                self.logger.error(f"Cannot load image: {image_path}")
                return None
            
            # Detect objects
            all_detections = self.detect_objects(image)
            
            # Separate persons from other objects
            persons = [d for d in all_detections if d['class'] == 'person']
            vehicles = [d for d in all_detections if d['class'] != 'person']
            
            # Classify each person
            classified_persons = []
            for person in persons:
                classification_result = self.classify_person(person, all_detections)
                classified_persons.append({
                    'detection': person,
                    'classification': classification_result
                })
            
            # Create result
            result = {
                'image_path': image_path,
                'total_detections': len(all_detections),
                'persons': len(persons),
                'vehicles': len(vehicles),
                'pedestrians': len([p for p in classified_persons if p['classification']['classification'] == 'pedestrian']),
                'riders': len([p for p in classified_persons if p['classification']['classification'] == 'rider']),
                'classified_persons': classified_persons,
                'vehicle_detections': vehicles
            }
            
            return result, image
            
        except Exception as e:
            self.logger.error(f"Error processing image {image_path}: {e}")
            return None, None
    
    def draw_results(self, image, result):
        """
        Gambar hasil deteksi pada image - IMPROVED untuk show detail info
        """
        output_image = image.copy()
        
        # Draw vehicle detections (abu-abu)
        for vehicle in result['vehicle_detections']:
            bbox = vehicle['bbox']
            label = f"{vehicle['class']}: {vehicle['confidence']:.2f}"
            
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         self.colors['vehicle'], 2)
            cv2.putText(output_image, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['vehicle'], 2)
        
        # Draw classified persons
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
            
            # Label utama dengan lebih banyak info
            main_label = f"{class_name.upper()}: {confidence:.2f}"
            cv2.putText(output_image, main_label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Info tambahan - IMPROVED
            y_offset = bbox[1] + 25
            
            # Distance info
            if classification.get('closest_vehicle_distance'):
                distance = classification['closest_vehicle_distance']
                vehicle_type = classification.get('closest_vehicle_type', 'vehicle')
                overlap = classification.get('overlap_with_vehicle', 0)
                
                info_text = f"{vehicle_type}: {distance:.0f}px"
                if overlap > 0.1:
                    info_text += f" (overlap: {overlap:.2f})"
                
                cv2.putText(output_image, info_text, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_offset += 15
            
            # Aspect ratio info (untuk debugging)
            if 'aspect_ratio' in classification:
                aspect_text = f"AR: {classification['aspect_ratio']:.2f}"
                cv2.putText(output_image, aspect_text, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y_offset += 15
            
            # Threshold used (untuk debugging)
            if 'threshold_used' in classification:
                threshold_text = f"T: {classification['threshold_used']:.2f}"
                cv2.putText(output_image, threshold_text, (bbox[0], y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Enhanced summary di pojok kiri atas
        summary_text = [
            f"ENHANCED DETECTION v2.0",
            f"Total: {result['total_detections']} objects",
            f"Pedestrians: {result['pedestrians']}",
            f"Riders: {result['riders']}",
            f"Vehicles: {result['vehicles']}"
        ]
        
        # Background untuk summary
        cv2.rectangle(output_image, (10, 10), (350, 130), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (350, 130), (255, 255, 255), 2)
        
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (15, 30 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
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
    Main function untuk menjalankan detector
    """
    print("=== Pedestrian vs Rider Detector ===")
    print("Detecting from: input/images/")
    print("Output to: output/images/")
    print()
    
    try:
        # Initialize detector
        detector = PedestrianRiderDetector('models/yolov8n.pt')
        
        # Process input folder
        summary = detector.process_input_folder()
        
        if summary:
            print("\n=== PROCESSING SUMMARY ===")
            print(f"Images processed: {summary['total_images_processed']}")
            print(f"Total pedestrians: {summary['total_pedestrians']}")
            print(f"Total riders: {summary['total_riders']}")
            print(f"Total vehicles: {summary['total_vehicles']}")
            print(f"Total detections: {summary['total_detections']}")
            print("\nCheck 'output/images/' folder for results!")
        else:
            print("No images found in 'input/images/' folder.")
            print("Please add some images to process.")
    
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have:")
        print("1. YOLO model in 'models/' folder")
        print("2. Images in 'input/images/' folder")
        print("3. All required packages installed")

if __name__ == "__main__":
    main()