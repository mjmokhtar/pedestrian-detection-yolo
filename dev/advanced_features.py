"""
Advanced features untuk Pedestrian Rider Detector
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from config import Config

class AdvancedDetectionFeatures:
    """
    Fitur-fitur advanced untuk meningkatkan akurasi deteksi
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def analyze_posture_detail(self, person_bbox: List[int], image: np.ndarray) -> Dict:
        """
        Analisis postur lebih detail untuk membedakan pedestrian vs rider
        
        Args:
            person_bbox: Bounding box person [x1, y1, x2, y2]
            image: Input image
            
        Returns:
            Dict dengan analisis postur
        """
        x1, y1, x2, y2 = person_bbox
        
        # Extract person region
        person_region = image[y1:y2, x1:x2]
        if person_region.size == 0:
            return {'is_riding_posture': False, 'confidence': 0.0}
        
        height, width = person_region.shape[:2]
        
        # 1. Aspect ratio analysis
        aspect_ratio = width / height if height > 0 else 0
        
        # 2. Center of mass analysis
        gray = cv2.cvtColor(person_region, cv2.COLOR_BGR2GRAY)
        
        # Find contours untuk mendapatkan shape
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        posture_score = 0.0
        
        # Aspect ratio check (rider biasanya lebih lebar)
        if aspect_ratio > 0.7:
            posture_score += 0.4
        elif aspect_ratio > 0.5:
            posture_score += 0.2
        
        # Contour analysis
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Bounding rect dari contour
            contour_x, contour_y, contour_w, contour_h = cv2.boundingRect(largest_contour)
            contour_aspect = contour_w / contour_h if contour_h > 0 else 0
            
            if contour_aspect > 0.8:
                posture_score += 0.3
        
        # 3. Edge density analysis (rider biasanya punya lebih banyak edges karena motor)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (width * height)
        
        if edge_density > 0.1:  # High edge density
            posture_score += 0.2
        
        is_riding = posture_score > 0.5
        
        return {
            'is_riding_posture': is_riding,
            'confidence': posture_score,
            'aspect_ratio': aspect_ratio,
            'edge_density': edge_density,
            'details': {
                'width': width,
                'height': height,
                'contour_count': len(contours)
            }
        }
    
    def detect_motion_blur(self, image: np.ndarray, bbox: List[int]) -> Dict:
        """
        Deteksi motion blur yang bisa mengindikasikan gerakan cepat (kendaraan)
        
        Args:
            image: Input image
            bbox: Bounding box untuk analisis
            
        Returns:
            Dict dengan info motion blur
        """
        x1, y1, x2, y2 = bbox
        roi = image[y1:y2, x1:x2]
        
        if roi.size == 0:
            return {'has_motion_blur': False, 'blur_score': 0.0}
        
        # Convert ke grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Laplacian variance untuk detect blur
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Gradient analysis
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        avg_gradient = np.mean(grad_magnitude)
        
        # Motion blur biasanya punya low variance tapi high gradient di satu arah
        is_blurred = laplacian_var < 100 and avg_gradient > 20
        blur_score = min(avg_gradient / 50, 1.0) if is_blurred else 0.0
        
        return {
            'has_motion_blur': is_blurred,
            'blur_score': blur_score,
            'laplacian_variance': laplacian_var,
            'average_gradient': avg_gradient
        }
    
    def analyze_surrounding_context(self, target_bbox: List[int], all_detections: List[Dict], image: np.ndarray) -> Dict:
        """
        Analisis konteks sekitar untuk deteksi yang lebih akurat
        
        Args:
            target_bbox: Bounding box target
            all_detections: Semua deteksi dalam image
            image: Input image
            
        Returns:
            Dict dengan analisis konteks
        """
        context_info = {
            'vehicle_density': 0,
            'person_density': 0,
            'avg_distance_to_vehicles': 0,
            'closest_vehicle_type': None,
            'is_crowded_area': False,
            'traffic_pattern': 'unknown'
        }
        
        # Hitung center target
        target_center = [(target_bbox[0] + target_bbox[2])/2, (target_bbox[1] + target_bbox[3])/2]
        
        # Analisis dalam radius tertentu
        analysis_radius = 200  # pixels
        
        nearby_vehicles = []
        nearby_persons = []
        
        for detection in all_detections:
            # Safety check untuk detection
            if not isinstance(detection, dict) or 'bbox' not in detection or 'class' not in detection:
                continue
                
            det_center = [(detection['bbox'][0] + detection['bbox'][2])/2, 
                         (detection['bbox'][1] + detection['bbox'][3])/2]
            
            distance = np.sqrt((target_center[0] - det_center[0])**2 + 
                             (target_center[1] - det_center[1])**2)
            
            if distance < analysis_radius:
                if detection['class'] in ['motorcycle', 'bicycle', 'car']:
                    nearby_vehicles.append({'detection': detection, 'distance': distance})
                elif detection['class'] == 'person':
                    nearby_persons.append({'detection': detection, 'distance': distance})
        
        # Calculate densities
        image_area = image.shape[0] * image.shape[1]
        analysis_area = np.pi * analysis_radius**2
        area_ratio = analysis_area / image_area if image_area > 0 else 1
        
        context_info['vehicle_density'] = len(nearby_vehicles) / area_ratio
        context_info['person_density'] = len(nearby_persons) / area_ratio
        
        # Average distance to vehicles
        if nearby_vehicles:
            context_info['avg_distance_to_vehicles'] = np.mean([v['distance'] for v in nearby_vehicles])
            
            # Closest vehicle
            closest_vehicle = min(nearby_vehicles, key=lambda x: x['distance'])
            context_info['closest_vehicle_type'] = closest_vehicle['detection']['class']
        
        # Crowded area detection
        total_nearby = len(nearby_vehicles) + len(nearby_persons)
        context_info['is_crowded_area'] = total_nearby > 5
        
        # Traffic pattern analysis
        if context_info['vehicle_density'] > 10:
            context_info['traffic_pattern'] = 'heavy_traffic'
        elif context_info['vehicle_density'] > 5:
            context_info['traffic_pattern'] = 'moderate_traffic'
        else:
            context_info['traffic_pattern'] = 'light_traffic'
        
        return context_info
    
    def enhanced_vehicle_person_association(self, person_bbox: List[int], vehicle_detections: List[Dict]) -> Dict:
        """
        Enhanced association antara person dan vehicle
        
        Args:
            person_bbox: Bounding box person
            vehicle_detections: List deteksi kendaraan
            
        Returns:
            Dict dengan info association
        """
        if not vehicle_detections:
            return {'associated_vehicle': None, 'association_confidence': 0.0}
        
        person_center = [(person_bbox[0] + person_bbox[2])/2, (person_bbox[1] + person_bbox[3])/2]
        person_area = (person_bbox[2] - person_bbox[0]) * (person_bbox[3] - person_bbox[1])
        
        best_association = None
        best_score = 0.0
        
        for vehicle in vehicle_detections:
            vehicle_bbox = vehicle['bbox']
            vehicle_center = [(vehicle_bbox[0] + vehicle_bbox[2])/2, (vehicle_bbox[1] + vehicle_bbox[3])/2]
            vehicle_area = (vehicle_bbox[2] - vehicle_bbox[0]) * (vehicle_bbox[3] - vehicle_bbox[1])
            
            # Distance factor
            distance = np.sqrt((person_center[0] - vehicle_center[0])**2 + 
                             (person_center[1] - vehicle_center[1])**2)
            distance_score = max(0, 1 - distance / 100)  # Normalize ke 0-1
            
            # Size compatibility
            size_ratio = min(person_area, vehicle_area) / max(person_area, vehicle_area)
            size_score = size_ratio if size_ratio > 0.2 else 0  # Person tidak boleh terlalu kecil/besar vs vehicle
            
            # Position relationship (person biasanya di atas atau depan motor)
            vertical_offset = person_center[1] - vehicle_center[1]  # Negative = person di atas
            position_score = 0.5
            
            if vehicle['class'] == 'motorcycle':
                # Untuk motor, person biasanya di atas atau sedikit depan
                if -20 <= vertical_offset <= 10:
                    position_score = 1.0
                elif -40 <= vertical_offset <= 20:
                    position_score = 0.7
            elif vehicle['class'] == 'bicycle':
                # Untuk sepeda, person biasanya lebih di atas
                if -30 <= vertical_offset <= 5:
                    position_score = 1.0
                elif -50 <= vertical_offset <= 15:
                    position_score = 0.7
            
            # Vehicle type preference
            type_score = 1.0
            if vehicle['class'] == 'motorcycle':
                type_score = 1.0
            elif vehicle['class'] == 'bicycle':
                type_score = 0.9
            elif vehicle['class'] == 'car':
                type_score = 0.3  # Jarang ada rider di car
            
            # Combined score
            total_score = (distance_score * 0.4 + 
                          size_score * 0.2 + 
                          position_score * 0.3 + 
                          type_score * 0.1)
            
            if total_score > best_score:
                best_score = total_score
                best_association = {
                    'vehicle': vehicle,
                    'distance': distance,
                    'size_ratio': size_ratio,
                    'position_offset': vertical_offset,
                    'scores': {
                        'distance': distance_score,
                        'size': size_score,
                        'position': position_score,
                        'type': type_score,
                        'total': total_score
                    }
                }
        
        return {
            'associated_vehicle': best_association,
            'association_confidence': best_score
        }
    
    def detect_helmet_simple(self, person_bbox: List[int], image: np.ndarray) -> Dict:
        """
        Simple helmet detection untuk Indonesian context
        
        Args:
            person_bbox: Bounding box person
            image: Input image
            
        Returns:
            Dict dengan info helmet
        """
        x1, y1, x2, y2 = person_bbox
        
        # Focus pada area kepala (upper 25% of person)
        head_height = int((y2 - y1) * 0.25)
        head_y1 = y1
        head_y2 = min(y1 + head_height, y2)
        
        head_roi = image[head_y1:head_y2, x1:x2]
        
        if head_roi.size == 0:
            return {'has_helmet': False, 'confidence': 0.0}
        
        # Convert ke HSV
        hsv = cv2.cvtColor(head_roi, cv2.COLOR_BGR2HSV)
        
        # Common helmet colors
        helmet_masks = []
        
        # Black helmet
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 50])
        black_mask = cv2.inRange(hsv, lower_black, upper_black)
        helmet_masks.append(black_mask)
        
        # White helmet
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        helmet_masks.append(white_mask)
        
        # Combine masks
        combined_mask = helmet_masks[0]
        for mask in helmet_masks[1:]:
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        helmet_score = 0.0
        helmet_detected = False
        
        if contours:
            # Check each contour
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Helmet should have reasonable size
                if area > 100:  # Minimum area
                    # Check if roughly circular/oval
                    (x, y), radius = cv2.minEnclosingCircle(contour)
                    circle_area = np.pi * radius * radius
                    
                    if area / circle_area > 0.4:  # Reasonably circular
                        helmet_score = min(area / 500, 1.0)  # Normalize
                        helmet_detected = True
                        break
        
        return {
            'has_helmet': helmet_detected,
            'confidence': helmet_score,
            'mask_coverage': np.sum(combined_mask > 0) / combined_mask.size
        }
    
    def calculate_enhanced_classification_score(self, person_detection: Dict, all_detections: List[Dict], image: np.ndarray) -> Dict:
        """
        Enhanced classification menggunakan semua fitur advanced
        
        Args:
            person_detection: Deteksi person
            all_detections: Semua deteksi
            image: Input image
            
        Returns:
            Dict dengan enhanced classification
        """
        # Safety check untuk person_detection
        if not isinstance(person_detection, dict) or 'bbox' not in person_detection:
            return {
                'classification': 'pedestrian',
                'enhanced_confidence': 0.0,
                'basic_result': {'classification': 'pedestrian', 'confidence': 0.0},
                'posture_analysis': {'is_riding_posture': False, 'confidence': 0.0},
                'motion_analysis': {'has_motion_blur': False, 'blur_score': 0.0},
                'context_analysis': {'traffic_pattern': 'unknown'},
                'association_analysis': {'associated_vehicle': None, 'association_confidence': 0.0},
                'helmet_analysis': {'has_helmet': False, 'confidence': 0.0}
            }
        
        person_bbox = person_detection['bbox']
        
        # Import detector untuk basic classification
        try:
            from main import PedestrianRiderDetector
            detector = PedestrianRiderDetector()
            basic_result = detector.classify_person(person_detection, all_detections)
        except Exception as e:
            # Fallback basic result
            basic_result = {
                'classification': 'pedestrian',
                'confidence': 0.0,
                'nearby_vehicles': 0,
                'closest_vehicle_distance': None,
                'closest_vehicle_type': None
            }
        
        # 2. Advanced posture analysis
        posture_analysis = self.analyze_posture_detail(person_bbox, image)
        
        # 3. Motion blur analysis
        motion_analysis = self.detect_motion_blur(image, person_bbox)
        
        # 4. Context analysis
        context_analysis = self.analyze_surrounding_context(person_bbox, all_detections, image)
        
        # 5. Vehicle association
        vehicle_detections = [d for d in all_detections 
                            if isinstance(d, dict) and d.get('class') in ['motorcycle', 'bicycle', 'car']]
        association_analysis = self.enhanced_vehicle_person_association(person_bbox, vehicle_detections)
        
        # 6. Helmet detection
        helmet_analysis = self.detect_helmet_simple(person_bbox, image)
        
        # Enhanced scoring
        enhanced_score = 0.0
        
        # Basic score (40% weight)
        enhanced_score += basic_result.get('confidence', 0.0) * 0.4
        
        # Posture score (20% weight)
        if posture_analysis.get('is_riding_posture', False):
            enhanced_score += posture_analysis.get('confidence', 0.0) * 0.2
        
        # Vehicle association score (25% weight)
        if association_analysis.get('associated_vehicle'):
            enhanced_score += association_analysis.get('association_confidence', 0.0) * 0.25
        
        # Context score (10% weight)
        if context_analysis.get('traffic_pattern') in ['heavy_traffic', 'moderate_traffic']:
            enhanced_score += 0.1  # Lebih likely rider di traffic padat
        
        # Helmet score (5% weight) - di Indonesia, rider biasanya pakai helm
        if helmet_analysis.get('has_helmet', False):
            enhanced_score += helmet_analysis.get('confidence', 0.0) * 0.05
        
        # Final classification
        classification = 'rider' if enhanced_score > 0.5 else 'pedestrian'
        
        return {
            'classification': classification,
            'enhanced_confidence': enhanced_score,
            'basic_result': basic_result,
            'posture_analysis': posture_analysis,
            'motion_analysis': motion_analysis,
            'context_analysis': context_analysis,
            'association_analysis': association_analysis,
            'helmet_analysis': helmet_analysis,
            'feature_weights': {
                'basic': 0.4,
                'posture': 0.2,
                'association': 0.25,
                'context': 0.1,
                'helmet': 0.05
            }
        }

class ImageEnhancer:
    """
    Image enhancement untuk meningkatkan akurasi deteksi
    """
    
    @staticmethod
    def enhance_for_detection(image: np.ndarray) -> np.ndarray:
        """
        Enhance image untuk deteksi yang lebih baik
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        # 1. Histogram equalization untuk contrast
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # 2. Noise reduction
        enhanced = cv2.bilateralFilter(enhanced, 5, 75, 75)
        
        # 3. Sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)
        
        return enhanced
    
    @staticmethod
    def enhance_low_light(image: np.ndarray) -> np.ndarray:
        """
        Enhance low light images
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        # Gamma correction untuk low light
        gamma = 1.5
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        
        enhanced = cv2.LUT(image, table)
        
        # Additional brightness adjustment
        hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
        hsv[:,:,2] = cv2.add(hsv[:,:,2], 30)  # Increase brightness
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return enhanced

class BatchProcessor:
    """
    Batch processing dengan advanced features
    """
    
    def __init__(self, detector, use_advanced_features: bool = True):
        self.detector = detector
        self.use_advanced_features = use_advanced_features
        self.advanced_features = AdvancedDetectionFeatures() if use_advanced_features else None
        self.enhancer = ImageEnhancer()
        
    def process_with_enhancements(self, image_path: str) -> Tuple[Dict, np.ndarray]:
        """
        Process image dengan semua enhancement
        
        Args:
            image_path: Path ke image
            
        Returns:
            (result, processed_image)
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return None, None
        
        # Enhance image
        enhanced_image = self.enhancer.enhance_for_detection(image)
        
        # Detect brightness untuk low light enhancement
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        avg_brightness = np.mean(gray)
        
        if avg_brightness < 100:  # Low light
            enhanced_image = self.enhancer.enhance_low_light(enhanced_image)
        
        # Basic detection
        result, _ = self.detector.process_image(image_path)
        
        if result and self.use_advanced_features:
            # Enhanced classification untuk setiap person
            enhanced_persons = []
            
            for person_data in result['classified_persons']:
                person_detection = person_data['detection']
                
                # Advanced classification
                enhanced_result = self.advanced_features.calculate_enhanced_classification_score(
                    person_detection, 
                    result['classified_persons'] + result['vehicle_detections'],
                    enhanced_image
                )
                
                enhanced_persons.append({
                    'detection': person_detection,
                    'basic_classification': person_data['classification'],
                    'enhanced_classification': enhanced_result
                })
            
            # Update result
            result['enhanced_persons'] = enhanced_persons
            result['enhancement_used'] = True
            
            # Update counts berdasarkan enhanced classification
            enhanced_pedestrians = len([p for p in enhanced_persons 
                                      if p['enhanced_classification']['classification'] == 'pedestrian'])
            enhanced_riders = len([p for p in enhanced_persons 
                                 if p['enhanced_classification']['classification'] == 'rider'])
            
            result['enhanced_pedestrians'] = enhanced_pedestrians
            result['enhanced_riders'] = enhanced_riders
        
        return result, enhanced_image
    
    def draw_enhanced_results(self, image: np.ndarray, result: Dict) -> np.ndarray:
        """
        Draw results dengan enhanced information
        
        Args:
            image: Input image
            result: Enhanced result
            
        Returns:
            Annotated image
        """
        output_image = image.copy()
        
        # Draw vehicle detections
        for vehicle in result.get('vehicle_detections', []):
            bbox = vehicle['bbox']
            label = f"{vehicle['class']}: {vehicle['confidence']:.2f}"
            
            cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         (128, 128, 128), 2)
            cv2.putText(output_image, label, (bbox[0], bbox[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
        
        # Draw enhanced person classifications
        if 'enhanced_persons' in result:
            for person_data in result['enhanced_persons']:
                person = person_data['detection']
                enhanced_class = person_data['enhanced_classification']
                
                bbox = person['bbox']
                class_name = enhanced_class['classification']
                confidence = enhanced_class['enhanced_confidence']
                
                # Color berdasarkan enhanced classification
                color = (0, 255, 0) if class_name == 'pedestrian' else (0, 0, 255)
                
                # Draw bounding box
                cv2.rectangle(output_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 3)
                
                # Main label
                main_label = f"ENHANCED {class_name.upper()}: {confidence:.2f}"
                cv2.putText(output_image, main_label, (bbox[0], bbox[1]-30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Additional info
                y_offset = bbox[1] + 25
                
                # Helmet info
                helmet_info = enhanced_class.get('helmet_analysis', {})
                if helmet_info.get('has_helmet', False):
                    cv2.putText(output_image, f"Helmet: {helmet_info['confidence']:.2f}", 
                               (bbox[0], y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    y_offset += 15
                
                # Association info
                association = enhanced_class.get('association_analysis', {})
                if association.get('associated_vehicle'):
                    vehicle_type = association['associated_vehicle']['vehicle']['class']
                    distance = association['associated_vehicle']['distance']
                    cv2.putText(output_image, f"With: {vehicle_type} ({distance:.0f}px)", 
                               (bbox[0], y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        else:
            # Fallback ke basic drawing
            return self.detector.draw_results(image, result)
        
        # Enhanced summary
        summary_text = [
            f"Enhanced Detection Results",
            f"Pedestrians: {result.get('enhanced_pedestrians', result.get('pedestrians', 0))}",
            f"Riders: {result.get('enhanced_riders', result.get('riders', 0))}",
            f"Vehicles: {result.get('vehicles', 0)}"
        ]
        
        # Background untuk summary
        cv2.rectangle(output_image, (10, 10), (350, 110), (0, 0, 0), -1)
        cv2.rectangle(output_image, (10, 10), (350, 110), (255, 255, 255), 2)
        
        for i, text in enumerate(summary_text):
            cv2.putText(output_image, text, (15, 30 + i*20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return output_image

def create_comparison_image(original_result: Dict, enhanced_result: Dict, 
                          original_image: np.ndarray, enhanced_image: np.ndarray) -> np.ndarray:
    """
    Create side-by-side comparison image
    
    Args:
        original_result: Basic detection result
        enhanced_result: Enhanced detection result
        original_image: Original annotated image
        enhanced_image: Enhanced annotated image
        
    Returns:
        Comparison image
    """
    # Resize images untuk comparison
    height = 400
    aspect_ratio = original_image.shape[1] / original_image.shape[0]
    width = int(height * aspect_ratio)
    
    original_resized = cv2.resize(original_image, (width, height))
    enhanced_resized = cv2.resize(enhanced_image, (width, height))
    
    # Create side-by-side comparison
    comparison = np.hstack([original_resized, enhanced_resized])
    
    # Add labels
    cv2.putText(comparison, "BASIC DETECTION", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(comparison, "ENHANCED DETECTION", (width + 10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return comparison