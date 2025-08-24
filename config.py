"""
Configuration file untuk Pedestrian Rider Detector
"""

class Config:
    """
    Konfigurasi utama untuk detector
    """
    
    # Model Settings
    YOLO_MODEL_PATH = 'models/yolov8n.pt'  # Path ke model YOLO
    CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence untuk deteksi
    
    # Classification Settings
    MAX_VEHICLE_DISTANCE = 150  # INCREASED untuk menangkap rider yang jauh
    RIDER_CLASSIFICATION_THRESHOLD = 0.5  # Threshold untuk klasifikasi rider
    
    # Detection Classes (COCO dataset indices)
    TARGET_CLASSES = {
        0: 'person',
        1: 'bicycle', 
        2: 'car',
        3: 'motorcycle'
    }
    
    # Scoring Weights untuk klasifikasi
    SCORING_WEIGHTS = {
        'motorcycle_very_close': 1.0,       # Very close (< 60px)
        'motorcycle_close': 0.8,            # Dekat dengan motor (60-100px)
        'motorcycle_medium': 0.6,           # Medium distance dengan motor (100-150px)
        'motorcycle_far': 0.4,              # Jauh dengan motor (150px+)
        'bicycle_close': 0.7,               # Dekat dengan sepeda (< 50px)
        'bicycle_medium': 0.5,              # Medium distance dengan sepeda (50-80px)
        'car_close': 0.2,                   # Dekat dengan mobil (< 30px)
        'posture_riding': 0.3,              # Postur seperti mengendarai (aspect ratio > 0.7)
        'overlap_bonus': 0.4                # Bonus untuk overlap
    }
    
    # NEW: Context-Aware Scoring Weights
    CONTEXT_SCORING = {
        'motorcycle_traffic_bonus': 0.4,     # Bonus jika scene = motorcycle traffic
        'formation_riding_bonus': 0.3,       # Bonus jika detected formation riding
        'highway_environment_bonus': 0.2,    # Bonus jika highway environment
        'multiple_motorcycle_bonus': 0.25,   # Bonus jika ada 2+ motorcycles
        'same_lane_bonus': 0.2,             # Bonus jika persons dalam lane yang sama
        'traffic_density_bonus': 0.15       # Bonus berdasarkan traffic density
    }
    
    # NEW: Scene Analysis Thresholds
    SCENE_ANALYSIS = {
        'motorcycle_traffic_ratio': 0.5,     # motorcycle:person ratio untuk motorcycle traffic
        'formation_variance_threshold': 1000, # Variance threshold untuk formation detection
        'highway_line_threshold': 5,         # Minimum lines untuk highway detection
        'traffic_density_threshold': 3,      # Minimum objects untuk dense traffic
        'same_lane_tolerance': 50           # Pixel tolerance untuk same lane detection
    }
    
    # NEW: Adaptive Thresholds
    ADAPTIVE_THRESHOLDS = {
        'default': 0.5,
        'motorcycle_nearby': 0.35,           # Lower threshold jika ada motorcycle
        'motorcycle_traffic': 0.25,          # Very low threshold di motorcycle traffic
        'formation_detected': 0.2,           # Lowest threshold untuk formation
        'highway_motorcycle': 0.3            # Highway dengan motorcycles
    }
    
    # Distance Thresholds (dalam pixel) - UPDATED
    DISTANCE_THRESHOLDS = {
        'motorcycle': {
            'very_close': 60,   # NEW level
            'close': 100,       # INCREASED dari 30
            'medium': 150,      # INCREASED dari 50  
            'far': 200         # INCREASED dari 80
        },
        'bicycle': {
            'close': 50,        # INCREASED dari 20
            'medium': 80,       # INCREASED dari 40
            'far': 120         # INCREASED dari 60
        },
        'car': {
            'close': 30,        # INCREASED dari 15
            'medium': 50,       # INCREASED dari 30
            'far': 90          # INCREASED dari 50
        }
    }
    
    # Visual Settings
    COLORS = {
        'pedestrian': (0, 255, 0),    # Hijau untuk pejalan kaki
        'rider': (0, 0, 255),         # Merah untuk pengendara
        'vehicle': (128, 128, 128),   # Abu-abu untuk kendaraan
        'person': (255, 255, 0),      # Kuning untuk person belum diklasifikasi
        'text': (255, 255, 255),      # Putih untuk teks
        'background': (0, 0, 0)       # Hitam untuk background
    }
    
    # Font Settings
    FONT_SCALE = 0.6
    FONT_THICKNESS = 2
    FONT_TYPE = 'cv2.FONT_HERSHEY_SIMPLEX'
    
    # Overlap Threshold
    MAX_OVERLAP_THRESHOLD = 0.3  # IoU maksimum untuk menghindari deteksi ganda
    
    # Aspect Ratio untuk postur analysis
    RIDING_POSTURE_ASPECT_RATIO = 0.7  # Threshold aspect ratio untuk postur mengendarai
    
    # File Paths
    INPUT_FOLDER = 'input/images'
    OUTPUT_FOLDER = 'output/images'
    LOG_FOLDER = 'logs'
    MODEL_FOLDER = 'models'
    
    # Supported Image Extensions
    SUPPORTED_IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    # Logging Settings
    LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Processing Settings
    BATCH_SIZE = 1  # Untuk future batch processing
    MAX_IMAGE_SIZE = (1920, 1080)  # Resize jika image terlalu besar
    
    @classmethod
    def get_color_bgr(cls, color_name):
        """
        Get color dalam format BGR untuk OpenCV
        """
        return cls.COLORS.get(color_name, (255, 255, 255))
    
    @classmethod
    def get_distance_threshold(cls, vehicle_type, distance_type):
        """
        Get distance threshold untuk vehicle type tertentu
        """
        return cls.DISTANCE_THRESHOLDS.get(vehicle_type, {}).get(distance_type, 50)
    
    @classmethod
    def get_scoring_weight(cls, score_type):
        """
        Get scoring weight untuk klasifikasi
        """
        return cls.SCORING_WEIGHTS.get(score_type, 0.0)
    
    @classmethod
    def get_context_score(cls, context_type):
        """
        Get context scoring weight
        """
        return cls.CONTEXT_SCORING.get(context_type, 0.0)
    
    @classmethod
    def get_scene_threshold(cls, threshold_type):
        """
        Get scene analysis threshold
        """
        return cls.SCENE_ANALYSIS.get(threshold_type, 0.5)
    
    @classmethod
    def get_adaptive_threshold(cls, scenario):
        """
        Get adaptive threshold berdasarkan scenario
        """
        return cls.ADAPTIVE_THRESHOLDS.get(scenario, 0.5)

# Advanced Configuration (untuk future development)
class AdvancedConfig:
    """
    Konfigurasi advanced untuk fitur tambahan
    """
    
    # Helmet Detection (untuk Indonesia)
    DETECT_HELMET = False
    HELMET_COLORS = {
        'black': ([0, 0, 0], [180, 255, 80]),
        'white': ([0, 0, 180], [180, 30, 255]),
        'red': ([0, 50, 50], [10, 255, 255])
    }
    
    # License Plate Detection (untuk Indonesia)
    DETECT_LICENSE_PLATE = False
    PLATE_ASPECT_RATIO_RANGE = (2.5, 6.0)
    PLATE_AREA_RANGE = (200, 5000)
    
    # Traffic Analysis - ENHANCED
    TRAFFIC_ANALYSIS = True  # ENABLED untuk context analysis
    HIGH_DENSITY_THRESHOLD = 10  # Jumlah objek untuk dianggap traffic padat
    
    # NEW: Scene Understanding
    SCENE_UNDERSTANDING = {
        'enable_formation_detection': True,
        'enable_lane_analysis': True,
        'enable_environment_detection': True,
        'enable_traffic_pattern_analysis': True
    }
    
    # Performance Optimization
    OPTIMIZE_FOR_SPEED = True
    RESIZE_BEFORE_DETECTION = True
    TARGET_DETECTION_SIZE = 640  # Resize image untuk deteksi
    
    # Multi-threading
    USE_MULTIPROCESSING = False
    MAX_WORKERS = 4

# Development Configuration
class DevConfig(Config):
    """
    Konfigurasi untuk development
    """
    LOG_LEVEL = 'DEBUG'
    CONFIDENCE_THRESHOLD = 0.3  # Lower threshold untuk testing
    
    # Override untuk testing tricky cases
    ADAPTIVE_THRESHOLDS = {
        'default': 0.4,
        'motorcycle_nearby': 0.25,
        'motorcycle_traffic': 0.15,  # Very aggressive untuk testing
        'formation_detected': 0.1,
        'highway_motorcycle': 0.2
    }
    
class ProductionConfig(Config):
    """
    Konfigurasi untuk production
    """
    LOG_LEVEL = 'WARNING'
    CONFIDENCE_THRESHOLD = 0.6  # Higher threshold untuk production
    OPTIMIZE_FOR_SPEED = True

# NEW: Tricky Cases Configuration
class TrickyCasesConfig(Config):
    """
    Konfigurasi khusus untuk tricky cases seperti yang Anda tunjukkan
    """
    
    # Sangat agresif untuk detect riders
    ADAPTIVE_THRESHOLDS = {
        'default': 0.4,
        'motorcycle_nearby': 0.2,
        'motorcycle_traffic': 0.15,
        'formation_detected': 0.1,
        'highway_motorcycle': 0.2
    }
    
    # Increased scoring untuk context
    CONTEXT_SCORING = {
        'motorcycle_traffic_bonus': 0.5,     # INCREASED
        'formation_riding_bonus': 0.4,       # INCREASED
        'highway_environment_bonus': 0.3,    # INCREASED
        'multiple_motorcycle_bonus': 0.35,   # INCREASED
        'same_lane_bonus': 0.25,            # INCREASED
        'traffic_density_bonus': 0.2        # INCREASED
    }
    
    # More sensitive scene detection
    SCENE_ANALYSIS = {
        'motorcycle_traffic_ratio': 0.3,     # LOWER = more sensitive
        'formation_variance_threshold': 1500, # HIGHER = more tolerant
        'highway_line_threshold': 3,         # LOWER = easier highway detection
        'traffic_density_threshold': 2,      # LOWER = easier dense traffic
        'same_lane_tolerance': 75           # HIGHER = more tolerant lane detection
    }