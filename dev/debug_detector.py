#!/usr/bin/env python3
"""
Debug tool untuk troubleshooting Pedestrian Rider Detector
"""

import os
import sys
import traceback
from pathlib import Path
import cv2
import numpy as np

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

def test_basic_imports():
    """Test import semua dependencies"""
    print("🔍 Testing imports...")
    
    try:
        import cv2
        print(f"✅ OpenCV: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy: {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        from ultralytics import YOLO
        print("✅ Ultralytics YOLO imported successfully")
    except ImportError as e:
        print(f"❌ Ultralytics import failed: {e}")
        print("   Try: pip install ultralytics")
        return False
    
    try:
        from pathlib import Path
        print("✅ Pathlib imported successfully")
    except ImportError as e:
        print(f"❌ Pathlib import failed: {e}")
        return False
    
    return True

def test_model_loading():
    """Test loading YOLO model"""
    print("\n🔍 Testing model loading...")
    
    try:
        from ultralytics import YOLO
        
        model_path = "models/yolov8n.pt"
        if not os.path.exists(model_path):
            print(f"❌ Model file tidak ditemukan: {model_path}")
            print("   Model akan didownload otomatis saat pertama run")
            
            # Try to create model (will download automatically)
            print("   🔄 Downloading model...")
            model = YOLO('yolov8n.pt')  # This will download to default location
            print("   ✅ Model downloaded successfully")
            return True
        else:
            model = YOLO(model_path)
            print(f"✅ Model loaded successfully: {model_path}")
            return True
            
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        traceback.print_exc()
        return False

def test_folder_structure():
    """Test folder structure"""
    print("\n🔍 Testing folder structure...")
    
    required_folders = [
        "input/images",
        "output/images", 
        "models",
        "logs"
    ]
    
    all_good = True
    for folder in required_folders:
        if os.path.exists(folder):
            print(f"✅ {folder}")
        else:
            print(f"❌ {folder} - creating...")
            try:
                os.makedirs(folder, exist_ok=True)
                print(f"   ✅ Created: {folder}")
            except Exception as e:
                print(f"   ❌ Failed to create {folder}: {e}")
                all_good = False
    
    return all_good

def test_image_processing():
    """Test basic image processing"""
    print("\n🔍 Testing image processing...")
    
    try:
        # Create test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        test_image[:] = (100, 150, 200)  # Fill with color
        
        # Test basic OpenCV operations
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        print("✅ Basic image processing works")
        return True
        
    except Exception as e:
        print(f"❌ Image processing failed: {e}")
        traceback.print_exc()
        return False

def test_detector_import():
    """Test importing main detector"""
    print("\n🔍 Testing detector import...")
    
    try:
        from main import PedestrianRiderDetector
        print("✅ PedestrianRiderDetector imported successfully")
        
        # Try to create instance
        detector = PedestrianRiderDetector()
        print("✅ Detector instance created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Detector import/creation failed: {e}")
        traceback.print_exc()
        return False

def test_simple_detection():
    """Test simple detection dengan dummy image"""
    print("\n🔍 Testing simple detection...")
    
    try:
        from main import PedestrianRiderDetector
        
        # Create detector
        detector = PedestrianRiderDetector()
        
        # Create dummy image
        dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test detection
        detections = detector.detect_objects(dummy_image)
        print(f"✅ Detection works, found {len(detections)} objects")
        
        # Print detection details for debugging
        for i, det in enumerate(detections):
            print(f"   Detection {i}: {det}")
        
        return True
        
    except Exception as e:
        print(f"❌ Detection failed: {e}")
        traceback.print_exc()
        return False

def check_input_images():
    """Check images dalam input folder"""
    print("\n🔍 Checking input images...")
    
    input_folder = "input/images"
    if not os.path.exists(input_folder):
        print(f"❌ Input folder tidak ada: {input_folder}")
        return False
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(input_folder).glob(f"*{ext}"))
        image_files.extend(Path(input_folder).glob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"❌ Tidak ada image ditemukan di {input_folder}")
        print(f"   Supported formats: {image_extensions}")
        return False
    
    print(f"✅ Found {len(image_files)} images:")
    for img_file in image_files[:5]:  # Show first 5
        # Test loading
        try:
            img = cv2.imread(str(img_file))
            if img is not None:
                h, w = img.shape[:2]
                print(f"   ✅ {img_file.name} ({w}x{h})")
            else:
                print(f"   ❌ {img_file.name} - cannot load")
        except Exception as e:
            print(f"   ❌ {img_file.name} - error: {e}")
    
    if len(image_files) > 5:
        print(f"   ... and {len(image_files) - 5} more")
    
    return True

def run_debug_detection():
    """Run detection dengan error handling yang lebih baik"""
    print("\n🔍 Running debug detection...")
    
    try:
        from main import PedestrianRiderDetector
        
        detector = PedestrianRiderDetector()
        
        # Get first image
        input_folder = "input/images"
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend(Path(input_folder).glob(f"*{ext}"))
            image_files.extend(Path(input_folder).glob(f"*{ext.upper()}"))
        
        if not image_files:
            print("❌ No images to test")
            return False
        
        test_image = str(image_files[0])
        print(f"Testing with: {test_image}")
        
        # Load image
        image = cv2.imread(test_image)
        if image is None:
            print(f"❌ Cannot load image: {test_image}")
            return False
        
        print(f"✅ Image loaded: {image.shape}")
        
        # Test detection step by step
        print("🔄 Running YOLO detection...")
        all_detections = detector.detect_objects(image)
        print(f"✅ YOLO detection completed: {len(all_detections)} objects")
        
        # Print all detections for debugging
        for i, detection in enumerate(all_detections):
            print(f"   Detection {i}: {detection}")
        
        # Separate persons and vehicles
        persons = [d for d in all_detections if d.get('class') == 'person']
        vehicles = [d for d in all_detections if d.get('class') != 'person']
        
        print(f"✅ Separated: {len(persons)} persons, {len(vehicles)} vehicles")
        
        # Test classification
        if persons:
            print("🔄 Testing classification...")
            for i, person in enumerate(persons):
                try:
                    result = detector.classify_person(person, all_detections)
                    print(f"   Person {i}: {result}")
                except Exception as e:
                    print(f"   ❌ Classification failed for person {i}: {e}")
                    traceback.print_exc()
        
        return True
        
    except Exception as e:
        print(f"❌ Debug detection failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Main debug function"""
    print("=" * 60)
    print("🔧 PEDESTRIAN RIDER DETECTOR DEBUG TOOL")
    print("=" * 60)
    
    tests = [
        ("Basic Imports", test_basic_imports),
        ("Folder Structure", test_folder_structure),
        ("Image Processing", test_image_processing),
        ("Model Loading", test_model_loading),
        ("Detector Import", test_detector_import),
        ("Simple Detection", test_simple_detection),
        ("Input Images", check_input_images),
        ("Debug Detection", run_debug_detection),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ Test '{test_name}' crashed: {e}")
            traceback.print_exc()
            results[test_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("🏁 DEBUG SUMMARY")
    print("="*60)
    
    passed = 0
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:<20}: {status}")
        if result:
            passed += 1
    
    print(f"\nTotal: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("\n🎉 All tests passed! Detector should work correctly.")
    else:
        print(f"\n⚠️  {len(tests) - passed} tests failed. Please fix the issues above.")
        
        # Provide specific recommendations
        if not results.get("Basic Imports", True):
            print("\n📝 FIX: Install missing dependencies:")
            print("   pip install ultralytics opencv-python numpy pathlib2 tqdm")
        
        if not results.get("Model Loading", True):
            print("\n📝 FIX: Model loading issue:")
            print("   The model will be downloaded automatically on first run.")
            print("   Make sure you have internet connection.")
        
        if not results.get("Input Images", True):
            print("\n📝 FIX: Add images to test:")
            print("   Put some .jpg/.png images in 'input/images/' folder")

def quick_fix():
    """Quick fix untuk common issues"""
    print("🔧 Running quick fixes...")
    
    # Create folders
    folders = ["input/images", "output/images", "models", "logs"]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"✅ Created/verified: {folder}")
    
    # Test imports dan install jika perlu
    print("\n🔄 Checking dependencies...")
    
    missing_packages = []
    
    try:
        import cv2
    except ImportError:
        missing_packages.append("opencv-python")
    
    try:
        import numpy
    except ImportError:
        missing_packages.append("numpy")
    
    try:
        from ultralytics import YOLO
    except ImportError:
        missing_packages.append("ultralytics")
    
    if missing_packages:
        print(f"❌ Missing packages: {missing_packages}")
        print(f"💡 Run: pip install {' '.join(missing_packages)}")
    else:
        print("✅ All dependencies available")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "fix":
            quick_fix()
        elif sys.argv[1] == "help":
            print("""
PEDESTRIAN RIDER DETECTOR DEBUG TOOL

Usage:
    python debug_detector.py        # Run full debug
    python debug_detector.py fix    # Quick fix common issues
    python debug_detector.py help   # Show this help

This tool helps diagnose issues with the detector:
- Checks all dependencies
- Verifies folder structure  
- Tests model loading
- Tests basic detection
- Provides fix recommendations
""")
        else:
            main()
    else:
        main()