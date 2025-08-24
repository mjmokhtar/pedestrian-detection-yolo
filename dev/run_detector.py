#!/usr/bin/env python3
"""
Simple usage example untuk Pedestrian Rider Detector
Untuk menjalankan deteksi pada images di folder input/images/
"""

import os
import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

from main import PedestrianRiderDetector
from advanced_features import BatchProcessor
from utils import get_image_files, create_summary_image, create_detection_report
import cv2

def main():
    """
    Main function untuk menjalankan detector
    """
    print("=" * 50)
    print("PEDESTRIAN vs RIDER DETECTOR")
    print("=" * 50)
    print()
    
    # Check folders
    input_folder = "input/images"
    output_folder = "output/images"
    
    if not os.path.exists(input_folder):
        print(f"❌ Input folder '{input_folder}' tidak ditemukan!")
        print("Silakan buat folder dan masukkan gambar untuk diproses.")
        return
    
    # Get image files
    image_files = get_image_files(input_folder)
    
    if not image_files:
        print(f"❌ Tidak ada gambar ditemukan di '{input_folder}'")
        print("Format yang didukung: .jpg, .jpeg, .png, .bmp, .tiff, .webp")
        return
    
    print(f"📁 Ditemukan {len(image_files)} gambar di '{input_folder}'")
    print(f"📤 Output akan disimpan di '{output_folder}'")
    print()
    
    # Initialize detector
    try:
        print("🔄 Memuat model YOLO...")
        detector = PedestrianRiderDetector()
        print("✅ Model berhasil dimuat!")
        print()
    except Exception as e:
        print(f"❌ Gagal memuat model: {e}")
        print("Pastikan file model YOLO ada di folder 'models/'")
        return
    
    # Pilihan mode processing
    print("Pilih mode processing:")
    print("1. Basic Detection (cepat)")
    print("2. Enhanced Detection (akurat, lebih lambat)")
    
    try:
        choice = input("Masukkan pilihan (1/2): ").strip()
    except KeyboardInterrupt:
        print("\n\n👋 Program dihentikan oleh user")
        return
    
    use_enhanced = (choice == "2")
    
    if use_enhanced:
        print("🚀 Menggunakan Enhanced Detection...")
        batch_processor = BatchProcessor(detector, use_advanced_features=True)
    else:
        print("⚡ Menggunakan Basic Detection...")
        batch_processor = None
    
    print()
    
    # Process images
    results_summary = []
    processed_count = 0
    
    for i, image_file in enumerate(image_files, 1):
        print(f"🔍 Processing {i}/{len(image_files)}: {image_file.name}")
        
        try:
            if use_enhanced:
                # Enhanced processing
                result, processed_image = batch_processor.process_with_enhancements(str(image_file))
                
                if result:
                    # Draw enhanced results
                    output_image = batch_processor.draw_enhanced_results(processed_image, result)
                    
                    # Update counts dengan enhanced results
                    if 'enhanced_pedestrians' in result:
                        result['pedestrians'] = result['enhanced_pedestrians']
                        result['riders'] = result['enhanced_riders']
            else:
                # Basic processing
                result, original_image = detector.process_image(str(image_file))
                
                if result:
                    # Draw basic results
                    output_image = detector.draw_results(original_image, result)
            
            if result:
                # Save output image
                output_filename = f"result_{image_file.name}"
                output_path = Path(output_folder) / output_filename
                cv2.imwrite(str(output_path), output_image)
                
                # Add to summary
                results_summary.append({
                    'filename': image_file.name,
                    'pedestrians': result['pedestrians'],
                    'riders': result['riders'],
                    'vehicles': result['vehicles'],
                    'total_detections': result['total_detections']
                })
                
                processed_count += 1
                
                print(f"   ✅ Selesai: {result['pedestrians']} pedestrian, {result['riders']} rider, {result['vehicles']} vehicle")
            else:
                print(f"   ❌ Gagal memproses gambar")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
        
        print()
    
    # Final summary
    print("=" * 50)
    print("SUMMARY HASIL DETEKSI")
    print("=" * 50)
    
    if results_summary:
        total_pedestrians = sum([r['pedestrians'] for r in results_summary])
        total_riders = sum([r['riders'] for r in results_summary])
        total_vehicles = sum([r['vehicles'] for r in results_summary])
        total_detections = sum([r['total_detections'] for r in results_summary])
        
        print(f"📊 Images berhasil diproses: {processed_count}/{len(image_files)}")
        print(f"🚶 Total Pedestrians: {total_pedestrians}")
        print(f"🏍️ Total Riders: {total_riders}")
        print(f"🚗 Total Vehicles: {total_vehicles}")
        print(f"📈 Total Detections: {total_detections}")
        print()
        
        # Detailed breakdown
        print("DETAIL PER GAMBAR:")
        print("-" * 50)
        for result in results_summary:
            print(f"{result['filename']:<25} | P:{result['pedestrians']:2d} R:{result['riders']:2d} V:{result['vehicles']:2d} | Total:{result['total_detections']:2d}")
        
        print()
        print(f"📁 Hasil deteksi tersimpan di: {output_folder}/")
        print(f"📋 File JSON detail tersimpan di: {output_folder}/")
        
        # Create summary report
        try:
            summary_data = {
                'total_images_processed': processed_count,
                'total_pedestrians': total_pedestrians,
                'total_riders': total_riders,
                'total_vehicles': total_vehicles,
                'total_detections': total_detections,
                'individual_results': results_summary
            }
            
            # Save summary image
            summary_image_path = Path(output_folder) / "detection_summary.png"
            create_summary_image(results_summary, str(summary_image_path))
            
            # Save text report
            report_path = Path(output_folder) / "detection_report.txt"
            create_detection_report(summary_data, str(report_path))
            
            print(f"📊 Summary image: {summary_image_path}")
            print(f"📄 Text report: {report_path}")
            
        except Exception as e:
            print(f"⚠️ Warning: Gagal membuat summary files: {e}")
    
    else:
        print("❌ Tidak ada gambar yang berhasil diproses")
    
    print()
    print("🎉 Selesai! Terima kasih telah menggunakan Pedestrian Rider Detector")

def show_usage():
    """
    Show usage instructions
    """
    print("""
PEDESTRIAN vs RIDER DETECTOR
============================

CARA PENGGUNAAN:
1. Letakkan gambar yang ingin dideteksi di folder 'input/images/'
2. Jalankan script ini: python run_detector.py
3. Pilih mode deteksi (basic/enhanced)
4. Hasil akan tersimpan di folder 'output/images/'

STRUKTUR FOLDER:
pedestrian_rider_detector/
├── input/images/          # Letakkan gambar di sini
├── output/images/         # Hasil deteksi
├── models/               # Model YOLO
├── logs/                # Log files
├── main.py              # Core detector
├── config.py            # Konfigurasi
├── utils.py             # Utility functions
├── advanced_features.py # Fitur tambahan
└── run_detector.py      # Script ini

DETEKSI YANG DILAKUKAN:
- person (orang)
- motorcycle (motor)
- bicycle (sepeda)
- car (mobil)

KLASIFIKASI:
- Pedestrian (pejalan kaki)
- Rider (pengendara motor/sepeda)

OUTPUT:
- Gambar dengan annotation bounding box
- File JSON dengan detail deteksi
- Summary report

REQUIREMENTS:
- Python 3.8+
- OpenCV
- Ultralytics YOLO
- Numpy

Untuk instalasi: pip install -r requirements.txt
""")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ['-h', '--help', 'help']:
        show_usage()
    else:
        main()