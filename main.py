# =============================================================================
# SISTEM ABSENSI WAJAH - VERSI CSV
# Versi Paling Stabil, terhubung ke file .csv
#
# Instruksi:
# 1. Pastikan semua library (opencv, dlib, face_recognition, dll.) sudah
#    terinstal di dalam virtual environment (venv) yang aktif.
# 2. Jalankan program ini dari terminal: python main.py
# 3. Ikuti menu yang ditampilkan.
# =============================================================================

import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import pandas as pd

# --- KONFIGURASI UTAMA ---
IMAGE_DIR = 'images'                # Folder untuk menyimpan gambar wajah asli
PROCESSED_DIR = 'processed_images'  # Folder untuk menyimpan gambar yang sudah dinormalisasi
ATTENDANCE_FILE = 'attendance.csv'  # KEMBALI KE: .csv
VALID_EXTENSIONS = ['.jpg', '.jpeg', '.png'] # Ekstensi file gambar yang didukung

# --- FUNGSI-FUNGSI ---

def setup_environment():
    """
    Fungsi ini akan memeriksa dan membuat folder serta file yang dibutuhkan
    jika belum ada, saat program pertama kali dijalankan.
    """
    for dir_path in [IMAGE_DIR, PROCESSED_DIR]:
        if not os.path.exists(dir_path):
            print(f"Membuat direktori: {dir_path}")
            os.makedirs(dir_path)

    if not os.path.exists(ATTENDANCE_FILE):
        print(f"Membuat file absensi: {ATTENDANCE_FILE}")
        df = pd.DataFrame(columns=['Nama', 'Tanggal', 'Waktu'])
        # KEMBALI KE: Menyimpan ke file CSV
        df.to_csv(ATTENDANCE_FILE, index=False)

def capture_new_face():
    """
    Fungsi untuk menangkap wajah baru dari webcam dan menyimpannya ke folder IMAGE_DIR.
    """
    name = input("Masukkan nama lengkap (tanpa spasi/simbol, misal: Budi_Santoso): ").strip()
    if not name:
        print("Nama tidak boleh kosong!")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak bisa mengakses webcam.")
        return
        
    print("\nLihat ke kamera. Tekan 'c' untuk mengambil gambar.")
    print("Tekan 'q' untuk selesai.")
    
    img_counter = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal mengambil frame dari webcam.")
            break
        
        cv2.imshow(f'Capture Wajah untuk {name}', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            filename = f"{IMAGE_DIR}/{name}_{img_counter}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Gambar disimpan: {filename}")
            img_counter += 1
        elif key == ord('q'):
            break
            
    print(f"\nPengambilan {img_counter} gambar untuk {name} selesai.")
    cap.release()
    cv2.destroyAllWindows()

def find_encodings(images_dict):
    """
    Fungsi untuk membuat encoding (representasi matematis) dari setiap wajah
    yang ada di dalam gambar yang sudah diproses.
    """
    encode_list = []
    names_list = []
    
    if not images_dict:
        print("Tidak ada gambar untuk di-encode. Tambahkan gambar ke folder 'images'.")
        return [], []

    print("\nMemulai proses encoding wajah...")
    for name, img in images_dict.items():
        try:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodes = face_recognition.face_encodings(rgb_img)
            
            if encodes:
                encode_list.append(encodes[0])
                names_list.append(name)
                print(f"  [OK] Wajah untuk '{name}' berhasil di-encode.")
            else:
                print(f"  [Peringatan] Tidak ada wajah yang terdeteksi di gambar untuk '{name}'.")
        except Exception as e:
            print(f"  [ERROR] Gagal memproses gambar untuk '{name}': {e}")
            
    print("Proses encoding selesai.")
    return encode_list, names_list

def load_and_normalize_faces():
    """
    Fungsi ini adalah kunci kestabilan. Ia akan memuat gambar dari folder 'images',
    membersihkannya dengan menyimpan ulang ke folder 'processed_images', lalu
    membacanya kembali untuk memastikan formatnya 100% kompatibel.
    """
    images_dict = {}
    print(f"Memuat dan menormalisasi gambar dari direktori '{IMAGE_DIR}'...")
    
    if not os.listdir(IMAGE_DIR):
        return {}

    for filename in os.listdir(IMAGE_DIR):
        if any(filename.lower().endswith(ext) for ext in VALID_EXTENSIONS):
            original_path = os.path.join(IMAGE_DIR, filename)
            img = cv2.imread(original_path, cv2.IMREAD_COLOR)
            
            if img is not None:
                clean_filename = f"{os.path.splitext(filename)[0]}.jpg"
                processed_path = os.path.join(PROCESSED_DIR, clean_filename)
                cv2.imwrite(processed_path, img)
                
                clean_img = cv2.imread(processed_path)
                
                if clean_img is not None:
                    name = os.path.splitext(filename)[0].rsplit('_', 1)[0]
                    if name not in images_dict:
                        images_dict[name] = clean_img
                        print(f"  Memuat gambar untuk: {name}")
                else:
                    print(f"  [Peringatan] Gagal membaca gambar yang sudah diproses: {clean_filename}")
            else:
                print(f"  [Peringatan] Gagal membaca file gambar asli: {filename}")
    
    return images_dict

def mark_attendance(name):
    """
    Fungsi untuk mencatat kehadiran ke dalam file CSV.
    Hanya akan mencatat satu kali per orang per hari.
    """
    try:
        # KEMBALI KE: Membaca dari file CSV
        df = pd.read_csv(ATTENDANCE_FILE)
        today_str = datetime.now().strftime('%Y-%m-%d')
        
        is_already_present = False
        if not df.empty:
            is_already_present = ((df['Nama'] == name) & (df['Tanggal'] == today_str)).any()
        
        if not is_already_present:
            now = datetime.now()
            time_str = now.strftime('%H:%M:%S')
            
            new_entry = pd.DataFrame([{'Nama': name, 'Tanggal': today_str, 'Waktu': time_str}])
            
            df = pd.concat([df, new_entry], ignore_index=True)
            # KEMBALI KE: Menyimpan kembali ke file CSV
            df.to_csv(ATTENDANCE_FILE, index=False)
            print(f"Absensi dicatat: {name} pada {today_str} {time_str}")
    except Exception as e:
        print(f"Error saat mencatat absensi: {e}")


def run_attendance_system(known_encodings, known_names):
    """
    Fungsi utama yang menjalankan loop deteksi wajah dari webcam secara real-time.
    """
    if not known_encodings:
        print("\nTidak ada data wajah yang dikenali. Sistem tidak dapat dijalankan.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak bisa mengakses webcam.")
        return
        
    print("\nSistem absensi berjalan. Tampilkan wajah ke kamera.")
    print("Tekan 'q' untuk keluar.")

    while True:
        success, img = cap.read()
        if not success:
            print("Gagal mengambil frame. Menutup sistem.")
            break

        img_small = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        img_small = cv2.cvtColor(img_small, cv2.COLOR_BGR2RGB)

        faces_in_frame = face_recognition.face_locations(img_small)
        encodes_in_frame = face_recognition.face_encodings(img_small, faces_in_frame)

        for encode_face, face_loc in zip(encodes_in_frame, faces_in_frame):
            matches = face_recognition.compare_faces(known_encodings, encode_face)
            face_dist = face_recognition.face_distance(known_encodings, encode_face)
            
            name = "Unknown"
            if True in matches:
                match_index = np.argmin(face_dist)
                name = known_names[match_index]
                mark_attendance(name)

            y1, x2, y2, x1 = [coord * 4 for coord in face_loc]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('Sistem Absensi Wajah', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# --- BLOK EKSEKUSI UTAMA ---
if __name__ == "__main__":
    setup_environment()
    
    while True:
        print("\n" + "="*15 + " MENU UTAMA " + "="*15)
        print("1. Tambah Wajah Baru")
        print("2. Jalankan Sistem Absensi")
        print("3. Keluar")
        print("="*42)
        choice = input("Pilih menu [1/2/3]: ").strip()

        if choice == '1':
            capture_new_face()
        elif choice == '2':
            known_faces_dict = load_and_normalize_faces()
            known_face_encodings, known_face_names = find_encodings(known_faces_dict)
            run_attendance_system(known_face_encodings, known_face_names)
        elif choice == '3':
            print("Terima kasih telah menggunakan sistem ini.")
            break
        else:
            print("Pilihan tidak valid, silakan coba lagi.")
