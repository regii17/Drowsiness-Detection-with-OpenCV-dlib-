# 🚗 Drowsiness Detection with OpenCV & dlib  

Sistem deteksi mengantuk berbasis **Python**, menggunakan **OpenCV**, **dlib**, dan **Eye Aspect Ratio (EAR)** untuk memantau kondisi mata.  
Jika mata tertutup terlalu lama, program akan menampilkan peringatan visual dan membunyikan alarm suara.  

---

## 📌 Fitur
- Deteksi wajah menggunakan **dlib**  
- Tracking landmark mata (68 face landmarks)  
- Perhitungan **Eye Aspect Ratio (EAR)**  
- Alarm suara otomatis ketika mengantuk terdeteksi  
- Tampilan kamera real-time dengan status EAR dan peringatan  

---

## 🛠️ Instalasi

1. **Clone repository**
```bash
git clone https://github.com/username/drowsiness-detection.git
cd drowsiness-detection
```

2. **Install dependencies**
Pastikan sudah ada Python 3.8+
```bash
pip install -r requirements.txt
```
Jika ingin manual install:
```bash
pip install opencv-python dlib numpy scipy gTTS playsound
```

---

## 📂 Struktur Folder
```bash
drowsiness-detection/
├── main.py
├── requirements.txt
└── shape_predictor_68_face_landmarks.dat
```

---

## ▶️ Cara Menjalankan
```bash
python main.py
```

---

## ⚙️ Parameter Utama
- EAR_THRESH = 0.25 → Ambang batas EAR, semakin kecil semakin sensitif
- EAR_CONSEC_FRAMES = 30 → Jumlah frame berturut-turut sebelum dianggap mengantuk