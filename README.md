# YOLOv8 ile İş Güvenliği Ekipmanı Tespiti

Bu proje, YOLOv8 tabanlı bir nesne tespit modeli kullanarak
baret ve reflektörlü yelek tespiti yapan bir bilgisayar görmesi uygulamasıdır.

## Kullanılan Teknolojiler
- Python
- YOLOv8 (Ultralytics)
- Streamlit
- OpenCV
- NumPy
- Roboflow

## Proje Yapısı
- backend/: Model ve analiz kodları
- ui/: Streamlit arayüzü
- requirements.txt: Gerekli kütüphaneler

## Çalıştırma
```bash
pip install -r requirements.txt
streamlit run ui/app.py
