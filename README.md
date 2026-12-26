# Coral Bleaching Research & AI Dashboard

Aplikasi Streamlit untuk penelitian **Penerapan Focal Loss dan Cross-Entropy Loss pada Klasifikasi Citra Pemutihan Terumbu Karang Berbasis ResNet-50**.

## 1. Instalasi lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 2. Pasang checkpoint
Buat folder `models/` dan letakkan checkpoint utama di dalamnya. Untuk demo yang selaras dengan proposed model berdasarkan Macro-F1 validasi tertinggi, gunakan:
`S2_AUGMENT_CE_seed42.pth`

Checkpoint yang diunggah dari penelitian berisi bobot layer4 dan FC saja. `predict.py` menginisialisasi bagian ResNet-50 lainnya dengan bobot ImageNet yang sama jenisnya seperti saat training, lalu memuat bobot checkpoint. Pertama kali aplikasi melakukan prediksi, torchvision dapat mengunduh bobot ResNet-50 ImageNet; koneksi internet diperlukan.

## 3. Preprocessing inferensi
- S1/S2: resize 224×224, ToTensor, normalisasi ImageNet.
- S3: resize 224×224, CLAHE LAB (clipLimit=2.0, tileGridSize=8×8), ToTensor, normalisasi ImageNet.
- Augmentasi acak tidak diterapkan pada citra inferensi.

## 4. Catatan interpretasi
Dashboard membedakan ringkasan metrik rerata tiga seed dari prediksi satu checkpoint. Confidence softmax bukan kepastian biologis. Model mengklasifikasikan patch sesuai dua label dataset, bukan mendeteksi area atau tingkat keparahan pemutihan.
