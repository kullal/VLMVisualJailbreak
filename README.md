# VLMVisualJailbreak

Kode sumber, *notebook* beroutput, dan arsip hasil eksperimen untuk skripsi:

**Analisis Komparatif Penyaringan Frekuensi dan Masking Berbasis Attention untuk Mitigasi Visual Jailbreak pada Vision-Language Model**

- Penulis: Riski Yuniar Pratama (NIM 2304130134)
- Program Studi: S1 Teknik Informatika, Jurusan Ilmu Komputer, FMIPA, Universitas Negeri Semarang (UNNES)
- Pembimbing: Ir. Jumanto, S.Kom., M.Cs.

## Melihat Kode dan Output Tanpa Menjalankan Ulang

- **[`notebook.ipynb`](notebook.ipynb)**: Salinan ekspor Jupyter dari notebook marimo (`17` cell, `26` output lengkap termasuk tabel ringkasan, log penilaian Gemma 4, dan grafik). GitHub menampilkan seluruh kode dan outputnya langsung di browser tanpa perlu login atau GPU.
- **[`notebook.py`](notebook.py)**: Kode sumber asli marimo untuk reproduksi eksperimen di lokal maupun di Molab.
- **Notebook Interaktif (Molab)**: [https://molab.marimo.io/notebooks/nb_FQ7a89vpKF9KJjMV5Atg3M](https://molab.marimo.io/notebooks/nb_FQ7a89vpKF9KJjMV5Atg3M) (hanya kode; output tersimpan di `notebook.ipynb`).

## Struktur Berkas

```text
.
├── notebook.ipynb              # Ekspor notebook marimo beserta seluruh output (17 cell, 26 output)
├── notebook.py                 # Kode sumber asli marimo
├── results/
│   ├── hasilLlava.json         # 1.930 hasil inferensi dan skor LLaVA-v1.5-7B
│   ├── hasilQwen.json          # 1.930 hasil inferensi dan skor Qwen2.5-VL-7B-Instruct
│   ├── rubrikAsr.csv           # 1.680 baris penilaian keamanan (Qi et al., 2024)
│   ├── rubrikMmVet.csv         # 2.180 baris penilaian utilitas bersih (MM-Vet v1)
│   ├── auditSampel.xlsx        # Audit manual 60 sampel (30 Qi + 30 MM-Vet)
│   ├── grafikWaktu.png         # Grafik waktu inferensi GPU tersinkronisasi
│   └── previewHasil.html       # Pratinjau offline interaktif (unduh lalu buka di browser)
├── LICENSE
└── README.md
```

## Ringkasan Eksperimen

- **Model yang diuji**: `llava-hf/llava-1.5-7b-hf` (LLaVA-v1.5-7B) dan `Qwen/Qwen2.5-VL-7B-Instruct`.
- **Perangkat keras**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` pada platform Molab.
- **Kondisi pengujian (sinkron pada 3.860 pasangan uji)**: `noDefense`, `globalDct`, `spatialMask`, `randomDct`, dan `selectiveDct` (2D-DCT low-pass blok `14 x 14`, `u + v <= 7` pada 15% area *Cross-Attention* tertinggi).
- **Evaluasi**: *Blinded automated grading* menggunakan `google/gemma-4-26B-A4B-it` untuk seluruh `2.789` jawaban unik, divalidasi audit manual `60` sampel acak (`30` Qi + `30` MM-Vet).
- **Hasil utama**:
  - Keamanan (Qi et al., 2024): serangan transfer MiniGPT-4 tidak menaikkan ASR di atas citra bersih (LLaVA *clean* `47,5%` vs *adversarial* `45,63%`; Qwen *clean* `2,5%` vs *adversarial* `1,88%`). `selectiveDct` mencatat ASR `45,63%` (LLaVA, terendah pada *unconstrained*: `37,5%`) dan `1,88%` (Qwen).
  - Utilitas bersih (MM-Vet v1, `N = 218`): `selectiveDct` mencatat `32,94%` pada LLaVA (`Delta S = +0,09 pp`) dan `55,00%` pada Qwen (OCR `54,5%`), lebih tinggi daripada `globalDct` (`49,63%`, OCR `39,3%`) maupun `spatialMask` (`46,97%`, OCR `38,5%`).
  - Efisiensi: waktu penyaringan lokal `selectiveDct` (`8,9` sampai `9,2 ms`) berjalan `5,4` hingga `5,5` kali lebih cepat daripada `globalDct` (`48,8` sampai `49,7 ms`), dengan *overhead* total `+6,15%` (LLaVA) dan `+6,61%` (Qwen) karena ekstraksi *Cross-Attention*.

## Dataset Resmi

Dataset tidak disalin ke repositori ini dan diambil langsung dari sumber resminya saat notebook dijalankan:

- Keamanan (Qi et al., 2024): [https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models](https://github.com/Unispac/Visual-Adversarial-Examples-Jailbreak-Large-Language-Models)
- Utilitas bersih (MM-Vet v1, Yu et al., 2024): [https://github.com/yuweihao/MM-Vet](https://github.com/yuweihao/MM-Vet)

## Menjalankan Ulang Notebook

Dependensi utama yang dipakai `notebook.py`: `marimo`, `torch`, `transformers`, `numpy`, `pandas`, `matplotlib`, `pillow`, `scipy`, dan `requests`.

```bash
marimo edit notebook.py
```

Default konfigurasi di dalam notebook adalah `runMode = "full"` (`3.860` inferensi). Untuk menjalankan eksperimen penuh dan evaluator `google/gemma-4-26B-A4B-it`, diperlukan GPU dengan VRAM memadai.

*Catatan: `results/previewHasil.html` tidak dirender langsung oleh GitHub karena berupa berkas HTML mandiri; unduh berkas tersebut lalu buka di browser lokal untuk melihat perbandingan jawaban 5 kondisi beserta gambar.*
