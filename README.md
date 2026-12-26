# FreshScan GPT

Aplikasi yang menebak jenis buah atau sayur dari sebuah foto, lalu menilai apakah kondisinya segar atau busuk. Ada juga fitur chat tentang cara penyimpanan.

*An app that identifies a fruit or vegetable from a photo and tells whether it is fresh or rotten. ResNet-50 reaches 97.00% accuracy on 2,567 test images after removing test photos that also had copies in the training data.*

![Tampilan aplikasi: foto dua apel dinilai busuk dengan keyakinan 99,7%](gambar/aplikasi.png)

## Masalah

Sortir buah dan sayur secara manual lambat, dan hasilnya bergantung pada orang yang memeriksa. Proyek ini mencoba melakukannya dari foto, dengan 44 kelas: 22 label jenis, masing-masing segar dan busuk. Grape dan Grapes adalah dua label terpisah di dataset aslinya.

## Hasil

| Model | Gambar uji | Akurasi | Macro F1 |
|---|---|---|---|
| **ResNet-50, tanpa salinan** | 2.567 (30 kelas) | **97,00%** (77 salah) | **0,97** |
| CNN dari nol, tanpa salinan | 2.567 (30 kelas) | 89,64% (266 salah) | 0,89 |
| ResNet-50, semua gambar uji | 8.043 (44 kelas) | 98,60% (113 salah) | 0,99 |
| CNN dari nol, semua gambar uji | 8.043 (44 kelas) | 95,04% (399 salah) | 0,96 |

Interval kepercayaan 95% untuk hasil utama adalah 96,27% sampai 97,59%. Kelas terlemahnya kentang busuk, dengan F1 0,87.

### Kenapa ada dua angka

Awalnya saya mendapat 98,60%. Setelah diperiksa, angka itu terlalu optimis karena ada **kebocoran data**: 5.476 dari 8.043 gambar uji (68%) punya salinan di data latih.

Dataset ini berisi foto yang sama dalam beberapa versi, contohnya `foto.jpg` dan `rotated_by_15_foto.jpg`, dan juga foto yang dijepret beruntun. Saya membagi data secara acak per gambar, sehingga satu versi bisa masuk data latih dan versi lainnya masuk data uji. Jadi, model sudah pernah melihat fotonya.

Untuk menghitung ulang, saya membuang gambar uji yang punya salinan menurut nama berkas (3.061) atau menurut isi gambar (2.415, kemiripan 0,97 ke atas), lalu menguji ulang model yang sama. CNN turun jauh lebih banyak daripada ResNet-50, dari 95,04% ke 89,64%. Rinciannya ada di [`evaluasi/log.txt`](evaluasi/log.txt).

## Pendekatan

- **Data:** 53.616 gambar, dibagi 70/15/15 secara stratified dengan seed 42.
- **Pembanding:** CNN lima blok konvolusi yang dilatih dari nol.
- **Model utama:** ResNet-50 dengan bobot ImageNet. Yang pertama dilatih hanya bagian klasifikasinya, lalu blok terakhir (`layer4`) ikut dilatih dengan learning rate lebih kecil.
- **Kelas tidak seimbang:** jumlah gambar per kelas berkisar dari 51 sampai 6.140, sehingga dipakai focal loss dengan bobot kelas.
- **Pemeriksaan model:** Grad-CAM untuk melihat bagian foto yang memengaruhi tebakan.
- **Chat:** Phi-2 dengan adapter LoRA (r=4) yang dilatih dari teks paper pertanian. Kalau modelnya tidak dimuat, aplikasi memakai jawaban template dan menandainya.

## Batasan

- **Cakupan uji.** Setelah salinan dibuang, 14 dari 44 kelas tidak punya gambar uji lagi, jadi 97,00% tidak mewakili kelas tersebut. Foto benda yang sama dari sudut lain mungkin juga masih tersisa.
- **Model belum dilatih ulang.** Data validasi juga berisi salinan. Perbaikan yang benar adalah membagi data per foto asli, lalu melatih ulang.
- **Belum diuji di luar dataset,** contohnya dengan foto dari pasar atau dapur sendiri.
- **Skor kesegaran bukan ukuran kematangan.** Skor 0 sampai 100 berasal dari keyakinan model. Status "Moderate" berarti model ragu, karena data latihnya hanya punya label segar dan busuk.
- **Mutu jawaban chat belum dievaluasi.** Belum ada pengujian dengan pertanyaan terpisah atau perbandingan dengan Phi-2 asli. Notebook pelatihan Phi-2 juga belum ada di repo ini.
- Hasilnya tidak boleh dijadikan satu-satunya dasar untuk memutuskan makanan aman dimakan.

## Cara menjalankan

Butuh Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
```

Unduh `model_freshness_resnet50.pth` dari halaman [Releases](../../releases), taruh di folder `models/`, lalu:

```bash
python app.py
```

Buka http://localhost:7860.

**Chat dengan Phi-2 (opsional).** Jalankan `pip install -r requirements-chat.txt`, lalu ekstrak `phi2-lora.zip` dari Releases ke `models/`. Pesan pertama akan mengunduh model dasar Phi-2, sekitar 5 GB.

**Melatih ulang.** Unduh dataset Freshness44, taruh 44 folder kelasnya di `dataset/`, lalu jalankan notebook di folder `notebooks/`. Pelatihan aslinya memakai GPU dan butuh sekitar 2 sampai 3 jam per model.

**Menghitung ulang akurasi.** Dengan dataset dan kedua model di tempatnya, jalankan `python evaluasi/hitung_ulang.py`.

### Yang sudah dan belum diuji

| Bagian | Status |
|---|---|
| Pemindai foto dan chat template | Sudah dijalankan di Linux, CPU, Python 3.13, torch 2.16, gradio 6.34 |
| Kedua notebook | Urutan selnya sudah dijalankan sampai selesai dengan data tiruan kecil, 1 epoch per tahap, dan tanpa bobot ImageNet |
| `hitung_ulang.py` | Baru dijalankan dengan data tiruan kecil. Angka di `log.txt` berasal dari langkah yang sama lewat onnxruntime, dengan model dan dataset lengkap |
| Chat dengan Phi-2 | Belum diuji ulang untuk repo ini |

## Struktur

```
app.py                  aplikasi Gradio: pemindai foto dan chat
notebooks/              pelatihan CNN dari nol dan ResNet-50, beserta keluaran aslinya
evaluasi/               skrip dan log hitung ulang tanpa salinan
models/                 tempat berkas model (diunduh dari Releases)
requirements.txt        kebutuhan aplikasi, notebook, dan evaluasi
requirements-chat.txt   tambahan untuk chat dengan Phi-2
```

Keluaran notebook masih menampilkan angka 98,60% dan 95,04% karena dibuat sebelum kebocoran data ditemukan. Foto dataset di dalam keluaran itu sudah dihapus.

## Peran saya

Ini proyek kelompok empat orang untuk mata kuliah NLP dan Computer Vision, semester 4. Saya, Thomas Wiranata Putra, mengerjakan kode di repo ini: pelatihan dan evaluasi model, serta aplikasinya. Repo ini dibagikan dengan persetujuan anggota kelompok.

## Sumber data dan lisensi

- **Dataset:** [Freshness44](https://www.kaggle.com/datasets/siavash93/freshness44), dijelaskan di Esfandiari Fard dkk., *Sensors* 2025, 25(19), 5955, [doi:10.3390/s25195955](https://doi.org/10.3390/s25195955). Dataset tidak disertakan di sini. Periksa lisensinya di Kaggle sebelum dipakai. Foto apel di gambar aplikasi berasal dari dataset ini.
- **Model dasar chat:** [microsoft/phi-2](https://huggingface.co/microsoft/phi-2), lisensi MIT.
- **Kode:** belum diberi lisensi terbuka. Silakan dibaca, dan hubungi saya kalau ingin memakainya.
