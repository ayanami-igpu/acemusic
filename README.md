<div align="center">

# 🎵 ACE Music V1 Flash

**Deskripsi musik + lirik → lagu lengkap, streaming real-time.**
Model merencanakan lagu, menulis partitur (ABC) bila perlu, lalu menghasilkan audio — kamu sudah bisa mendengarnya selagi sisanya dibuat.

[![Open in Colab](https://img.shields.io/badge/Open%20in-Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ayanami-igpu/acemusic/blob/main/acemusic_colab.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-F97316?style=flat-square&logo=gradio&logoColor=white)](#)

</div>

---

## ✨ Fitur

- **Streaming Studio** — dengarkan lagu saat masih dibuat, batalkan kapan saja, riwayat sesi, pencarian, upload/rekam referensi, tampilan plan & score, unduh **MP3 / FLAC**.
- **Covers** — upload lagu, hasilnya mempertahankan melodi dan chord aslinya (maks. 240 detik). Ditranskripsi oleh [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) (CC BY-NC 4.0, **non-komersial**).
- **Workflow canvas** — graf `deskripsi + lirik → ACE Music → lagu` dengan operator `ace_music_compose`.
- **API** — endpoint `compose` untuk output MP3/FLAC akhir.

## 🚀 Jalankan di Google Colab

1. Klik badge **Open in Google Colab** di atas.
2. Ganti runtime ke **GPU** (L4 / A100 disarankan; T4 tidak mendukung bf16).
3. *(Opsional)* Tambahkan secret `HF_TOKEN` di tab 🔑 **Secrets** jika repo model private/gated.
4. Jalankan 2 sel dari atas ke bawah. Sel kedua menampilkan URL publik; buka `/studio` di URL itu.

Jika ada error, lihat isi `/content/app.log` (sel opsional "Lihat log app").

## 💻 Jalankan lokal

```bash
git clone https://github.com/ayanami-igpu/acemusic.git
cd acemusic
sudo apt install ffmpeg          # atau sesuai OS
pip install -r requirements.txt
python app.py                    # http://localhost:7860
```

Model diunduh otomatis dari Hugging Face saat pertama kali jalan.

## 🌐 Endpoint

| Path | Isi |
| --- | --- |
| `/` | Landing + composer |
| `/studio` | Streaming Studio (SSE `studio_stream` v2, Web Audio) |
| `/workflow` | Workflow canvas |

## ⚙️ Pengaturan

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `HF_TOKEN` | | Token untuk membaca repo model selama masih private |
| `ACEMUSIC_REPOSITORY` | `ACE-Music/ACE-Music-V1-Flash` | Repo model |
| `ACEMUSIC_LM` | `lm-int4` | Folder LM: `lm`, `lm-int8`, atau `lm-int4` |
| `ACEMUSIC_LM_BACKEND` | `nanovllm` | `nanovllm`, atau `transformers` sebagai baseline portabel |
| `ACEMUSIC_MODELS` | | Folder lokal berisi model, menggantikan download |
| `ACEMUSIC_SHEETSAGE2` | | Folder lokal berisi `SheetSage2/` dan `MERT-v2-FullSong/` |
| `ACEMUSIC_EMBED_HOSTS` | `acemusic.ai` | Situs (beserta subdomain) yang boleh meng-embed halaman ini tanpa header/footer/badge |
| `PORT` | `7860` | Port server |

## 🧩 Struktur

```
app.py            Server Gradio + Studio + Workflow
runner.py         Memuat dan menjalankan model
acemusic/         Runtime ACE Music (LM, DiT, audio decoder, cover)
studio*.html/js   Frontend Studio
workflow.*        Workflow canvas
acemusic_colab.ipynb  Notebook Colab
```

## 🔌 Embedding

```html
<iframe src="https://akhaliq-flash-demo.hf.space/" style="width:100%;height:1100px;border:0" allow="autoplay"></iframe>
```

Saat di-embed oleh situs di `ACEMUSIC_EMBED_HOSTS`, header, footer Gradio, dan badge Hugging Face disembunyikan. Situs lain dan huggingface.co menampilkan semuanya. Gaya CSS dibatasi di dalam kontainer (awalan `ace-`) dan tidak menyentuh `<body>`/`:root` halaman induk.

Di ZeroGPU, waktu GPU pengunjung dihitung ke akun Hugging Face mereka bila login; jika tidak, memakai kuota IP yang lebih kecil.

## 📝 Catatan

- Runtime di Space: LM pada PyTorch captured-graph 4-bit, DiT dan audio decoder di PyTorch. SheetSage2 butuh Transformers 4.45, jadi berjalan di environment terpisah yang dibuat saat pertama kali fitur cover dipakai.
- Checkpoint DiT saat ini punya 18 tensor `refiner_*` tanpa forward pass di runtime publik. `acemusic/backend/pytorch/dit.py` mengabaikan persis key tersebut dengan peringatan, dan tetap strict untuk tensor lain.
- Integrasi Server/Studio/Workflow ada di `app.py`, `studio.html`, `studio_pro.html`, `workflow.html`, `workflow.json`. Runtime `acemusic/` berasal dari implementasi Flash resmi ([ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)).
