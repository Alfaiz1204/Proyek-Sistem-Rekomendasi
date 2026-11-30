# Cold-Start Materi Pembelajaran pada LMS dengan Bounded Content-Embedding Adaptation

Reproduksi metode **"Let It Go? Not Quite: Addressing Item Cold Start in Sequential
Recommendations with Content-Based Initialization"**
(Pembek, Fatkulin, Klenitskiy, Vasilev — RecSys '25, hlm. 626–631, DOI `10.1145/3705328.3748038`),
diterapkan ke domain **Learning Management System** dengan dataset **MOOCCubeX**
(XuetangX / Tsinghua KEG).

Ruang lingkupnya reproduksi: metode, preprocessing, protokol evaluasi, dan keempat
analisis paper (Tabel 2, Gambar 3, 4, 5) dijalankan ulang apa adanya pada domain baru.
Tidak ada modifikasi metode yang diusulkan.

## Inti metode

Embedding item SASRec diinisialisasi dari embedding konten `c_i`, lalu `c_i` dibekukan
dan yang dilatih hanya vektor koreksi `d_i` dengan norm dibatasi:

```
e_i = c_i + d_i ,   ‖c_i‖ = 1 ,   ‖d_i‖ ≤ δ_max
```

Batas itu menjamin `cos(c_i, e_i) ≥ √(1 − δ_max²)`; pada `δ_max = 0,5` cosine
similarity minimumnya 0,87. Item cold tetap berada tepat di `c_i`, jadi hidup di ruang
representasi yang sama dengan item warm dan bisa direkomendasikan tanpa merusak performa
item warm.

## Hasil ringkas

NDCG@10 pada δ_max = 0,5, nilai yang dipakai paper, rata-rata 5 seed:

| Model | Cold GT | Warm GT | Total |
|---|---|---|---|
| Content-based KNN | 0,1327 | 0,1426 | 0,1394 |
| SASRec | 0,0000 | 0,5509 | 0,3697 |
| SASRec + content init | 0,3678 | 0,5860 | 0,5143 |
| SASRec + trainable delta | **0,3803** | **0,5880** | **0,5197** |

Klaim inti paper bertahan di domain LMS: cold naik signifikan (bootstrap berpasangan,
CI 95% [+0,0061, +0,0191]), warm tidak bergerak, total naik tipis. Sweep `δ_max`
menghasilkan bentuk kurva yang sama dengan Gambar 3 paper, dengan puncak metrik total
bergeser ke `δ_max = 0,2`.

Pembahasan lengkap beserta keterbatasannya ada di [results/TEMUAN.md](results/TEMUAN.md).

## Prasyarat

Wajib Python 3.10 64-bit. Python 3.8 32-bit yang ada di PATH tidak bisa dipakai: torch
tidak tersedia untuk Windows 32-bit dan batas memori prosesnya tidak cukup.

```powershell
$PY = "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
& $PY -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $PY -m pip install -r requirements.txt   # kalau pindah mesin
```

## Data

Unduh dari MOOCCubeX (`https://lfs.aminer.cn/misc/moocdata/data/mooccube2/`) ke
`data/raw/mooccubex/`. Hanya dua berkas yang dipakai:

| Berkas | Ukuran | Isi |
|---|---|---|
| `entities/course.json` | 44,6 MB | `id`, `name`, `field`, `about`, `resource[].titles`, `chapter` |
| `relations/user-video.json` | 3,18 GB | sequence per user, `local_start_time`, `start_point`, `end_point`, `speed` |

Keduanya berformat **JSON Lines** (satu objek per baris), bukan satu array JSON besar.
Berkas lain di MOOCCubeX, termasuk `prerequisites/`, tidak diperlukan.

Dua kendala cakupan yang perlu diketahui sebelum membaca angka hasil:

- `course.json` hanya memuat metadata untuk **17.902 video**, sebagian kecil dari katalog
  XuetangX. `entities/video.json` tidak bisa menambal ini: berkas itu berkunci `ccid`
  (hash), bukan `V_xxx`, dan MOOCCubeX tidak menyediakan tabel pemetaannya.
- Dari 310.360 user, hanya **6.901 (2,2%)** yang punya minimal 5 tontonan sungguhan pada
  video bermetadata. Itu praktis seluruh populasi yang bisa dipakai, jadi menaikkan
  `n_users` tidak menambah data.

## Menjalankan pipeline

```powershell
powershell -ExecutionPolicy Bypass -File run_pipeline.ps1
```

Sekitar 25 menit di RTX 4050, termasuk pemilihan `δ_max` terbaik otomatis dari hasil
sweep. Aman diulang: tiap tahap menimpa luarannya, bukan menumpuk.

Kalau mau per tahap:

```powershell
$PY = "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
cd src

& $PY build_content.py --texts-only --items-from nonexistent  # 0. teks semua video
& $PY prepare_sequences.py                                    # 1. sampling user
& $PY build_content.py                                        # 2. encode E5 + PCA
& $PY smoke_test.py                                           # 3. uji rantai kode
& $PY run_all.py --rebuild-splits                             # 4. Tabel 2, δ=0,5
& $PY sweep_delta.py                                          # 5. Gambar 3
& $PY run_all.py --max-delta-norm 0.2 --tag _terbaik          # 6. Tabel 2, δ terbaik
& $PY analysis.py --max-delta-norm 0.2                        # 7. Gambar 4 dan 5
& $PY plots.py                                                #    render grafik
& $PY case_study.py --max-delta-norm 0.2                      # 8. studi kasus satu user
```

**Langkah 0 tidak boleh dilewati.** Daftar video bermetadata dipakai langkah 1 untuk
menyaring sebelum user disampel. Kalau user disampel dulu lalu kontennya disaring,
sebagian besar interaksi rontok dan sequence-nya jadi bolong; dengan penyaringan di
depan, user yang disampel adalah user yang riwayatnya memang tercakup.

## Struktur kode

| Berkas | Peran |
|---|---|
| `src/config.py` | Seluruh hyperparameter dan path |
| `src/prepare_sequences.py` | Streaming JSONL 3,18 GB, filter durasi, reservoir sampling user |
| `src/build_content.py` | Teks konten → E5 → standardisasi → PCA → L2-normalize |
| `src/data.py` | Global temporal split, k-core, penentuan item cold, Dataset PyTorch |
| `src/models.py` | SASRec + tiga mode embedding (`random`, `content_init`, `delta`) |
| `src/metrics.py` | HR@K, NDCG@K, dan bootstrap selisih antar model |
| `src/baselines.py` | Content-based KNN, tanpa training |
| `src/train.py` | Training satu kombinasi (mode, seed) + early stopping |
| `src/run_all.py` | 4 model × 5 seed → tabel hasil + uji bootstrap |
| `src/sweep_delta.py` | Sweep `δ_max` (Gambar 3) |
| `src/analysis.py` | Data Gambar 4 dan 5 |
| `src/plots.py` | Render Gambar 3, 4, 5 jadi PNG |
| `src/case_study.py` | Satu user test diikuti dari input sampai nilai metriknya |
| `src/smoke_test.py` | Uji seluruh rantai kode dengan data sintetis |

## Model yang dibandingkan

Keempatnya mengikuti Bagian 4.2.1 paper.

| Mode | Keterangan | Item cold saat inferensi |
|---|---|---|
| `content_knn` | Rata-rata embedding konten riwayat user, cosine similarity. Tanpa training. | Dipakai; kuat di cold, lemah di warm |
| `random` | SASRec standar, embedding acak | Dilarang muncul: tidak ada representasi terlatih |
| `content_init` | Embedding diinisialisasi dari konten, item warm di-fine-tune penuh | Tetap di `c_i` |
| `delta` | **Usulan paper** — konten beku + koreksi ber-norm terbatas | Tetap di `c_i` |

## Keputusan metodologis yang penting

**Item cold tidak pernah menerima gradien, di mode apa pun.** Paper menyatakannya
eksplisit di Bagian 3.2: *"For cold items, these representations can be used as-is during
inference, while for warm items, they can be fine-tuned along with other parts of the
model during training."* Karena loss-nya full cross-entropy atas seluruh katalog, item
cold akan ikut jadi negative sample kalau tidak dikecualikan, sehingga skornya ditekan
setiap batch. Di `train.py` item cold dikeluarkan dari penyebut softmax, dan
`delta_norm_max_cold` dicatat tiap run sebagai bukti nilainya tepat nol.

**Batas norm diterapkan sebagai proyeksi setelah `opt.step()`, bukan rescale di dalam
`forward`.** Paper menyebut *clip*. Kalau rescale-nya ikut masuk graph autograd, gradien
terhadap `d_i` jadi murni tangensial begitu normnya melewati batas, sehingga `‖d_i‖`
hanya bisa tumbuh dan item yang sekali mentok terkunci di batas sampai training selesai.

**Tontonan di bawah 60 detik dibuang.** Median tontonan di MOOCCubeX hanya 5 detik dan
82% interaksi di bawah 10 detik, jadi tanpa ambang ini sebagian besar "interaksi"
sebenarnya klik yang langsung ditinggalkan. Paper menyaring hal yang sama di datasetnya
(Zvuk > 60 detik, Beauty rating ≥ 4, Bagian 4.1.1). Durasinya dijumlahkan dari
`start_point`/`end_point` tiap segmen. Ambangnya diatur di `DataConfig.min_watch_seconds`.

**Item cold ditentukan oleh split temporal, bukan sampling acak.** Interaksi dipotong di
kuantil 90% dari seluruh timestamp; item cold adalah video yang hanya muncul setelah
batas itu. Kalau interaksi dibuang acak lalu disebut cold, model sudah pernah melihat
item tersebut saat training dan angka cold-start-nya palsu.

**k-core hanya diterapkan pada data train/validation.** Kalau ikut diterapkan ke data
test, item cold justru terbuang, padahal item itulah objek penelitiannya.

**Teks MOOCCubeX berbahasa Mandarin**, jadi dipakai `intfloat/multilingual-e5-base`.
E5 versi bahasa Inggris tidak menghasilkan representasi yang bermakna di sini.

## Penyimpangan dari paper

Empat hal yang berbeda dan perlu disebut saat melaporkan hasil:

1. **Dataset berbeda.** Paper memakai Amazon-M2, Beauty, dan Zvuk; di sini MOOCCubeX.
   Jadi ini penerapan lintas-domain, bukan replikasi angka paper.
2. **Encoder multilingual.** `multilingual-e5-base`, bukan E5 bahasa Inggris, karena
   teks sumbernya Mandarin.
3. **Item yang sudah ditonton dibuang dari kandidat saat evaluasi.** Paper tidak menyebut
   hal ini. Perlakuannya seragam untuk keempat model sehingga perbandingan antar model
   tetap setara, tapi angka absolutnya tidak bisa langsung disandingkan dengan Tabel 2
   paper.
4. **`δ_max` dipilih dari metrik test, bukan validation.** Target validation seluruhnya
   item warm sehingga tidak bisa dipakai memilih `δ_max` yang baik untuk cold. Paper
   membaca Gambar 3-nya dengan cara yang sama, tapi keterbatasan ini tidak dibahas di
   sana.

## Catatan performa

GPU acuan: RTX 4050 Laptop, 6 GB VRAM.

- Full cross-entropy dihitung hanya pada posisi non-padding, memangkas VRAM sekitar
  setengah dibanding menghitung seluruh posisi.
- `amp=True` memakai autocast bf16 (didukung Ada Lovelace).
- Kalau kehabisan VRAM: turunkan `--batch-size` ke 64, atau `max_len` ke 32 di `config.py`.

## Luaran

| Berkas | Isi |
|---|---|
| `results/TEMUAN.md` | Pembahasan hasil dan keterbatasannya |
| `results/studi_kasus.md` | Satu user: riwayat, skor, top-10 tiap model, HR dan NDCG-nya |
| `results/table2.md` | Tabel 2 pada δ_max = 0,5, mean ± std atas 5 seed, plus uji bootstrap |
| `results/table2_terbaik.md` | Tabel 2 pada δ_max = 0,2 |
| `results/delta_sweep.csv` | Sweep δ_max dengan kolom acuan `ref_ci_*` |
| `results/fig4_*.csv`, `fig5_*.csv` | Data Gambar 4 dan 5 |
| `results/fig3_delta_sweep.png` | Gambar 3 |
| `results/fig4_input_warm.png` | Gambar 4 |
| `results/fig5_gt_frequency.png` | Gambar 5 |
| `results/all_runs*.json` | Metrik mentah tiap run dan hasil bootstrap |
| `results/arsip_prafilter_durasi/` | Ablasi: hasil tanpa filter durasi tonton |
