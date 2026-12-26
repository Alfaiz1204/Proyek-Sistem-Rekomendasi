# Naskah presentasi — 28 slide, sekitar 35 menit

Untuk dipindahkan ke Canva. Tiap slide berisi: judul, isi yang ditaruh di slide,
dan catatan pembicara yang tidak ditampilkan.

Benang merahnya satu user: **U_7139166**, mahasiswa course *Dasar Perancangan Mesin*
(机械设计基础). Dia muncul dari slide 8 sampai slide 23, jadi penonton mengikuti satu
contoh yang sama dari input sampai angka evaluasi. Sumber angkanya
`results/studi_kasus.md`, `results/table2.md`, dan `results/delta_sweep.csv`.

Pembagian waktu kasar: pembuka 4 menit, input dan preprocessing 10 menit,
perhitungan metode 8 menit, output 6 menit, evaluasi 8 menit, penutup 4 menit.

---

## 1. Judul

**Mengatasi Item Cold Start pada Rekomendasi Materi Kuliah**
Reproduksi *Let It Go? Not Quite* (Pembek et al., RecSys '25) pada MOOCCubeX

Nama anggota · NIM · tanggal

> **Catatan:** Sebut sejak awal bahwa ini reproduksi, bukan metode baru. Yang
> diuji: apakah klaim paper bertahan kalau dipindah dari e-commerce dan musik
> ke materi kuliah.

---

## 2. Masalah yang kami ambil

Tiap semester ada video baru masuk LMS.
Video itu belum pernah ditonton siapa pun.

Model rekomendasi sekuensial seperti SASRec **tidak punya embedding** untuk video
yang belum pernah muncul saat training, jadi video itu tidak akan pernah
direkomendasikan — sampai model dilatih ulang.

Di dataset kami, **26,3% video** berada dalam kondisi itu.
**32,9%** jawaban benar di data test adalah video semacam itu.

> **Catatan:** Tekankan angka 32,9%. Artinya sepertiga pertanyaan di ujian model
> ini mustahil dijawab SASRec biasa. Itu bukan kasus pinggiran.

---

## 3. Seperti apa kegagalannya

Seorang mahasiswa baru saja menonton tiga video berturut-turut dari Bab 15 Poros.
Video berikutnya yang dia tonton: video praktikum Bab 15 — video baru.

Rekomendasi SASRec untuk dia:

1. Berkomunikasi dengan orang tua dan guru — *Pelatihan Wali Kelas*
2. Kosakata inti CET-6 — *Bahasa Inggris CET-6*
3. Prinsip desain struktur transaksi — *Merger & Akuisisi*
4. Menerima dan konfirmasi pesanan — *Organisasi Distribusi*

> **Catatan:** Diamkan sebentar supaya penonton membaca sendiri. Ini bukan
> rekomendasi yang agak meleset, ini sama sekali tidak nyambung. Jangan jelaskan
> dulu kenapa — baru dijelaskan di slide 4.

---

## 4. Tiga jalan keluar, semuanya pincang

| Cara | Item baru | Item lama |
|---|---|---|
| Embedding acak | tidak bisa sama sekali | baik |
| Pakai embedding konten, bekukan semua | bisa | memburuk, model tidak bisa belajar |
| Inisialisasi dari konten lalu latih penuh | bisa, tapi melenceng | baik |

Masalah cara ketiga: setelah training, item lama sudah bergeser jauh dari
posisi awalnya, sementara item baru masih diam di tempat. Keduanya jadi tidak
sebanding lagi.

> **Catatan:** Analogi yang enak dipakai: semua item start dari satu peta. Item
> lama ikut latihan dan pindah kota, item baru tetap di titik awal. Waktu
> diadu, skornya tidak adil karena peta mereka sudah beda.

---

## 5. Usulan paper: beri ruang gerak, tapi dibatasi

```
e_i = c_i + d_i        ‖c_i‖ = 1        ‖d_i‖ ≤ δ_max
```

`c_i` embedding konten, dibekukan. `d_i` vektor koreksi, satu-satunya yang dilatih.

Karena normanya dibatasi, sudut simpangannya ikut terbatas:

```
cos(c_i, e_i) ≥ √(1 − δ_max²)
```

δ_max = 0,2 → item tidak akan menyimpang lebih dari cos 0,98 dari makna aslinya.

> **Catatan:** Inilah inti papernya, satu slide ini saja. `d_i` itu "boleh
> bergerak sejauh ini, tidak lebih". Item baru tidak pernah dilatih sehingga
> `d_i = 0` dan `e_i = c_i` — tetap berada di peta yang sama dengan item lama.

---

## 6. Data: MOOCCubeX

Dua berkas dari XuetangX, keduanya JSON Lines:

| Berkas | Ukuran | Dipakai untuk |
|---|---|---|
| `user-video.json` | 3,18 GB | urutan tontonan tiap user |
| `course.json` | 44,6 MB | judul video, bab, nama course |

Total 310.360 user. Yang terpakai 6.901.

> **Catatan:** Kalau ditanya kenapa cuma 2,2% user terpakai: `course.json` hanya
> memuat metadata 17.902 video, sebagian kecil katalog XuetangX. User yang
> riwayatnya tidak tercakup metadata harus dibuang supaya sequence-nya tidak
> bolong. Ini keterbatasan dataset, bukan pilihan kami.

---

## 7. Satu baris data mentah

```json
{"user_id": "U_7139166",
 "seq": [{"video_id": "V_6294391",
          "segment": [{"start_point": 130.0,
                       "end_point":   190.0,
                       "speed":       1.0,
                       "local_start_time": 1588431144}]},
         ...]}
```

`start_point` dan `end_point` menunjukkan **detik ke berapa** dari videonya yang
ditonton. Dua angka ini nanti menentukan apakah satu tontonan dihitung atau tidak.

> **Catatan:** Tunjuk `start_point`/`end_point`. Hampir semua orang melewatkan
> dua field ini dan menganggap semua baris adalah interaksi yang setara. Slide
> 10 menunjukkan kenapa itu salah.

---

## 8. Contoh input yang akan kita ikuti

User `U_7139166`, tujuh video, semuanya dari *Dasar Perancangan Mesin*:

| # | Judul |
|---|---|
| 1 | Bab 1 Pendahuluan / Pengantar praktikum |
| 2 | Bab 2 Diagram kinematik mekanisme bidang |
| 3 | Bab 6 Roda gigi & worm / 6-4 Bentuk kegagalan gigi |
| 4 | Bab 6 / 6-5 Perhitungan kekuatan kontak dan lentur gigi |
| 5 | **Bab 15 Poros / 15-2 Perancangan struktur poros** |
| 6 | **Bab 15 Poros / 15-3 Perhitungan kekuatan poros** |
| 7 | **Bab 15 Poros / 15-4 Perhitungan kekakuan poros** |

Jawaban benar: **Bab 15 Poros / Video bongkar-pasang sistem poros** — video baru,
0 kemunculan di data training.

> **Catatan:** Tunjuk tiga baris terakhir. Dia sedang mengerjakan Bab 15 berurutan
> 15-2, 15-3, 15-4. Video berikutnya praktikum Bab 15. Secara akal sehat ini
> gampang sekali ditebak — tapi videonya baru, jadi SASRec biasa tidak punya
> representasinya. Pegang slide ini, nanti kita kembali ke sini terus.
>
> **Kalau ditanya "ini data asli atau dibuat-buat":** user ini ada di
> `user-video.json` baris 18.801 dari 310.360. Durasi tontonannya 213–819 detik
> per video, jadi lolos ambang 60 detik semuanya. Judul videonya dari
> `course.json`, course `C_735197`, dan video jawaban tercatat `chapter=15.6`.
> Statusnya sebagai item cold bukan ditetapkan manual: batas split temporal ada
> di timestamp 1603623944, sedangkan video itu baru ditonton 1603849208 — lewat
> batas, jadi tidak pernah masuk data training. Empat video pertama user ini
> jatuh di periode train, empat terakhir di periode test.

---

## 9. Lima langkah preprocessing

```
course.json ─────────────► teks per video ─► E5 ─► PCA 128 ─► c_i
                                   │
user-video.json ─► filter durasi ──┴─► urutkan per waktu ─► split temporal
                                                                  │
                                                      train / validation / test
```

> **Catatan:** Jangan dibaca satu-satu. Cukup bilang: sisi kiri menghasilkan
> embedding konten, sisi kanan menghasilkan sequence. Tiga langkah berikutnya
> membahas yang penting saja.

---

## 10. Median tontonan cuma 5 detik

Distribusi durasi tonton atas 21,3 juta entri tontonan di `user-video.json`:

| Durasi | Porsi entri |
|---|---|
| ≤ 10 detik | **91,0%** |
| ≤ 60 detik | 93,9% |
| median | **5 detik** |

Lima detik dari video kuliah bukan menonton, itu salah klik.

Paper menyaring hal yang sama di datasetnya: Zvuk hanya lagu yang diputar > 60
detik, Beauty hanya review bintang ≥ 4. Kami pakai ambang 60 detik materi.

**194.537 → 67.151 interaksi.** Panjang sequence rata-rata 21,7 → 9,1.

> **Catatan:** Ini langkah yang paling mengubah data. Sebelum disaring, rata-rata
> sequence 21,7 — kelihatannya bagus, padahal sebagian besar isinya klik yang
> langsung ditinggalkan. Setelah disaring, 9,1, dan itu justru mirip dataset
> Beauty di paper yang 7,1.

---

## 11. Dari judul video jadi vektor

```
"视频：第15章 轴 / 15-3轴的强度计算。章节：15.3。课程：机械设计基础。..."
        ↓  multilingual-E5
   768 dimensi
        ↓  standardisasi per komponen
        ↓  PCA
   128 dimensi
        ↓  L2-normalize
   c_i , dengan ‖c_i‖ = 1
```

Pakai **multilingual**-E5 karena teks MOOCCubeX berbahasa Mandarin.

Urutan field menentukan: judul video ditaruh di depan, deskripsi course dipotong
120 karakter. Waktu kami coba sebaliknya, 45% item punya kembaran dengan cosine
di atas 0,99 — deskripsi course yang identik menenggelamkan judul videonya.

> **Catatan:** Tiga langkah standardisasi–PCA–L2 itu persis Bagian 4.1.3 paper,
> bukan karangan kami. Cerita 45% kembaran itu kesalahan nyata yang kami alami,
> boleh diceritakan kalau waktunya cukup.

---

## 12. Item cold ditentukan oleh waktu, bukan diacak

```
     seluruh interaksi, diurutkan waktu
     ├──────────────── 90% ───────────────┤──── 10% ────┤
                    TRAIN                      TEST
```

Item cold = video yang **hanya muncul di periode test**.

Kalau interaksi dibuang acak lalu disebut cold, modelnya sudah pernah melihat
video itu saat training dan angka cold-start-nya jadi palsu.

k-core k=3 hanya diterapkan ke data train. Kalau ikut diterapkan ke test, item
cold malah terbuang — padahal itu objek penelitiannya.

> **Catatan:** Ini pertanyaan yang kemungkinan besar ditanya dosen: "cold-nya
> ditentukan bagaimana?". Jawabannya di slide ini.

---

## 13. Data setelah preprocessing, dibanding dataset paper

| Dataset | User | Item | Interaksi | Panjang seq | Cold di GT |
|---|---|---|---|---|---|
| Amazon-M2 | 129.983 | 44.049 | 566.806 | 4,3 | 7% |
| Beauty | 21.029 | 11.733 | 149.147 | 7,1 | 25% |
| Zvuk | 9.076 | 131.085 | 3.236.653 | 356,6 | 13% |
| **MOOCCubeX** | **6.901** | **5.395** | **67.151** | **9,1** | **32,9%** |

Katalog kami paling kecil, tapi porsi cold-nya paling besar.

> **Catatan:** Dua hal yang perlu disebut. Pertama, beban cold-start kami paling
> berat dari keempatnya. Kedua, katalog kami paling kecil — ini penting waktu
> nanti membandingkan angka absolut, karena me-ranking dari 5.395 kandidat jauh
> lebih mudah daripada dari 131.085.

---

## 14. Bagaimana skor dihitung

```
[v₁ v₂ ... v₇]  ─► SASRec (2 blok transformer) ─►  h_u ∈ R¹²⁸
                                                     │
      skor(u, i) = h_u · e_i   untuk seluruh 5.395 item
                                                     │
                                            urutkan, ambil 10 teratas
```

Untuk user kita: `‖h_u‖ = 18,229`

> **Catatan:** Ini SASRec standar, tidak ada yang diubah. Yang diubah paper cuma
> bagaimana `e_i` dibentuk. Semua perbedaan antar ketiga model ada di `e_i`.

---

## 15. `e_i` untuk video baru

Video jawaban benar, *Bab 15 / bongkar-pasang poros*:

```
‖d_i‖ = 0,0  (tepat nol — tidak pernah menerima gradien)

e_i = c_i + 0 = c_i

skor = h_u · c_i = 12,901
```

Model memberi skor pada video yang belum pernah dilihatnya, memakai embedding
konten apa adanya.

> **Catatan:** Inilah inti kenapa metodenya bekerja. Item baru tidak dilatih,
> jadi koreksinya nol, jadi dia tetap berada di posisi konten aslinya — satu
> peta dengan item lama. Angka 0,0 itu bukan pembulatan, memang tepat nol.

---

## 16. `e_i` untuk video lama

Video terpopuler di data train (210 kemunculan):

```
‖d_i‖     = 0,2000      ← mentok di batas δ_max
cos(c_i, e_i) = 0,9826
batas teoretis √(1 − 0,2²) = 0,9798
```

0,9826 ≥ 0,9798. Jaminannya terpenuhi.

> **Catatan:** Video yang sering ditonton memakai habis jatah geraknya, mentok di
> 0,2 — model memang ingin menggeser lebih jauh tapi tidak diizinkan. Dan
> walaupun mentok, maknanya masih 98% sama dengan embedding kontennya. Itu
> jaminan matematis dari slide 5, dan di sini kita buktikan angkanya cocok.

---

## 17. Satu aturan yang mudah dilanggar

Loss yang dipakai adalah full cross-entropy ke seluruh katalog. Artinya **setiap
item** ikut jadi pembanding di tiap batch, termasuk item cold.

Kalau item cold dibiarkan ikut, skornya ditekan terus menerus padahal dia tidak
pernah jadi jawaban yang benar. Hasilnya `d_i ≠ 0` dan video baru justru jadi
sulit muncul.

Kami mengalaminya. Setelah item cold dikeluarkan dari penyebut softmax, pada
data dan setelan yang sama persis (δ_max = 0,5):

| NDCG@10 item cold | |
|---|---|
| sebelum diperbaiki | 0,1197 |
| sesudah diperbaiki | **0,3759** |

Pada setelan itu, sebelum diperbaiki metode usulan **kalah** dari content init
yang 0,2316. Sesudah diperbaiki, menang.

> **Catatan:** Ini bagian yang paling layak diceritakan. Awalnya hasil kami
> menunjukkan metode usulan kalah dari baseline, dan kami hampir menyimpulkan
> rekomendasi δ 0,3–0,6 dari paper tidak berlaku di domain LMS. Ternyata bug.
> Paper memang menyatakannya di Bagian 3.2: embedding item cold dipakai apa
> adanya saat inferensi, hanya item warm yang di-fine-tune. Kami baru
> menyadarinya setelah memeriksa norma `d_i` item cold dan menemukan nilainya
> bukan nol. Angka di slide ini diambil dari dataset sebelum filter durasi,
> karena di situlah kedua versi pernah dijalankan berdampingan — arsipnya ada
> di `results/arsip_prafilter_durasi/`.

---

## 18. Keluaran SASRec biasa

Peringkat jawaban benar: **3971 dari 5395**

| # | Skor | Rekomendasi |
|---|---|---|
| 1 | 6,873 | Berkomunikasi dengan orang tua dan guru |
| 2 | 6,605 | Kosakata inti CET-6 |
| 3 | 5,978 | Prinsip desain struktur transaksi |
| 4 | 5,978 | Menerima dan konfirmasi pesanan |
| 5 | 5,894 | Menentukan alasan retur |

Tidak satu pun dari course yang benar.

> **Catatan:** Kembali ke slide 3, sekarang penonton sudah tahu kenapa. Video
> jawaban dilarang muncul karena embeddingnya tidak pernah dilatih, dan karena
> riwayat user ini banyak berisi video lain yang juga baru, state `h_u`-nya pun
> kacau.

---

## 19. Keluaran content init

Peringkat jawaban benar: **13** — meleset dari top-10

| # | Skor | Rekomendasi |
|---|---|---|
| 1 | 12,525 | Bab 6 / 6-1 Parameter dasar roda gigi dan worm |
| 2 | 12,166 | Bab 6 / 6-7 Roda gigi lurus involut |
| 3 | 11,989 | Bab 7 / 7-2 Perhitungan rasio transmisi |
| 4 | 11,900 | Bab 6 / Praktikum transmisi mekanik |
| 5 | 11,867 | Bab 5 / 5-2 Metode penyeimbangan |

Course-nya sudah benar. Babnya salah — semua Bab 5, 6, 7, padahal user ada di Bab 15.
Sepuluh-sepuluhnya video lama.

> **Catatan:** Ini kemajuan besar dibanding slide 18, course-nya sudah tepat.
> Tapi tidak satu pun video baru masuk sepuluh besar, dan jawaban yang benar
> terlempar ke peringkat 13.

---

## 20. Keluaran trainable delta

Peringkat jawaban benar: **3**

| # | Skor | Rekomendasi |
|---|---|---|
| 1 | 13,257 | Bab 7 / 7-2 Perhitungan rasio transmisi |
| 2 | 13,125 | Bab 6 / 6-1 Parameter dasar roda gigi |
| **3** | **12,901** | **Bab 15 Poros / Bongkar-pasang sistem poros** ← jawaban benar, video baru |
| 4 | 12,872 | Bab 6 / 6-6 Perhitungan kesetimbangan termal worm |
| 5 | 12,713 | Bab 6 / 6-7 Roda gigi lurus involut |
| 6 | 12,661 | Bab 13 Bantalan gelinding / 13-2 Kode bantalan — **video baru juga** |

> **Catatan:** Dua hal. Jawaban benar masuk peringkat 3. Dan di peringkat 6 ada
> satu lagi video baru yang ikut terangkat. Jadi metode ini bukan cuma
> menyelamatkan satu video, dia memang membuat video baru bisa bersaing.

---

## 21. Cara menilainya

Tiap sampel hanya punya satu jawaban benar, jadi rumusnya sederhana:

```
HR@10   = 1 jika peringkat ≤ 10, selain itu 0

NDCG@10 = 1 / log₂(peringkat + 1)  jika peringkat ≤ 10
        = 0                         selain itu
```

HR menjawab "masuk sepuluh besar atau tidak".
NDCG menambahkan "di urutan berapa" — makin atas makin besar nilainya.

> **Catatan:** Jelaskan kenapa butuh dua-duanya. HR tidak membedakan peringkat 1
> dan peringkat 10. NDCG membedakan. Karena hanya ada satu item relevan, DCG
> idealnya 1, jadi normalisasinya langsung hilang.

---

## 22. Hitung untuk kasus kita

| Model | Peringkat | HR@10 | NDCG@10 |
|---|---|---|---|
| SASRec | 3971 | 0 | 0 |
| SASRec + content init | 13 | 0 | 0 |
| SASRec + trainable delta | **3** | **1** | **1 / log₂(4) = 0,5000** |

Peringkat 13 nilainya nol, sama dengan peringkat 3971. Di luar sepuluh besar,
keduanya sama-sama tidak terlihat user.

> **Catatan:** Tulis `1/log₂(3+1) = 1/log₂4 = 1/2` di papan atau di slide saat
> menjelaskan. Angka 0,5 ini bulat, enak dipakai menerangkan. Tekankan juga
> bahwa peringkat 13 dan 3971 sama-sama nol — itu menjelaskan kenapa selisih
> content init dan trainable delta terlihat besar di metrik.

---

## 23. Dari satu user ke 511 user

NDCG@10, rata-rata 5 seed, δ_max = 0,5 (nilai yang dipakai paper):

| Model | Cold GT | Warm GT | Total |
|---|---|---|---|
| Content-based KNN | 0,1327 | 0,1426 | 0,1394 |
| SASRec | **0,0000** | 0,5509 | 0,3697 |
| SASRec + content init | 0,3678 | 0,5860 | 0,5143 |
| SASRec + trainable delta | **0,3803** | **0,5880** | **0,5197** |

Kolom cold SASRec tepat 0,0000 — bukan kebetulan angka, memang dilarang muncul.

> **Catatan:** Baris paling penting dua yang terakhir. Cold naik, warm tidak
> turun. Itu persis klaim paper: perbaikan di item cold tanpa mengorbankan item
> warm.

---

## 24. Apakah selisihnya nyata?

Selisih trainable delta terhadap content init, bootstrap berpasangan atas 511 user test:

| Bagian | Selisih | CI 95% | p |
|---|---|---|---|
| cold | +0,0125 | [+0,0061, +0,0191] | 0,0000 |
| warm | +0,0020 | [−0,0016, +0,0056] | 0,1447 |
| total | +0,0054 | [+0,0022, +0,0087] | 0,0004 |

Cold: selangnya tidak menyentuh nol → nyata.
Warm: selangnya melewati nol → tidak berubah, dan itu memang yang diinginkan.

> **Catatan:** Kalau ditanya kenapa pakai bootstrap: 168 sampel cold itu sedikit,
> dan standar deviasi antar seed tidak mengukur ketidakpastian antar user.
> Bootstrap mengambil ulang user test ribuan kali untuk melihat apakah
> selisihnya bertahan.

---

## 25. Berapa δ_max yang sebaiknya dipakai

[sisipkan `results/fig3_delta_sweep.png`]

| δ_max | Cold | Total |
|---|---|---|
| 0,05 | **0,4643** | 0,4969 |
| **0,20** | 0,4414 | **0,5371** |
| 0,50 | 0,3724 | 0,5179 |
| 0,90 | 0,3541 | 0,5126 |

δ terlalu kecil: item cold bagus, tapi model tidak punya ruang belajar dan total turun.
δ terlalu besar: embedding menjauh dari konten, item cold memburuk.

Paper menyarankan 0,3–0,6. Di data kami puncaknya di **0,2**.

> **Catatan:** Bentuk kurvanya sama persis dengan Gambar 3 paper, yang bergeser
> hanya letak puncaknya. Dugaan kami: urutan video di LMS ditentukan kurikulum,
> jadi embedding konten sudah dekat dengan struktur yang benar dan koreksi besar
> lebih banyak merusak. Sebut ini sebagai dugaan, bukan temuan — kami tidak
> mengujinya.

---

## 26. Dibanding paper aslinya

| | Cold GT | Keunggulan delta atas content init |
|---|---|---|
| Amazon-M2 | 0,359 | +20,9% |
| Beauty | 0,022 | +22,2% |
| Zvuk | 0,021 | +50,0% |
| MOOCCubeX δ=0,5 | 0,380 | **+3,4%** |
| MOOCCubeX δ=0,2 | 0,450 | **+22,2%** |

Pada setelan bawaan paper, keunggulannya jauh lebih tipis di domain kami. Baru
setara setelah δ_max disetel ulang ke 0,2.

Angka absolut kami lebih tinggi, tapi **tidak sebanding**: katalog kami 5.395 item
melawan 11.733–131.085, dan urutan video kuliah memang lebih mudah ditebak
daripada urutan belanja atau lagu.

> **Catatan:** Jangan sampai ada yang pulang mengira metode ini bekerja lebih
> baik di LMS karena angkanya 0,52 lawan 0,44. Jelaskan dua sebab itu. Yang
> benar-benar bisa diklaim: polanya bertahan, besarannya perlu penyetelan ulang.

---

## 27. Yang tidak bisa kami klaim

**Bukan replikasi.** Dataset paper tidak kami pakai. Yang kami uji: apakah
metodenya bertahan di domain lain.

**δ_max dipilih dari data test.** Target validation seluruhnya item warm, jadi
tidak bisa dipakai memilih δ yang baik untuk item cold. Paper membaca Gambar 3-nya
dengan cara yang sama, tapi keterbatasan ini tidak dibahas di sana.

**Test set kecil.** 511 user, 168 di antaranya cold.

**Item yang sudah ditonton dibuang dari kandidat.** Paper tidak menyebut ini, jadi
angka absolut kami tidak bisa langsung disandingkan dengan tabel mereka.

> **Catatan:** Slide ini jangan dilewati. Dosen biasanya menanyakan justru yang
> seperti ini, dan jauh lebih baik kita yang menyebut duluan.

---

## 28. Kesimpulan

Pada video kuliah yang belum pernah ditonton siapa pun, menambahkan koreksi
kecil berbatas norm di atas embedding konten beku membuat video itu **bisa
direkomendasikan** tanpa menurunkan kualitas video lama.

Untuk user di slide 8, jawaban yang benar berpindah dari peringkat 3971, ke 13,
lalu ke **3**.

Atas 511 user: NDCG@10 item cold **0,0000 → 0,3803**, item warm tidak berubah.

Satu catatan praktis: `δ_max` harus disetel ulang per domain. Nilai 0,5 dari
paper memberi sepertiga dari manfaat yang bisa didapat di data kami.

> **Catatan:** Tutup dengan satu kalimat saja, jangan mengulang semuanya.
> Siapkan jawaban untuk tiga pertanyaan yang mungkin muncul: (1) kenapa pakai
> SASRec dan bukan BERT4Rec — karena paper memakai SASRec dan ini reproduksi;
> (2) bagaimana kalau videonya tidak punya judul sama sekali — metodenya gugur,
> dia butuh konten; (3) berapa biaya tambahannya — dua kali memori embedding,
> dan paper sendiri menyebut itu sebagai keterbatasannya.
