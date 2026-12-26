# Temuan Eksperimen

Penerapan metode *Let It Go? Not Quite* (Pembek et al., RecSys '25) ke domain LMS,
dataset MOOCCubeX. Lima seed, embedding konten multilingual-E5, interaksi disaring
ke tontonan di atas 60 detik.

## Karakteristik data

| Properti | Nilai |
|---|---|
| User train / test | 5.124 / 511 |
| Item total / train / cold | 5.395 / 3.976 / 1.419 |
| Interaksi | 67.151 |
| Panjang sequence rata-rata | 9,1 |
| **Proporsi item cold** | **26,3%** |
| **Ground truth test yang cold** | **32,88%** |

Cold start di LMS lebih ekstrem daripada ketiga domain paper: ground truth cold 32,9%
berbanding Amazon-M2 7%, Beauty 25%, Zvuk 13%. Panjang sequence 9,1 berada di antara
Amazon-M2 (4,3) dan Beauty (7,1), jauh di bawah Zvuk (356,6).

## Tabel 2 pada setelan paper (δ_max = 0,5)

| NDCG@10 | Cold GT | Warm GT | Total |
|---|---|---|---|
| Content-based KNN | 0,1327±0,000 | 0,1426±0,000 | 0,1394±0,000 |
| SASRec | 0,0000±0,000 | 0,5509±0,004 | 0,3697±0,002 |
| SASRec + content init | 0,3678±0,031 | 0,5860±0,002 | 0,5143±0,011 |
| SASRec + trainable delta | **0,3803**±0,018 | **0,5880**±0,002 | **0,5197**±0,005 |

Uji bootstrap berpasangan, selisih terhadap content init:

| Bagian | n | Selisih | CI 95% | p (satu arah) |
|---|---|---|---|---|
| cold | 168 | +0,0125 | [+0,0061, +0,0191] | 0,0000 |
| warm | 343 | +0,0020 | [−0,0016, +0,0056] | 0,1447 |
| total | 511 | +0,0054 | [+0,0022, +0,0087] | 0,0004 |

**Klaim inti paper bertahan di domain LMS, pada nilai hyperparameter paper sendiri.**
Cold naik dengan selang kepercayaan yang tidak menyentuh nol, warm tidak bergerak
(selangnya melewati nol), total naik tipis tapi signifikan. Itu persis rumusan paper:
*"substantial improvements in cold-item metrics... warm-item and overall performance
also show slight improvements."*

## Tabel 2 pada δ_max terbaik untuk metrik total (δ_max = 0,2)

| NDCG@10 | Cold GT | Warm GT | Total |
|---|---|---|---|
| Content-based KNN | 0,1327±0,000 | 0,1426±0,000 | 0,1394±0,000 |
| SASRec | 0,0000±0,000 | 0,5509±0,004 | 0,3697±0,002 |
| SASRec + content init | 0,3678±0,031 | **0,5860**±0,002 | 0,5143±0,011 |
| SASRec + trainable delta | **0,4495**±0,012 | 0,5799±0,007 | **0,5371**±0,003 |

| Bagian | n | Selisih | CI 95% | p (satu arah) |
|---|---|---|---|---|
| cold | 168 | +0,0817 | [+0,0567, +0,1077] | 0,0000 |
| warm | 343 | −0,0061 | [−0,0173, +0,0048] | 0,8570 |
| total | 511 | +0,0228 | [+0,0110, +0,0347] | 0,0001 |

HR@10 pada δ=0,2: cold **0,6952**±0,017 · warm 0,7353±0,006 · total **0,7221**±0,004.

Menurunkan δ_max dari 0,5 ke 0,2 menaikkan cold sebesar 22% relatif terhadap content
init, dengan ongkos di warm yang kecil dan tidak signifikan secara statistik.

## Gambar 3 — sweep δ_max (3 seed)

Acuan content init: cold 0,3606 · warm 0,5856 · total 0,5116

| δ_max | cos minimum | Cold | Warm | Total | % item warm mentok batas |
|---|---|---|---|---|---|
| 0,05 | 0,9987 | **0,4643** | 0,5129 | 0,4969 | 99,51% |
| 0,10 | 0,9950 | 0,4640 | 0,5513 | 0,5226 | 98,98% |
| 0,20 | 0,9798 | 0,4414 | 0,5840 | **0,5371** | 97,48% |
| 0,30 | 0,9539 | 0,4175 | 0,5868 | 0,5311 | 90,58% |
| 0,40 | 0,9165 | 0,3934 | **0,5931** | 0,5274 | 73,83% |
| 0,50 | 0,8660 | 0,3724 | 0,5891 | 0,5179 | 45,94% |
| 0,60 | 0,8000 | 0,3510 | 0,5870 | 0,5094 | 22,48% |
| 0,70 | 0,7141 | 0,3641 | 0,5879 | 0,5143 | 5,02% |
| 0,90 | 0,4359 | 0,3541 | 0,5903 | 0,5126 | 0,29% |

Tiga pembacaan:

**Bentuk kurvanya sama dengan paper.** Cold menurun monoton seiring δ_max membesar,
total berbentuk U terbalik. Paper menjelaskan mekanismenya di Bagian 4.2.2: δ terlalu
kecil membuat model tidak punya ruang beradaptasi sehingga metrik total jatuh, δ
terlalu besar membuat embedding menjauh dari inisialisasi sehingga metrik cold jatuh.
Kedua ujungnya terlihat di sini: pada δ=0,05 total 0,4969 turun di bawah acuan content
init 0,5116, dan pada δ≥0,6 cold menyentuh 0,351 yang sudah di bawah acuan 0,3606.

**Puncaknya bergeser ke bawah rentang yang direkomendasikan paper.** Paper menyarankan
0,3–0,6; di MOOCCubeX total memuncak di δ=0,2 dan seluruh rentang 0,3–0,6 memberi cold
yang lebih buruk daripada 0,2. Dugaan penyebabnya ada pada karakter sinyalnya: urutan
video dalam satu course ditentukan kurikulum, bukan selera, jadi embedding konten sudah
dekat dengan struktur yang benar dan koreksi besar lebih banyak merusak daripada
menolong. Ini pergeseran kuantitatif, bukan pembalikan: mekanisme yang dijelaskan paper
tetap berlaku.

**Ujung kanan memvalidasi implementasi.** Pada δ=0,9 hanya 0,29% item warm menyentuh
batas, jadi mode delta secara matematis meluruh menjadi content init. Angkanya memang
bertemu: cold 0,3541 berbanding acuan 0,3606, total 0,5126 berbanding 0,5116.

## Gambar 5 — per frekuensi item ground truth di train (δ=0,2, 3 seed)

| Frekuensi di train | n | SASRec | + content init | + trainable delta | delta vs SASRec |
|---|---|---|---|---|---|
| 0 (cold) | 168 | 0,0000 | 0,3606 | **0,4414** | — |
| 1–2 | 0 | — | — | — | — |
| 3–5 | 76 | 0,3703 | **0,5038** | 0,4940 | 1,334× |
| 6–10 | 55 | 0,4413 | **0,4777** | 0,4637 | 1,051× |
| 11–30 | 110 | 0,6159 | 0,6148 | **0,6196** | 1,006× |
| 31–100 | 49 | 0,5872 | **0,5918** | 0,5911 | 1,007× |
| >100 | 53 | 0,7521 | 0,7483 | **0,7572** | 1,007× |

Pola paper muncul utuh: keunggulan terbesar ada di item langka (1,33× pada bucket 3–5),
lalu menyatu ke level SASRec (1,006–1,007×) begitu item cukup sering muncul. Pada bucket
item langka, content init dan trainable delta praktis seri; yang membedakan keduanya
adalah bucket cold, tempat delta unggul 0,4414 berbanding 0,3606.

## Gambar 4 — per proporsi item warm di riwayat (δ=0,2, 3 seed)

| Proporsi warm di input | n | SASRec | + content init | + trainable delta |
|---|---|---|---|---|
| 0–20% | 0 | — | — | — |
| 20–40% | 3 | 0,0000 | 0,7846 | **1,0000** |
| 40–60% | 16 | 0,0000 | 0,5813 | **0,6327** |
| 60–80% | 56 | 0,0440 | 0,5652 | **0,6405** |
| 80–100% | 436 | 0,4274 | 0,5003 | **0,5171** |

SASRec biasa runtuh ke nol begitu riwayat user didominasi item cold, karena item itu
tidak boleh muncul di rekomendasinya. Kedua varian berbasis konten bertahan, dan delta
unggul di keempat bucket. Bucket 20–40% hanya berisi 3 sampel, jadi angka 1,0000 di situ
tidak berarti apa-apa selain ketiganya kebetulan tepat.

## Yang diperbaiki dari versi sebelumnya

Tiga koreksi mengubah kesimpulan proyek ini, bukan sekadar menggeser angka.

**Item cold dulu ikut menerima gradien.** Loss-nya full cross-entropy atas seluruh
katalog, dan item cold ada di katalog itu, jadi tiap batch menekan skornya sebagai
negative sample. Paper menyatakan sebaliknya di Bagian 3.2: *"For cold items, these
representations can be used as-is during inference, while for warm items, they can be
fine-tuned."* Akibatnya metrik cold runtuh justru di rentang δ yang direkomendasikan
paper, dan dari situ sempat ditarik kesimpulan bahwa rekomendasi δ 0,3–0,6 tidak berlaku
lintas-domain. Kesimpulan itu keliru. Kolom `delta_norm_max_cold` kini dicatat tiap run
dan bernilai tepat 0 di seluruh eksperimen.

**Batas norm dulu berupa rescale di dalam `forward`, bukan clipping.** Karena
rescale-nya ikut masuk graph autograd, gradien terhadap koreksi jadi murni tangensial
begitu normnya melewati batas, sehingga norm hanya bisa tumbuh dan item yang sekali
mentok terkunci di batas. Sekarang proyeksinya dilakukan setelah `opt.step()`.

**Tontonan sangat pendek dulu dihitung sebagai interaksi.** Median tontonan di MOOCCubeX
hanya 5 detik, dan 91,0% dari 21,3 juta entri tontonan berdurasi ≤ 10 detik. Paper menyaring interaksi lemah di
datasetnya (Zvuk > 60 detik, Beauty rating ≥ 4); di sini ambangnya 60 detik materi yang
dilalui, dihitung dari `start_point`/`end_point`. Interaksi turun dari 194.537 ke 67.151
dan panjang sequence dari 21,7 ke 9,1, jadi lebih sebanding dengan dataset paper.

Hasil dua perbaikan pertama saja, tanpa filter durasi, diarsipkan di
`arsip_prafilter_durasi/` sebagai ablasi.

## Keterbatasan yang perlu disebut di presentasi

**Ini bukan replikasi paper.** Dataset paper (Amazon-M2, Beauty, Zvuk) tidak dipakai.
Klaim yang sah: metode dan protokol evaluasi paper diterapkan ke domain LMS, klaim
intinya bertahan pada hyperparameter paper sendiri, dan δ_max optimalnya bergeser.

**δ_max optimal tidak bisa dipilih lewat protokol validation standar.** Target validation
diambil dari periode train sehingga seluruhnya item warm. Early stopping dan pemilihan
hyperparameter karenanya condong ke performa warm, dan tidak akan pernah memilih δ=0,2
yang terbaik untuk cold. Paper tidak membahas ini. Nilai δ di sini dipilih dari metrik
total pada data test, sama seperti cara paper membaca Gambar 3-nya, dan itu berarti
angka δ terbaiknya tidak bisa diklaim sebagai hasil seleksi yang jujur.

**Test set kecil.** 511 user, 168 di antaranya cold-GT. Uji bootstrap membantu, tapi
bucket di Gambar 4 dan 5 ada yang hanya berisi 3 sampai 55 sampel dan tidak boleh dibaca
sebagai pola.

**Cakupan metadata terbatas.** `course.json` hanya memuat 17.902 video. Dari 310.360
user, hanya 6.901 (2,2%) yang punya minimal 5 tontonan sungguhan pada video bermetadata,
dan seluruhnya sudah dipakai.

**Item yang sudah ditonton dibuang dari kandidat saat evaluasi.** Paper tidak menyebut
hal ini. Perlakuannya seragam untuk keempat model sehingga perbandingan antar model tetap
setara, tapi angka absolutnya tidak bisa langsung disandingkan dengan Tabel 2 paper.

## Berkas luaran

| Berkas | Isi |
|---|---|
| `table2.md` | Tabel 2 pada δ=0,5, setelan paper, plus uji bootstrap |
| `table2_terbaik.md` | Tabel 2 pada δ=0,2, optimum domain LMS |
| `delta_sweep.csv` | Gambar 3, dengan kolom acuan `ref_ci_*` |
| `fig5_by_gt_frequency.csv` | Gambar 5 panel atas |
| `fig5_relative_to_sasrec.csv` | Gambar 5 panel bawah |
| `fig4_by_input_warm_fraction.csv` | Gambar 4 |
| `fig3_delta_sweep.png`, `fig4_input_warm.png`, `fig5_gt_frequency.png` | Grafik |
| `all_runs*.json` | Metrik mentah tiap run dan hasil bootstrap |
| `arsip_prafilter_durasi/` | Ablasi: perbaikan gradien saja, tanpa filter durasi |
