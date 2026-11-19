# Ablasi: perbaikan gradien saja, tanpa filter durasi tonton

Hasil di folder ini dijalankan dengan kode yang sudah diperbaiki (item cold tidak
menerima gradien, batas norm diproyeksikan setelah `opt.step()`) tetapi masih
memakai preprocessing lama, yaitu **tanpa** ambang durasi tonton. Jadi setiap
klik dihitung sebagai interaksi, termasuk yang hanya beberapa detik.

Datanya: 7.321 user train, 544 user test, 7.175 item, 194.537 interaksi,
panjang sequence rata-rata 21,7.

Gunanya memisahkan dua sebab: seberapa jauh angka berubah karena perbaikan
gradien, dan seberapa jauh karena penyaringan interaksi lemah. Hasil utama
proyek ada di `results/table2.md`, bukan di sini.

NDCG@10 pada delta_max = 0,5, 5 seed:

| Model | Cold GT | Warm GT | Total |
|---|---|---|---|
| Content-based KNN | 0,1900 | 0,1362 | 0,1540 |
| SASRec | 0,0000 | 0,5481 | 0,3667 |
| SASRec + content init | 0,3620 | 0,5711 | 0,5019 |
| SASRec + trainable delta | 0,3759 | 0,5729 | 0,5077 |

Sebagai pembanding, versi yang sama sekali belum diperbaiki memberi cold 0,1197
untuk trainable delta dan 0,2316 untuk content init, yaitu trainable delta kalah
dari content init. Hasil lama itu tidak diarsipkan karena menyesatkan; kalau
diperlukan, ada di commit `87b2a68` pada `results/arsip_data_parsial/` dan
`results/arsip_embedding_rusak/`.

## Sweep delta_max, 3 seed

Acuan content init: cold 0,3563 · total 0,5010

| δ_max | cos min | Cold | Total | warm mentok batas | norm maks item cold |
|---|---|---|---|---|---|
| 0,05 | 0,9987 | **0,4693** | 0,4882 | 99,03% | 0,0 |
| 0,10 | 0,9950 | 0,4684 | 0,5154 | 98,01% | 0,0 |
| 0,20 | 0,9798 | 0,4503 | **0,5309** | 95,20% | 0,0 |
| 0,30 | 0,9539 | 0,4296 | 0,5252 | 86,60% | 0,0 |
| 0,40 | 0,9165 | 0,4124 | 0,5195 | 64,72% | 0,0 |
| 0,50 | 0,8660 | 0,3653 | 0,5039 | 47,28% | 0,0 |
| 0,60 | 0,8000 | 0,3712 | 0,5051 | 17,67% | 0,0 |
| 0,70 | 0,7141 | 0,3689 | 0,5057 | 3,69% | 0,0 |
| 0,90 | 0,4359 | 0,3835 | 0,5096 | 0,14% | 0,0 |

Kurva cold menurun monoton dari δ kecil ke δ=0,5 lalu mendatar, dan kurva total
berbentuk U terbalik dengan puncak di δ=0,2. Itu persis bentuk yang dideskripsikan
paper di Bagian 4.2.2. Versi berbug sebelumnya menghasilkan kurva cold berbentuk U
dengan lembah justru di 0,3-0,5, dan dari situ ditarik kesimpulan keliru bahwa
rekomendasi δ 0,3-0,6 tidak berlaku lintas-domain.

Kolom `norm maks item cold` bernilai 0,0 di seluruh baris: tidak satu pun item
cold menerima gradien, pada nilai δ_max mana pun.
