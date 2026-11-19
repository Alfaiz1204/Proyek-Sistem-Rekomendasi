# Hasil utama (replikasi struktur Tabel 2)

delta_max = 0.5

## Statistik data

- interaksi_awal: 194537
- interaksi_berkonten: 194537
- boundary_ts: 1603808855
- n_users_train: 7321
- n_users_test: 544
- n_items_total: 7175
- n_items_train: 5922
- n_items_cold: 1253
- pct_items_cold: 17.46
- pct_test_cold_gt: 33.09
- avg_seq_len: 21.7

## Hasil

| Metric | Model | Cold GT | Warm GT | Total |
|---|---|---|---|---|
| HR@10 | Content-based KNN | 0.3333±0.000 | 0.3104±0.000 | 0.3180±0.000 |
| HR@10 | SASRec | 0.0000±0.000 | 0.6604±0.007 | 0.4419±0.005 |
| HR@10 | SASRec with c.i. | 0.6289±0.017 | 0.7099±0.004 | 0.6831±0.004 |
| HR@10 | SASRec with t.d. (ours) | 0.6400±0.004 | 0.7093±0.012 | 0.6864±0.008 |
| NDCG@10 | Content-based KNN | 0.1900±0.000 | 0.1362±0.000 | 0.1540±0.000 |
| NDCG@10 | SASRec | 0.0000±0.000 | 0.5481±0.007 | 0.3667±0.005 |
| NDCG@10 | SASRec with c.i. | 0.3620±0.019 | 0.5711±0.004 | 0.5019±0.005 |
| NDCG@10 | SASRec with t.d. (ours) | 0.3759±0.015 | 0.5729±0.004 | 0.5077±0.006 |

## Uji bootstrap: selisih NDCG@10 (t.d. - c.i.)

| Bagian | n | Selisih | CI 95% | p (satu arah) |
|---|---|---|---|---|
| cold | 180 | +0.0139 | [+0.0075, +0.0203] | 0.0000 |
| warm | 364 | +0.0018 | [-0.0021, +0.0057] | 0.1808 |
| total | 544 | +0.0058 | [+0.0025, +0.0092] | 0.0001 |
