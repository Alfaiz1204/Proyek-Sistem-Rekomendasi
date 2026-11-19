# Hasil utama (replikasi struktur Tabel 2)

delta_max = 0.5

## Statistik data

- interaksi_awal: 67151
- interaksi_berkonten: 67151
- boundary_ts: 1603623944
- n_users_train: 5124
- n_users_test: 511
- n_items_total: 5395
- n_items_train: 3976
- n_items_cold: 1419
- pct_items_cold: 26.3
- pct_test_cold_gt: 32.88
- avg_seq_len: 9.1

## Hasil

| Metric | Model | Cold GT | Warm GT | Total |
|---|---|---|---|---|
| HR@10 | Content-based KNN | 0.2917±0.000 | 0.3003±0.000 | 0.2975±0.000 |
| HR@10 | SASRec | 0.0000±0.000 | 0.6554±0.007 | 0.4399±0.005 |
| HR@10 | SASRec with c.i. | 0.6333±0.027 | 0.7178±0.004 | 0.6900±0.008 |
| HR@10 | SASRec with t.d. (ours) | 0.6631±0.011 | 0.7201±0.005 | 0.7014±0.004 |
| NDCG@10 | Content-based KNN | 0.1327±0.000 | 0.1426±0.000 | 0.1394±0.000 |
| NDCG@10 | SASRec | 0.0000±0.000 | 0.5509±0.004 | 0.3697±0.002 |
| NDCG@10 | SASRec with c.i. | 0.3678±0.031 | 0.5860±0.002 | 0.5143±0.011 |
| NDCG@10 | SASRec with t.d. (ours) | 0.3803±0.018 | 0.5880±0.002 | 0.5197±0.005 |

## Uji bootstrap: selisih NDCG@10 (t.d. - c.i.)

| Bagian | n | Selisih | CI 95% | p (satu arah) |
|---|---|---|---|---|
| cold | 168 | +0.0125 | [+0.0061, +0.0191] | 0.0000 |
| warm | 343 | +0.0020 | [-0.0016, +0.0056] | 0.1447 |
| total | 511 | +0.0054 | [+0.0022, +0.0087] | 0.0004 |
