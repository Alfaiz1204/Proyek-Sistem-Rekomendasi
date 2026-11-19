# Studi kasus satu user

Dibuat oleh `src/case_study.py`. Satu baris data test diikuti dari input sampai
nilai metriknya, pada `delta_max = 0.2` dan seed 42.

**User `U_7139166`** — riwayat 7 video, semuanya dari course
*机械设计基础*.

## Input: video yang sudah ditonton

| # | video_id | judul |
|---|---|---|
| 1 | `V_6293983` | 第1章 绪论 / 机械设计基础实验简介 / Video |
| 2 | `V_6294022` | 第2章 平面机构的运动简图及机构自由度的计算 / 机构实验视频 / Video |
| 3 | `V_6294226` | 第6章 齿轮传动与蜗杆传动 / 6-4 齿轮轮齿常见失效形式 / Video |
| 4 | `V_6294232` | 第6章 齿轮传动与蜗杆传动 / 6-5 齿面接触强度和齿根弯曲强度计算 / Video |
| 5 | `V_6294391` | 第15章 轴 / 15-2轴的结构设计 / Video |
| 6 | `V_6294394` | 第15章 轴 / 15-3轴的强度计算 / Video |
| 7 | `V_6294397` | 第15章 轴 / 15-4轴的刚度计算 / Video |

## Jawaban yang benar

`V_6294405` — 第15章 轴 / 轴系拆装视频 / Video

Video ini **item cold**: muncul 0 kali di data train, jadi tidak satu pun model pernah melatih embeddingnya.

## Keluaran tiap model

### SASRec

| # | skor | status | judul |
|---|---|---|---|
| 1 | 6.873 | warm | 第四章  沟通技能 / 4-2 学会与家长和任课教师沟通 / 学会与家长和任课教师沟通 |
| 2 | 6.605 | warm | 英语六级核心词汇精讲 / 英语六级词汇精讲-10 |
| 3 | 5.978 | warm | 第三章：交易结构设计 / 3.1 什么是交易结构设计的原则与内容？ / 3.1 |
| 4 | 5.978 | warm | 项目二 订单处理 / 任务二 接受订单、确认订单相关内容 / Video |
| 5 | 5.894 | warm | 项目七 退货 / 任务二 明确退货原因并选择退货方法 / Video |
| 6 | 5.819 | warm | Module 8 Translation in Science and Technology / Session 6 Translation Skills of Adverbial Clauses |
| 7 | 5.798 | warm | 项目二 订单处理 / 任务二 接受订单、确认订单相关内容 / Video |
| 8 | 5.789 | warm | 第三章：交易结构设计 / 3.5 如何选择付款方式？ / 3.5下 |
| 9 | 5.647 | warm | 第三章：交易结构设计 / 3.6 如何选择融资方式？ / 3.6.1 |
| 10 | 5.520 | warm | 第三章：交易结构设计 / 3.7 如何选择交易程序？ / 3.7 |

Peringkat jawaban benar: **3971**, skornya −inf (item cold dilarang muncul).

### SASRec + content init

| # | skor | status | judul |
|---|---|---|---|
| 1 | 12.525 | warm | 第6章 齿轮传动与蜗杆传动 / 6-1 齿轮传动和蜗杆传动中的基本参数和计算视频 / Video |
| 2 | 12.166 | warm | 第6章 齿轮传动与蜗杆传动 / 6-7 渐开线直齿圆柱齿轮加工与变位齿轮 / Video |
| 3 | 11.989 | warm | 第7章 轮系 / 7-2 轮系传动比计算视频 / Video |
| 4 | 11.900 | warm | 第6章 齿轮传动与蜗杆传动 / 机械传动综合实验视频 / Video |
| 5 | 11.867 | warm | 第5章 机械调速与平衡 / 5-2 回转件的平衡方法视频 / Video |
| 6 | 11.862 | warm | 第7章 轮系 / 7-3 传动比的分配及其运动和动力参数视频 / Video |
| 7 | 11.846 | warm | 第5章 机械调速与平衡 / 5-1 机械速度的波动与调节视频 / Video |
| 8 | 11.753 | warm | 第5章 机械调速与平衡 / 动平衡实验视频 / Video |
| 9 | 11.739 | warm | 第14章 联轴器与离合器 / 14-2 离合器与制动器的类型与选择 / Video |
| 10 | 11.608 | warm | 第7章 轮系 / 7-1 轮系基本概念视频 / Video |

Peringkat jawaban benar: **13**, skornya 11.234.

### SASRec + trainable delta

| # | skor | status | judul |
|---|---|---|---|
| 1 | 13.257 | warm | 第7章 轮系 / 7-2 轮系传动比计算视频 / Video |
| 2 | 13.125 | warm | 第6章 齿轮传动与蜗杆传动 / 6-1 齿轮传动和蜗杆传动中的基本参数和计算视频 / Video |
| 3 | 12.901 | **cold** | 第15章 轴 / 轴系拆装视频 / Video ← jawaban benar |
| 4 | 12.872 | warm | 第6章 齿轮传动与蜗杆传动 / 6-6 蜗杆传动的热平衡计算及散热、冷却 / Video |
| 5 | 12.713 | warm | 第6章 齿轮传动与蜗杆传动 / 6-7 渐开线直齿圆柱齿轮加工与变位齿轮 / Video |
| 6 | 12.661 | **cold** | 第13章 滚动轴承 / 13-2滚动轴承代号 / Video |
| 7 | 12.604 | warm | 第12章 滑动轴承 / 滑动轴承实验视频 / Video |
| 8 | 12.566 | warm | 第5章 机械调速与平衡 / 5-1 机械速度的波动与调节视频 / Video |
| 9 | 12.509 | warm | 第6章 齿轮传动与蜗杆传动 / 机械传动综合实验视频 / Video |
| 10 | 12.506 | warm | 第7章 轮系 / 7-3 传动比的分配及其运动和动力参数视频 / Video |

Peringkat jawaban benar: **3**, skornya 12.901.

## Angka di balik skornya

Skor dihitung sebagai hasil kali titik `h_u · e_i`, dengan `‖h_u‖ = 18.229`.

Untuk jawaban yang benar, yang item cold: `‖d_i‖ = 0.0` tepat nol, jadi `e_i = c_i`, yaitu embedding kontennya apa adanya. Itulah sebabnya model masih bisa memberinya skor meski belum pernah melatihnya.

Sebagai pembanding, item warm paling populer (`V_6074382`, 第四章 革命乐观主义精神 / 抗美援朝04-03-03在复杂困境中乐观自立, muncul 210 kali di train) punya `‖d_i‖ = 0.2000` dan `cos(c_i, e_i) = 0.9826`, masih di atas batas teoretis √(1 − 0.2²) = 0.9798.

## Evaluasi kasus ini

Satu sampel hanya punya satu item relevan, jadi

```
HR@10   = 1 kalau peringkat <= 10, selain itu 0
NDCG@10 = 1 / log2(peringkat + 1) kalau peringkat <= 10, selain itu 0
```

| Model | Peringkat | HR@10 | NDCG@10 |
|---|---|---|---|
| SASRec | 3971 | 0 | 0 |
| SASRec + content init | 13 | 0 | 0 |
| SASRec + trainable delta | 3 | 1 | 1/log2(3+1) = 0.5000 |

Angka di `table2.md` adalah rata-rata perhitungan ini atas 511 user test dan 5 seed.
