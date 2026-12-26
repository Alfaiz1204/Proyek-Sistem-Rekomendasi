"""Demo rekomendasi video kuliah MOOCCubeX untuk masalah item cold start.

Tab pertama memberi rekomendasi dari satu model, SASRec dengan trainable delta,
untuk riwayat yang disusun sendiri. Dua tab berikutnya membandingkan empat model
dari paper Let It Go? Not Quite (Pembek et al., RecSys '25) berdampingan pada
input yang sama: Content-based KNN, SASRec, SASRec dengan inisialisasi konten,
dan SASRec dengan trainable delta.

Jalankan dari akar repo:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from rekomender import SASRecNumpy, exclude_seen, hr_ndcg, knn_scores, rank_of, top_k

ASSETS = Path(__file__).parent / "assets"

LABEL = {
    "content_knn": "Content-based KNN",
    "random": "SASRec",
    "content_init": "SASRec + content init",
    "delta": "SASRec + trainable delta",
}
SOROT = "background-color: #fbefd5"

st.set_page_config(page_title="Rekomendasi video kuliah: item cold start", layout="wide")


@st.cache_resource
def muat_model():
    info = json.loads((ASSETS / "info.json").read_text(encoding="utf-8"))
    nama = ["random", "content_init"] + [f"delta_{d}" for d in info["delta_options"]]
    sasrec = {n: SASRecNumpy(ASSETS / f"sasrec_{n}.npz") for n in nama}
    return info, sasrec, np.load(ASSETS / "konten.npy")


@st.cache_data
def muat_data():
    katalog = pd.read_parquet(ASSETS / "katalog.parquet").set_index("idx")
    users = pd.read_parquet(ASSETS / "user_test.parquet")
    return katalog, users


info, SASREC, KONTEN = muat_model()
KATALOG, USERS = muat_data()
MAX_LEN = info["max_len"]

COLD = np.zeros(len(KONTEN), dtype=bool)
COLD[KATALOG.index.to_numpy()] = KATALOG["cold"].to_numpy()


def skor_semua(seq: list[int], delta: float) -> dict[str, np.ndarray]:
    """Skor seluruh katalog dari keempat model, video yang sudah ditonton dibuang.

    SASRec biasa dilarang menyentuh item cold: embeddingnya acak dan tidak
    pernah dilatih, sama seperti perlakuan di eksperimen.
    """
    mentah = {
        "content_knn": knn_scores(KONTEN, seq, MAX_LEN),
        "random": SASREC["random"].scores(seq, forbid=COLD),
        "content_init": SASREC["content_init"].scores(seq),
        "delta": SASREC[f"delta_{delta}"].scores(seq),
    }
    return {m: exclude_seen(s, seq, MAX_LEN) for m, s in mentah.items()}


def ribuan(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def chapter_key(ch: str) -> tuple:
    angka = [int(x) for x in re.findall(r"\d+", ch or "")]
    return tuple(angka) if angka else (10**6,)


def tabel_video(indeks, kolom_judul: str, skor: np.ndarray | None = None) -> pd.DataFrame:
    rows = KATALOG.loc[list(indeks)]
    df = pd.DataFrame({
        "Judul": rows[kolom_judul].to_numpy(),
        "Course": rows["course_en" if kolom_judul == "judul_en" else "course_zh"].to_numpy(),
        "Status": np.where(rows["cold"].to_numpy(), "cold", "warm"),
    })
    if skor is not None:
        df.insert(0, "Skor", [float(skor[i]) for i in indeks])
    df.index = pd.RangeIndex(1, len(df) + 1, name="#")
    return df


def tampil_rekomendasi(skor: np.ndarray, k: int, kolom_judul: str, target: int | None = None) -> None:
    """Tabel K rekomendasi teratas dari satu model. Jawaban benar, kalau ada, disorot."""
    idx = top_k(skor, k)
    df = tabel_video(idx, kolom_judul, skor)
    gt_pos = [p for p, i in enumerate(idx, 1) if i == target]
    gaya = df.style.format({"Skor": "{:.3f}"})
    if gt_pos:
        gaya = gaya.apply(lambda r: [SOROT if r.name == gt_pos[0] else ""] * len(r), axis=1)
    st.dataframe(gaya, width="stretch", height=38 + 35 * k)


def tampil_top_k(skor: dict, k: int, kolom_judul: str, target: int | None = None) -> None:
    """Empat daftar rekomendasi dalam kisi 2x2. Jawaban benar, kalau ada, disorot."""
    urutan = list(LABEL)
    for baris in (urutan[:2], urutan[2:]):
        kiri, kanan = st.columns(2)
        for kol, m in zip((kiri, kanan), baris):
            with kol:
                st.markdown(f"**{LABEL[m]}**")
                tampil_rekomendasi(skor[m], k, kolom_judul, target)


def penyusun_riwayat(kunci: str, kolom_judul: str) -> list[int]:
    """Pemilih course dan video untuk menyusun riwayat tontonan sendiri.

    Riwayat disimpan di st.session_state[kunci]. Tiap tab memakai kunci sendiri,
    jadi riwayat dan widget-nya tidak saling memengaruhi.
    """
    if kunci not in st.session_state:
        st.session_state[kunci] = []

    kursus = (KATALOG.groupby("course_id")
              .agg(en=("course_en", "first"), zh=("course_zh", "first"), n=("video_id", "size"))
              .sort_values("n", ascending=False))
    course_awal = KATALOG.at[int(USERS.loc[USERS["user_id"] == info["user_studi_kasus"],
                                           "target"].iloc[0]), "course_id"]

    def tambah(i: int) -> None:
        st.session_state[kunci].append(i)

    def hapus_terakhir() -> None:
        if st.session_state[kunci]:
            st.session_state[kunci].pop()

    def kosongkan() -> None:
        st.session_state[kunci] = []

    def isi_contoh() -> None:
        r = USERS.loc[USERS["user_id"] == info["user_studi_kasus"]].iloc[0]
        st.session_state[kunci] = [int(x) for x in r["riwayat"]]

    kiri, kanan = st.columns([2, 3])
    with kiri:
        cid = st.selectbox(
            f"Course ({len(kursus)} tersedia)", kursus.index.tolist(),
            index=kursus.index.get_loc(course_awal) if course_awal in kursus.index else 0,
            format_func=lambda c: f"{kursus.at[c, 'en']} · {kursus.at[c, 'zh']} ({kursus.at[c, 'n']} video)",
            key=f"{kunci}_course",
        )
        video = KATALOG[KATALOG["course_id"] == cid]
        video = video.iloc[sorted(range(len(video)), key=lambda i: chapter_key(video.iloc[i]["chapter"]))]
        vid = st.selectbox(
            "Video", video.index.tolist(),
            format_func=lambda i: (f"{KATALOG.at[i, 'chapter'] or '-'}  "
                                   f"[{'cold' if KATALOG.at[i, 'cold'] else 'warm'}]  "
                                   f"{KATALOG.at[i, kolom_judul]}"),
            help="cold: tidak pernah muncul di data training. warm: pernah muncul.",
            key=f"{kunci}_video_{cid}",
        )

        b1, b2, b3 = st.columns(3)
        b1.button("Tambahkan", on_click=tambah, args=(int(vid),), key=f"{kunci}_tambah",
                  width="stretch", type="primary")
        b2.button("Hapus terakhir", on_click=hapus_terakhir, key=f"{kunci}_hapus", width="stretch")
        b3.button("Kosongkan", on_click=kosongkan, key=f"{kunci}_kosongkan", width="stretch")
        st.button(f"Pakai riwayat user {info['user_studi_kasus']}", on_click=isi_contoh,
                  key=f"{kunci}_contoh", width="stretch",
                  help="Tujuh video dari studi kasus di presentasi. Jawaban benarnya disembunyikan.")

    riwayat = st.session_state[kunci]
    with kanan:
        st.markdown(f"**Riwayat saat ini** · {len(riwayat)} video")
        if riwayat:
            st.dataframe(tabel_video(riwayat, kolom_judul), width="stretch")
        else:
            st.caption("Belum ada video. Pilih course dan video di sebelah kiri, lalu tekan Tambahkan.")
    return riwayat


with st.sidebar:
    st.header("Pengaturan")
    delta = st.radio(
        "δ_max untuk trainable delta",
        info["delta_options"],
        format_func=lambda d: {0.2: "0,2 (terbaik di data ini)",
                               0.5: "0,5 (setelan paper)"}.get(d, str(d)),
    )
    k = st.slider("Jumlah rekomendasi (K)", 5, 20, 10)
    bahasa = st.radio("Judul video", ["Inggris (terjemahan mesin)", "Mandarin (asli)"])
    kolom_judul = "judul_en" if bahasa.startswith("Inggris") else "judul_zh"

    st.divider()
    st.markdown(
        "**Content-based KNN**: rata-rata embedding konten riwayat, dicocokkan "
        "dengan cosine. Tanpa training.\n\n"
        "**SASRec**: embedding acak. Video yang belum pernah muncul saat training "
        "(cold) tidak bisa direkomendasikan.\n\n"
        "**+ content init**: embedding diisi dari konten, lalu dilatih bebas.\n\n"
        "**+ trainable delta**: konten dibekukan, yang dilatih hanya koreksi kecil "
        "dengan ‖d‖ ≤ δ_max. Ini usulan paper."
    )
    st.caption(
        f"Model dilatih dengan seed {info['seed']}. Skor SASRec adalah hasil kali "
        "titik h_u · e_i, skor KNN adalah cosine similarity, jadi skalanya berbeda "
        "dan tidak bisa dibandingkan antar model. Yang bisa dibandingkan adalah "
        "urutannya."
    )

st.title("Rekomendasi video kuliah untuk item cold start")
s = info["stats"]
st.caption(
    "Reproduksi *Let It Go? Not Quite* (Pembek et al., RecSys '25) pada MOOCCubeX. "
    f"{ribuan(s['n_items_total'])} video, {ribuan(s['n_items_cold'])} di antaranya cold; "
    f"{s['n_users_test']} user test."
)

tab_coba, tab_test, tab_sendiri = st.tabs(
    ["Coba rekomendasi", "User dari data test", "Susun riwayat sendiri"])

with tab_coba:
    st.markdown(
        "Pilih video satu per satu sesuai urutan menonton. Video yang terakhir "
        "ditambahkan dianggap paling baru, lalu sistem menebak video berikutnya."
    )
    riwayat = penyusun_riwayat("riwayat_coba", kolom_judul)

    if riwayat:
        st.subheader(f"{k} rekomendasi teratas")
        st.caption(f"Dihitung oleh {LABEL['delta']} dengan δ_max = {str(delta).replace('.', ',')}, "
                   "model usulan paper.")
        skor = exclude_seen(SASREC[f"delta_{delta}"].scores(riwayat), riwayat, MAX_LEN)
        tampil_rekomendasi(skor, k, kolom_judul)

with tab_test:
    saring = st.radio("Tampilkan user yang jawaban benarnya", ["semua", "video cold", "video warm"],
                      horizontal=True)
    pilihan = USERS
    if saring == "video cold":
        pilihan = USERS[USERS["target_cold"]]
    elif saring == "video warm":
        pilihan = USERS[~USERS["target_cold"]]

    def label_user(uid: str) -> str:
        r = USERS.loc[USERS["user_id"] == uid].iloc[0]
        course = KATALOG.at[int(r["riwayat"][-1]), "course_en" if kolom_judul == "judul_en" else "course_zh"]
        return f"{uid} · {len(r['riwayat'])} video · {course}"

    daftar = pilihan["user_id"].tolist()
    awal = daftar.index(info["user_studi_kasus"]) if info["user_studi_kasus"] in daftar else 0
    uid = st.selectbox(f"User ({len(daftar)} pilihan)", daftar, index=awal, format_func=label_user)

    row = USERS.loc[USERS["user_id"] == uid].iloc[0]
    seq = [int(x) for x in row["riwayat"]]
    target = int(row["target"])

    kiri, kanan = st.columns([3, 2])
    with kiri:
        st.subheader("Riwayat tontonan")
        st.caption("Urut dari yang paling lama. Baris terakhir adalah video yang paling baru ditonton.")
        st.dataframe(tabel_video(seq, kolom_judul), width="stretch")
    with kanan:
        st.subheader("Video yang ditonton berikutnya")
        gt = KATALOG.loc[target]
        st.markdown(f"**{gt[kolom_judul]}**")
        st.markdown(f"{gt['course_en'] if kolom_judul == 'judul_en' else gt['course_zh']}  \n"
                    f"`{gt['video_id']}` · chapter {gt['chapter'] or '-'}")
        if gt["cold"]:
            st.markdown("Status: **cold**. Tidak pernah muncul di data training, jadi "
                        "SASRec biasa tidak punya embedding terlatih untuk video ini.")
        else:
            st.markdown(f"Status: **warm**, muncul {int(gt['frek_train'])} kali di data training.")

    skor = skor_semua(seq, delta)

    st.subheader("Skor tiap model untuk user ini")
    baris = []
    for m in LABEL:
        r = rank_of(skor[m], target)
        hit, ndcg = hr_ndcg(r, k)
        s_gt = skor[m][target]
        baris.append({
            "Model": LABEL[m],
            "Peringkat jawaban": r,
            "Skor jawaban": "dilarang (item cold)" if np.isneginf(s_gt) else f"{s_gt:.3f}",
            f"HR@{k}": hit,
            f"NDCG@{k}": f"1/log₂({r}+1) = {ndcg:.4f}" if hit else f"0 (di luar {k} besar)",
        })
    st.dataframe(pd.DataFrame(baris), hide_index=True, width="stretch")

    with st.expander("Cara menghitung HR dan NDCG"):
        st.markdown(
            f"Tiap user hanya punya satu jawaban benar, yaitu video yang ditonton berikutnya. "
            f"Peringkatnya dihitung dari jumlah video lain yang skornya lebih tinggi, ditambah satu.\n\n"
            f"- **HR@{k}** = 1 kalau peringkat ≤ {k}, selain itu 0.\n"
            f"- **NDCG@{k}** = 1 / log₂(peringkat + 1) kalau peringkat ≤ {k}, selain itu 0.\n\n"
            "Peringkat 1 memberi NDCG 1, peringkat 3 memberi 1/log₂4 = 0,5, peringkat 10 memberi "
            "sekitar 0,289. Di luar K besar nilainya nol, sejauh apa pun melesetnya."
        )

    st.subheader(f"{k} rekomendasi teratas")
    st.caption("Baris yang disorot adalah video yang benar-benar ditonton user berikutnya.")
    tampil_top_k(skor, k, kolom_judul, target)

    with st.expander(f"Rata-rata atas seluruh {len(USERS)} user test"):
        cold_mask = USERS["target_cold"].to_numpy()
        st.markdown(f"**Model di aplikasi ini** (seed {info['seed']}, K = {k})")
        rata = []
        for m in LABEL:
            kol = f"rank_{m}" if m != "delta" else f"rank_delta_{delta}"
            r = USERS[kol].to_numpy()
            hit = r <= k
            ndcg = np.where(hit, 1.0 / np.log2(r + 1.0), 0.0)
            rata.append({
                "Model": LABEL[m],
                f"HR@{k} cold": hit[cold_mask].mean(), f"HR@{k} warm": hit[~cold_mask].mean(),
                f"NDCG@{k} cold": ndcg[cold_mask].mean(), f"NDCG@{k} warm": ndcg[~cold_mask].mean(),
                f"NDCG@{k} total": ndcg.mean(),
            })
        st.dataframe(pd.DataFrame(rata).set_index("Model").style.format("{:.4f}"),
                     width="stretch")

        ref = info.get("referensi_5_seed", {}).get(str(delta))
        if ref:
            st.markdown(f"**Hasil eksperimen, rata-rata {ref['n_seed']} seed** (K = 10)")
            tabel = pd.DataFrame([
                {"Model": LABEL[m], "HR@10 cold": v["hr_cold"], "HR@10 warm": v["hr_warm"],
                 "NDCG@10 cold": v["ndcg_cold"], "NDCG@10 warm": v["ndcg_warm"],
                 "NDCG@10 total": v["ndcg_total"]}
                for m, v in ref["metrik"].items()
            ]).set_index("Model")
            st.dataframe(tabel.style.format("{:.4f}"), width="stretch")
            catatan = (f"Trainable delta mengungguli content init pada video cold di "
                       f"{ref['delta_menang_cold']} dari {ref['n_seed']} seed eksperimen.")
            if not ref["seed_app_menang_cold"]:
                catatan += (f" Seed {info['seed']} yang dipakai aplikasi ini termasuk yang tidak, "
                            "sehingga tabel pertama menunjukkan content init unggul di video cold. "
                            "Itu variasi antar seed, bukan pola umumnya.")
            st.caption(catatan)

        st.caption(f"{int(cold_mask.sum())} user jawabannya cold, {int((~cold_mask).sum())} warm.")

with tab_sendiri:
    st.markdown(
        "Pilih video satu per satu sesuai urutan menonton. Video yang terakhir "
        "ditambahkan dianggap paling baru, dan keempat model menebak video berikutnya."
    )
    riwayat = penyusun_riwayat("riwayat", kolom_judul)

    if riwayat:
        skor = skor_semua(riwayat, delta)

        st.subheader("Skor tiap model untuk riwayat ini")
        ringkas = []
        for m in LABEL:
            idx = top_k(skor[m], k)
            ringkas.append({
                "Model": LABEL[m],
                "Rekomendasi teratas": KATALOG.at[int(idx[0]), kolom_judul],
                "Skor teratas": f"{skor[m][idx[0]]:.3f}",
                f"Video cold di {k} besar": int(COLD[idx].sum()),
                f"Dari course yang sama": int((KATALOG.loc[idx, "course_id"] ==
                                                KATALOG.at[riwayat[-1], "course_id"]).sum()),
            })
        st.dataframe(pd.DataFrame(ringkas), hide_index=True, width="stretch")
        st.caption(
            "Tidak ada jawaban benar di mode ini, jadi HR dan NDCG tidak bisa dihitung. "
            "Kolom 'dari course yang sama' dibandingkan dengan video terakhir di riwayat."
        )

        st.subheader(f"{k} rekomendasi teratas")
        tampil_top_k(skor, k, kolom_judul)

st.divider()
st.caption(
    "Data: MOOCCubeX (XuetangX, Tsinghua KEG). Judul berbahasa Inggris adalah terjemahan "
    "mesin Helsinki-NLP opus-mt-zh-en dan bisa keliru; pilih 'Mandarin (asli)' di samping "
    "untuk melihat judul sumbernya."
)
