"""Antarmuka penyajian hasil penelitian: analisis aspek dan sentimen saran evaluasi dosen.

CRISP-DM 6. Deployment (bagian 2). Prototipe demonstrasi, bukan sistem penilaian dosen.
Berkas model, agregat ringkasan, dan hasil evaluasi dibaca dari folder artefak/.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from preprocessing_teks import PraProses

ARTEFAK = Path(__file__).resolve().parent / "artefak"
WAJIB = ["model_svm_multilabel.joblib", "label_binarizer.joblib"]

st.set_page_config(page_title="Aspek dan Sentimen Saran EDOM", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    model = joblib.load(ARTEFAK / "model_svm_multilabel.joblib")
    mlb = joblib.load(ARTEFAK / "label_binarizer.joblib")
    return model, mlb


@st.cache_resource(show_spinner="Memuat pengaturan pra-proses...")
def muat_pra_proses():
    return PraProses(ARTEFAK / "konfigurasi_preprocessing.json")


@st.cache_data
def baca_csv(nama, index_col=None):
    p = ARTEFAK / nama
    return pd.read_csv(p, index_col=index_col) if p.exists() else None


@st.cache_data
def baca_json(nama):
    p = ARTEFAK / nama
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def baca_csv_unggah(berkas):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            berkas.seek(0)
            return pd.read_csv(berkas, encoding=enc)
        except Exception:
            continue
    return None


def gambar_confusion(fpfn):
    """Heatmap 2 x 2 per label dari kolom TP, FP, FN, TN."""
    n = len(fpfn)
    kolom = 4
    baris = int(np.ceil(n / kolom))
    fig, axes = plt.subplots(baris, kolom, figsize=(4 * kolom, 3.2 * baris))
    axes = np.array(axes).reshape(-1)
    for ax, (nama, r) in zip(axes, fpfn.iterrows()):
        m = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=int)
        sns.heatmap(m, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Bukan", "Ya"], yticklabels=["Bukan", "Ya"])
        ax.set_title(str(nama), fontsize=9)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def gambar_donat(jml_neg, jml_pos, judul="Persentase Perbandingan"):
    """Donut chart perbandingan sentimen Negatif vs Positif."""
    total = int(jml_neg + jml_pos)
    p_neg = round(jml_neg / total * 100) if total else 0
    p_pos = 100 - p_neg if total else 0

    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    warna_neg, warna_pos = "#4b9be0", "#f4cd47"
    if total == 0:
        ax.text(0.5, 0.5, "Tidak ada data", ha="center", va="center")
        ax.axis("off")
        return fig

    ax.pie(
        [jml_neg, jml_pos],
        colors=[warna_neg, warna_pos],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2),
    )
    ax.text(0, 0.06, f"{total:,}", ha="center", va="center", fontsize=18, fontweight="bold", color="#333333")
    ax.text(0, -0.19, "TOTAL", ha="center", va="center", fontsize=9, fontweight="bold", color="#888888")
    ax.set_title(judul, loc="left", fontsize=11, fontweight="bold", pad=10, color="#333333")
    ax.set(aspect="equal")

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=warna_neg, markersize=9,
               label=f"negatif   {p_neg}% ({int(jml_neg):,})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=warna_pos, markersize=9,
               label=f"positif    {p_pos}% ({int(jml_pos):,})"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.55, 0.5), frameon=False, fontsize=9.5)
    fig.tight_layout()
    return fig


def gambar_batang_aspek(pivot_df, judul="Frekuensi Sentimen per Aspek"):
    """Diagram batang Positif vs Negatif untuk tiap aspek."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    warna = {"Positif": "#2e7d32", "Negatif": "#c62828"}
    kolom = [c for c in ["Positif", "Negatif"] if c in pivot_df.columns]
    pivot_df[kolom].plot(
        kind="bar",
        ax=ax,
        color=[warna[c] for c in kolom],
        width=0.72,
    )
    for container in ax.containers:
        ax.bar_label(container, padding=3, fontsize=8.5)
    ax.set_title(judul, fontsize=11, fontweight="bold")
    ax.set_xlabel("Aspek")
    ax.set_ylabel("Jumlah Kemunculan Label")
    ax.legend(title="Sentimen")
    ax.tick_params(axis="x", rotation=15)
    maks = pivot_df[kolom].to_numpy().max() if not pivot_df.empty else 1
    ax.set_ylim(0, max(1, maks) * 1.15)
    fig.tight_layout()
    return fig


def pecah_label(label):
    aspek, sentimen = label.rsplit("_", 1)
    return aspek.replace("-", " "), sentimen


def prediksi(teks, model, mlb, pp):
    r = pp.proses(teks)
    if not r["teks_final"]:
        return r, None
    x = [r["teks_final"]]
    y = model.predict(x)[0]
    skor = model.decision_function(x)[0]
    tabel = pd.DataFrame({"label": list(mlb.classes_), "skor": skor, "terdeteksi": y == 1})
    tabel[["aspek", "sentimen"]] = tabel["label"].apply(lambda s: pd.Series(pecah_label(s)))
    return r, tabel.sort_values("skor", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ tampilan utama
st.title("Analisis Aspek dan Sentimen Saran Evaluasi Dosen")

model_tersedia = all((ARTEFAK / nama).exists() for nama in WAJIB)
model, mlb = muat_model() if model_tersedia else (None, None)
pp = muat_pra_proses()
if not pp.dari_berkas:
    st.warning("`konfigurasi_preprocessing.json` tidak ditemukan. Pra-proses memakai pengaturan bawaan. "
               "Pastikan sama dengan notebook preprocessing agar hasil konsisten.")

tab0, tab1, tab2, tab3 = st.tabs([
    "Ringkasan Departemen & Fakultas",
    "Analisis komentar",
    "Hasil evaluasi model",
    "Tentang model",
])

# ------------------------------------------------------------------ tab 0 (Departemen & Fakultas)
with tab0:
    rekap = baca_csv("rekap_agregat_dashboard.csv")
    if rekap is None:
        st.info("Berkas `rekap_agregat_dashboard.csv` belum ada di folder `artefak/`. "
                "Jalankan langkah penyimpanan agregat di notebook Modeling (Cell 100) lalu salin ke `artefak/`.")
    else:
        st.markdown(
            "Ringkasan kecenderungan sentimen mahasiswa dan aspek yang perlu ditingkatkan berdasarkan data saran EDOM. "
            "Identitas dosen ditampilkan dalam bentuk kode inisial anonim."
        )
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            opsi_periode = ["Semua"] + sorted(rekap["periode"].dropna().unique().tolist())
            p_pilih = st.selectbox("Periode (Semester)", opsi_periode)
        with f2:
            opsi_jurusan = ["Semua"] + sorted(rekap["jurusan"].dropna().unique().tolist())
            j_pilih = st.selectbox("Departemen / Jurusan", opsi_jurusan)

        df_f = rekap.copy()
        if p_pilih != "Semua":
            df_f = df_f[df_f["periode"] == p_pilih]
        if j_pilih != "Semua":
            df_f = df_f[df_f["jurusan"] == j_pilih]

        with f3:
            opsi_prodi = ["Semua"] + sorted(df_f["prodi"].dropna().unique().tolist())
            prodi_pilih = st.selectbox("Program Studi", opsi_prodi)
        if prodi_pilih != "Semua":
            df_f = df_f[df_f["prodi"] == prodi_pilih]

        with f4:
            opsi_dosen = ["Semua"] + sorted(df_f["kode_dosen"].dropna().unique().tolist())
            dosen_pilih = st.selectbox("Kode Dosen", opsi_dosen)
        if dosen_pilih != "Semua":
            df_f = df_f[df_f["kode_dosen"] == dosen_pilih]

        if df_f.empty:
            st.info("Tidak ada data untuk kombinasi filter tersebut.")
        else:
            pivot_asp = (
                df_f.pivot_table(index="aspek", columns="sentimen", values="jumlah", aggfunc="sum", fill_value=0)
                .reindex(columns=["Positif", "Negatif"], fill_value=0)
            )
            pivot_asp["Total"] = pivot_asp["Positif"] + pivot_asp["Negatif"]
            pivot_asp["% Positif"] = (pivot_asp["Positif"] / pivot_asp["Total"] * 100).round(1)
            pivot_asp["% Negatif"] = (pivot_asp["Negatif"] / pivot_asp["Total"] * 100).round(1)
            pivot_asp = pivot_asp.sort_values(["Negatif", "Total"], ascending=[False, False])

            tot_pos = int(pivot_asp["Positif"].sum())
            tot_neg = int(pivot_asp["Negatif"].sum())
            tot_all = tot_pos + tot_neg
            persen_pos = (tot_pos / tot_all * 100) if tot_all else 0.0
            persen_neg = (tot_neg / tot_all * 100) if tot_all else 0.0

            aspek_prioritas = pivot_asp.index[0]
            neg_prioritas = int(pivot_asp.iloc[0]["Negatif"])
            persen_neg_prioritas = float(pivot_asp.iloc[0]["% Negatif"])

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Kemunculan Opini", f"{tot_all:,}")
            k2.metric("Sentimen Positif", f"{tot_pos:,}", f"{persen_pos:.1f}%")
            k3.metric("Sentimen Negatif", f"{tot_neg:,}", f"{persen_neg:.1f}%", delta_color="inverse")
            k4.metric("Prioritas Peningkatan", aspek_prioritas, f"{neg_prioritas:,} negatif ({persen_neg_prioritas:.1f}%)", delta_color="off")

            if neg_prioritas > 0:
                st.warning(
                    f"**Fokus Peningkatan ({p_pilih}):** Aspek **{aspek_prioritas}** memiliki keluhan negatif terbanyak "
                    f"(**{neg_prioritas:,}** opini negatif atau **{persen_neg_prioritas:.1f}%** pada aspek tersebut)."
                )
            else:
                st.success(f"Pada filter terpilih (**{p_pilih}**), seluruh opini yang terdeteksi model bersentimen positif.")

            col_kiri, col_kanan = st.columns([5, 6])
            with col_kiri:
                lingkup_donat = st.selectbox("Tampilkan Persentase Perbandingan untuk:", ["Semua Aspek"] + pivot_asp.index.tolist())
                if lingkup_donat == "Semua Aspek":
                    fig_d = gambar_donat(tot_neg, tot_pos, f"Persentase Perbandingan ({p_pilih})")
                else:
                    r_asp = pivot_asp.loc[lingkup_donat]
                    fig_d = gambar_donat(int(r_asp["Negatif"]), int(r_asp["Positif"]), f"{lingkup_donat} ({p_pilih})")
                st.pyplot(fig_d)
                plt.close(fig_d)

            with col_kanan:
                fig_b = gambar_batang_aspek(pivot_asp, f"Frekuensi Sentimen per Aspek ({p_pilih})")
                st.pyplot(fig_b)
                plt.close(fig_b)

            st.subheader("Tabel Rincian per Aspek")
            st.dataframe(pivot_asp.reset_index(), hide_index=True)

            if p_pilih == "Semua" and df_f["periode"].nunique() > 1:
                st.subheader("Perbandingan Antar-Periode (Semester)")
                per_tbl = (
                    df_f.pivot_table(index=["aspek", "sentimen"], columns="periode", values="jumlah", aggfunc="sum", fill_value=0)
                    .reset_index()
                )
                st.dataframe(per_tbl, hide_index=True)

            if prodi_pilih == "Semua" and df_f["prodi"].nunique() > 1:
                st.subheader("Ringkasan Keluhan Negatif per Program Studi")
                prodi_tbl = (
                    df_f.pivot_table(index="prodi", columns="sentimen", values="jumlah", aggfunc="sum", fill_value=0)
                    .reindex(columns=["Positif", "Negatif"], fill_value=0)
                )
                prodi_tbl["Total"] = prodi_tbl["Positif"] + prodi_tbl["Negatif"]
                prodi_tbl["% Negatif"] = (prodi_tbl["Negatif"] / prodi_tbl["Total"] * 100).round(1)
                st.dataframe(prodi_tbl.sort_values("% Negatif", ascending=False).reset_index(), hide_index=True)

# ------------------------------------------------------------------ tab 1 (Analisis komentar tunggal & batch)
with tab1:
    if not model_tersedia:
        st.info("Fitur analisis prediksi dinonaktifkan karena dua berkas model tidak disertakan. "
                "Ringkasan departemen, hasil evaluasi, dan informasi model tetap dapat dilihat.")

    st.subheader("Analisis Satu Komentar")
    contoh = {
        "Penjelasan jelas, tetapi tugas terlalu banyak": "Penjelasan dosen jelas dan mudah dipahami, tetapi tugasnya terlalu banyak.",
        "Sering terlambat": "Dosen sering terlambat masuk kelas.",
        "Mohon lebih banyak praktik": "Materi sudah bagus, mohon ditambah contoh praktik.",
    }
    kiri, kanan = st.columns([3, 2])
    with kiri:
        pilih = st.selectbox("Contoh komentar (opsional)", ["(tulis sendiri)"] + list(contoh))
        awal = contoh.get(pilih, "")
        teks = st.text_area("Komentar mahasiswa", value=awal, height=150, max_chars=1000,
                            key=f"teks_{pilih}", placeholder="Tulis atau tempel komentar di sini...")
        tombol = st.button("Analisis", type="primary", disabled=not model_tersedia)

    with kanan:
        st.markdown("**Cara membaca hasil**")
        st.markdown("- Setiap hasil berupa pasangan **aspek** dan **sentimen**.\n"
                    "- Satu komentar dapat memuat lebih dari satu pasangan.\n"
                    "- *Skor margin* menunjukkan jarak ke batas keputusan SVM. Nilai > 0 berarti terdeteksi. "
                    "Skor ini bukan probabilitas.")

    if tombol:
        if not teks.strip():
            st.warning("Tulis komentar terlebih dahulu.")
        else:
            r, tabel = prediksi(teks, model, mlb, pp)
            st.subheader("Hasil analisis")
            if r["tidak_informatif"]:
                st.warning("Teks ini tidak berisi opini (misalnya \"tidak ada\"). Model dilatih dari saran yang berisi opini, "
                           "sehingga hasil prediksi tidak ditampilkan.")
                tabel = None
            else:
                if r["n_token"] < pp.min_token:
                    st.warning(f"Teks sangat pendek ({r['n_token']} kata bermakna). Model dilatih dari saran minimal "
                               f"{pp.min_token} kata bermakna, jadi hasil kurang andal.")
                if tabel is None:
                    st.info("Tidak ada kata bermakna yang tersisa setelah pra-proses.")
                else:
                    terdeteksi = tabel[tabel["terdeteksi"]]
                    if terdeteksi.empty:
                        st.info("Tidak ada pasangan aspek-sentimen yang terdeteksi. Skor semua label ada pada tabel di bawah.")
                    for _, b in terdeteksi.iterrows():
                        teks_hasil = f"**{b['aspek']}**: {b['sentimen']}"
                        if b["sentimen"] == "Positif":
                            st.success(teks_hasil)
                        elif b["sentimen"] == "Negatif":
                            st.error(teks_hasil)
                        else:
                            st.info(teks_hasil)
                    aspek_ganda = terdeteksi.groupby("aspek")["sentimen"].nunique()
                    if (aspek_ganda > 1).any():
                        st.caption("Catatan: aspek yang sama terdeteksi dengan dua sentimen berbeda. "
                                   "Periksa kembali, karena komentar tersebut mungkin bersifat campuran atau prediksinya ragu.")
                    st.markdown("**Skor semua label**")
                    tampil = tabel[["aspek", "sentimen", "skor", "terdeteksi"]].rename(
                        columns={"skor": "skor margin"}).round({"skor margin": 3})
                    st.dataframe(tampil, hide_index=True)

            with st.expander("Tahapan pra-proses teks"):
                st.write({
                    "huruf kecil": r["huruf_kecil"], "setelah cleaning": r["bersih"],
                    "setelah normalisasi": r["normalisasi"], "token": r["token"],
                    "tanpa stopword": r["tanpa_stopword"], "bentuk dasar (masukan model)": r["bentuk_dasar"],
                })

    st.divider()
    st.subheader("Analisis Massal dari File CSV (Untuk Rekap Semester Baru)")
    berkas_csv = st.file_uploader("Unggah file CSV berisi kolom saran mahasiswa", type=["csv"])
    if berkas_csv is not None:
        df_up = baca_csv_unggah(berkas_csv)
        if df_up is None or df_up.empty:
            st.error("File CSV gagal dibaca atau kosong.")
        else:
            kandidat = [c for c in df_up.columns if any(k in c.lower() for k in ("saran", "komentar", "teks"))]
            default_idx = list(df_up.columns).index(kandidat[0]) if kandidat else 0
            kol_teks = st.selectbox("Pilih kolom yang berisi teks saran", df_up.columns.tolist(), index=default_idx)
            if st.button("Proses Seluruh Komentar CSV", disabled=not model_tersedia):
                hasil_info = [pp.proses(t) for t in df_up[kol_teks].fillna("")]
                layak_idx = [i for i, h in enumerate(hasil_info) if not h["tidak_informatif"] and h["teks_final"]]
                label_baris = ["(tidak diprediksi / tidak informatif)"] * len(df_up)

                if layak_idx:
                    x_batch = [hasil_info[i]["teks_final"] for i in layak_idx]
                    y_batch = model.predict(x_batch)
                    kumpulan = []
                    for pos, row_y in zip(layak_idx, y_batch):
                        lbls = [l for l, v in zip(mlb.classes_, row_y) if v == 1]
                        label_baris[pos] = " | ".join(lbls) if lbls else "(tidak ada label terdeteksi)"
                        kumpulan.extend(lbls)

                    st.success(f"Selesai memproses {len(df_up):,} baris ({len(layak_idx):,} berisi opini layak prediksi).")
                    if kumpulan:
                        df_kump = pd.DataFrame([pecah_label(l) for l in kumpulan], columns=["aspek", "sentimen"])
                        piv_up = (
                            df_kump.groupby(["aspek", "sentimen"]).size().unstack(fill_value=0)
                            .reindex(columns=["Positif", "Negatif"], fill_value=0)
                        )
                        c_a, c_b = st.columns(2)
                        with c_a:
                            fig_du = gambar_donat(int(piv_up["Negatif"].sum()), int(piv_up["Positif"].sum()), "Persentase Hasil Unggahan")
                            st.pyplot(fig_du)
                            plt.close(fig_du)
                        with c_b:
                            fig_bu = gambar_batang_aspek(piv_up, "Frekuensi Hasil Unggahan per Aspek")
                            st.pyplot(fig_bu)
                            plt.close(fig_bu)

                df_hasil = df_up.copy()
                df_hasil["prediksi_aspek_sentimen"] = label_baris
                st.dataframe(df_hasil[[kol_teks, "prediksi_aspek_sentimen"]].head(20), hide_index=True)
                st.download_button(
                    "Unduh Hasil Prediksi (.csv)",
                    data=df_hasil.to_csv(index=False).encode("utf-8-sig"),
                    file_name="hasil_prediksi_saran.csv",
                    mime="text/csv",
                )

# ------------------------------------------------------------------ tab 2 (Evaluasi)
with tab2:
    st.markdown("Hasil evaluasi pada **data uji** dari notebook Modeling dan Evaluation. "
                "Label yang dipakai sebagai kunci berasal dari pelabelan otomatis (LDA dan Lexicon), "
                "sehingga metrik menunjukkan kecocokan dengan label otomatis, bukan dengan penilaian manusia.")
    metrik = baca_csv("metrik_keseluruhan.csv", index_col=0)
    if metrik is None:
        st.info("`metrik_keseluruhan.csv` belum ada di folder `artefak/`.")
    else:
        st.subheader("Metrik keseluruhan")
        for baris_metrik in (["accuracy (subset)", "F1 micro", "F1 macro", "hamming loss (pelengkap)"],
                             ["precision micro", "recall micro", "precision macro", "recall macro"]):
            kolom = st.columns(4)
            for kol, nama in zip(kolom, baris_metrik):
                if nama in metrik.index:
                    kol.metric(nama, f"{metrik.loc[nama, 'nilai']:.3f}")
        if "F1 micro (uji tanpa teks kembar)" in metrik.index:
            st.caption("Baris \"tanpa teks kembar\" menghitung ulang metrik tanpa saran uji yang teksnya sama persis "
                       "dengan saran latih (misalnya \"sangat baik\"). Nilai ini pembanding yang lebih ketat.")
        st.dataframe(metrik)

    per_label = baca_csv("metrik_per_label.csv", index_col=0)
    if per_label is not None:
        st.subheader("F1-score per label")
        label_saja = per_label.drop(index=[i for i in per_label.index if "avg" in str(i)], errors="ignore")
        st.bar_chart(label_saja["f1-score"].sort_values())
        st.dataframe(per_label)

    prodi = baca_csv("metrik_per_prodi.csv")
    if prodi is not None:
        st.subheader("Per program studi")
        st.dataframe(prodi, hide_index=True)

    fpfn = baca_csv("fp_fn_per_label.csv", index_col=0)
    if fpfn is not None:
        st.subheader("Confusion matrix per label")
        st.caption("Setiap label punya matriks 2 x 2 (Bukan/Ya). False Positive dan False Negative menjadi titik awal Root Cause Analysis.")
        fig_cm = gambar_confusion(fpfn)
        st.pyplot(fig_cm)
        plt.close(fig_cm)
        st.dataframe(fpfn)

    indikator = baca_csv("indikator_kesalahan.csv")
    if indikator is not None:
        st.subheader("Indikator awal kesalahan")
        st.caption("Faktor yang lebih sering muncul pada saran yang salah diprediksi. Ini bahan analisis, bukan kesimpulan penyebab.")
        st.dataframe(indikator, hide_index=True)

# ------------------------------------------------------------------ tab 3 (Tentang model)
with tab3:

    aspek_kk = baca_csv("aspek_kata_kunci.csv")
    if aspek_kk is not None:
        st.subheader("Aspek dan kata kuncinya")
        st.caption("Nama aspek diberikan peneliti setelah membaca kata kunci dan komentar asli tiap topik LDA. "
                   "Beberapa topik dapat digabung ke satu aspek.")
        st.dataframe(aspek_kk, hide_index=True)

    topik = baca_csv("topik_lda.csv")
    if topik is not None:
        st.subheader("Topik hasil LDA")
        st.dataframe(topik, hide_index=True)

    dist = baca_csv("distribusi_label.csv", index_col=0)
    if dist is not None:
        st.subheader("Distribusi label pada data latih")
        st.bar_chart(dist["jumlah"])

    coh = baca_csv("coherence_per_k.csv")
    if coh is not None:
        st.subheader("Coherence score terhadap jumlah topik")
        st.line_chart(coh.set_index("K"))

    parameter = baca_json("parameter_penelitian.json")
    if parameter is not None:
        with st.expander("Parameter penelitian"):
            st.json(parameter)
