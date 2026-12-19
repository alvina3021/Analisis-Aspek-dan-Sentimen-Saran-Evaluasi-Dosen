"""Pra-proses teks untuk inferensi.

Urutannya harus identik dengan notebook preprocessing:
huruf kecil -> cleaning -> normalisasi -> tokenisasi -> stopword -> stemming.
Jika berkas konfigurasi_preprocessing.json tersedia, kamus dan stopword dibaca dari sana
sehingga sama persis dengan yang dipakai saat melatih model.
"""
import json
import re
from pathlib import Path

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Nilai bawaan, sama dengan bawaan notebook preprocessing. Dipakai hanya jika berkas konfigurasi tidak ada.
KAMUS_NORMALISASI_BAWAAN = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "tak": "tidak",
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena", "tp": "tapi", "tpi": "tapi",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "blm": "belum",
    "bgt": "sekali", "bngt": "sekali", "banget": "sekali",
    "jg": "juga", "aja": "saja", "kalo": "kalau", "klo": "kalau",
    "emg": "memang", "gmn": "bagaimana", "gimana": "bagaimana",
    "kyk": "seperti", "kayak": "seperti", "jd": "jadi", "lg": "lagi",
    "org": "orang", "bs": "bisa", "bgs": "bagus", "tgs": "tugas",
}
STOP_DOMAIN = {"dosen", "dosennya", "kuliah", "perkuliahan", "matkul",
               "mahasiswa", "pak", "bu", "ibu", "bapak"}
PARTIKEL = {"nya", "sih", "dong", "deh", "nih", "kok", "lah", "yah", "ya",
            "kan", "tuh", "lho", "loh", "nah", "mah"}
KATA_NEGASI_BAWAAN = {"tidak", "bukan", "belum", "jangan", "tanpa", "kurang"}
PERTAHANKAN = KATA_NEGASI_BAWAAN | {
    "jelas", "baik", "banyak", "lama", "sering", "jarang", "kadang", "tepat", "waktu",
    "selalu", "cukup", "sedikit", "terlalu", "sangat", "sekali", "lebih", "cepat"}

POLA_TIDAK_INFORMATIF = re.compile(
    r"^(tidak|belum|nihil)(\s+ada)?"
    r"(\s+(hambatan|kendala|masalah|saran|komentar|masukan|kritik|apa\s?apa))?"
    r"(\s+sama\s+sekali)?$")


class PraProses:
    def __init__(self, path_konfigurasi=None):
        self.dari_berkas = False
        if path_konfigurasi and Path(path_konfigurasi).exists():
            k = json.loads(Path(path_konfigurasi).read_text(encoding="utf-8"))
            self.kamus = k["kamus_normalisasi"]
            self.stopword = set(k["stopword"])
            self.negasi = set(k["kata_negasi"])
            self.kecuali_stem = k.get("kecuali_stem", {})
            self.tambahan_tidak_informatif = set(k.get("tambahan_tidak_informatif", []))
            self.min_token = int(k.get("min_token", 2))
            self.dari_berkas = True
        else:
            self.kamus = dict(KAMUS_NORMALISASI_BAWAAN)
            stop_sastrawi = set(StopWordRemoverFactory().get_stop_words())
            self.stopword = (stop_sastrawi | STOP_DOMAIN | PARTIKEL) - PERTAHANKAN
            self.negasi = set(KATA_NEGASI_BAWAAN)
            self.kecuali_stem = {"jaringan": "jaringan"}
            self.tambahan_tidak_informatif = set()
            self.min_token = 2
        self._stemmer = StemmerFactory().create_stemmer()
        self._cache = {}

    # --- tiap tahap dipisah agar bisa ditampilkan di antarmuka ---
    @staticmethod
    def cleaning(teks):
        teks = re.sub(r"https?://\S+|www\.\S+", " ", teks)
        teks = re.sub(r"@\w+|#\w+", " ", teks)
        teks = re.sub(r"[^a-z\s]", " ", teks)
        teks = re.sub(r"(.)\1{2,}", r"\1", teks)
        return re.sub(r"\s+", " ", teks).strip()

    def normalisasi(self, teks):
        return " ".join(self.kamus.get(k, k) for k in teks.split())

    def stem(self, kata):
        if kata not in self._cache:
            self._cache[kata] = self.kecuali_stem.get(kata, self._stemmer.stem(kata))
        return self._cache[kata]

    def proses(self, teks):
        asli = "" if teks is None else str(teks)
        huruf_kecil = asli.lower()
        bersih = self.cleaning(huruf_kecil)
        norm = self.normalisasi(bersih)
        token = re.findall(r"[a-z]+", norm)
        tanpa_stopword = [t for t in token if t not in self.stopword and len(t) > 1]
        bentuk_dasar = [self.stem(t) for t in tanpa_stopword]
        bentuk_dasar = [t for t in bentuk_dasar if t not in self.stopword and len(t) > 1]
        return {
            "asli": asli,
            "huruf_kecil": huruf_kecil,
            "bersih": bersih,
            "normalisasi": norm,
            "token": token,
            "tanpa_stopword": tanpa_stopword,
            "bentuk_dasar": bentuk_dasar,
            "teks_final": " ".join(bentuk_dasar),
            "n_token": len(bentuk_dasar),
            "tidak_informatif": (norm == "" or bool(POLA_TIDAK_INFORMATIF.match(norm))
                                 or norm in self.tambahan_tidak_informatif),
        }
