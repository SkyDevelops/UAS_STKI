# IR Compare — TF-IDF vs Word2Vec

Aplikasi **Information Retrieval** berbasis Flask yang membandingkan relevansi dokumen menggunakan:

- **TF-IDF** + Cosine Similarity
- **Word2Vec Skip-gram** + Cosine Similarity
- **Word2Vec CBOW** + Cosine Similarity

---

## 🚀 Cara Menjalankan

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Siapkan dataset
Letakkan file `indonesian_news.csv` di folder yang sama dengan `app.py`.

> Atau ubah path-nya via environment variable:
> ```bash
> export CSV_PATH=/path/to/your/indonesian_news.csv
> ```

### 3. Jalankan aplikasi
```bash
python app.py
```

Buka browser ke: **http://localhost:5000**

---

## 📁 Struktur Kolom CSV

Aplikasi otomatis mendeteksi kolom teks. Prioritas kolom yang dicari:

| Kolom | Keterangan |
|-------|-----------|
| `content` / `text` / `body` / `berita` | Isi artikel (auto-detected) |
| `title` / `judul` / `headline` | Judul artikel (auto-detected) |

Jika kolom tidak ditemukan, sistem akan menggunakan kolom dengan teks terpanjang.

---

## ⚙️ Konfigurasi

Edit bagian Config di `app.py`:

```python
CSV_PATH = "indonesian_news.csv"   # path ke dataset
MAX_DOCS = 5000                    # max dokumen yang diindeks
TOP_K    = 10                      # jumlah hasil per query
```

---

## 📊 Cara Kerja

### Preprocessing
1. Lowercase + hapus HTML + hapus karakter non-alpha
2. Tokenisasi (NLTK `word_tokenize`)
3. Hapus stopwords Indonesia + English
4. Stemming (PorterStemmer)

### TF-IDF
- Bangun TF-IDF matrix dari seluruh corpus
- Query diubah ke TF-IDF vector
- Hitung **Cosine Similarity** antara query vector dan semua dokumen
- Ranking descending

### Word2Vec Skip-gram & CBOW
- Train Word2Vec model (`vector_size=150, window=5, epochs=5`)
- Setiap dokumen direpresentasikan sebagai **rata-rata word vectors**
- Query juga diubah ke average vector
- Hitung **Cosine Similarity** antara query vector dan document vectors

---

## 🔍 Fitur UI

- **Pencarian real-time** dengan 3 panel hasil berdampingan
- **Token chips**: menampilkan hasil preprocessing query
- **Score bar**: visualisasi skor relevansi per dokumen
- **Comparison table**: overlap Top-5 antar ketiga metode
- **Status bar**: indikator kesiapan model + jumlah dokumen

---

## 📝 Catatan UAS

Dataset yang digunakan **sama** untuk ketiga metode (TF-IDF, Skip-gram, CBOW), memungkinkan perbandingan relevansi yang fair. Perbedaan hasil antara metode mencerminkan perbedaan pendekatan representasi teks:

- TF-IDF → berbasis frekuensi kata, exact match
- Skip-gram → prediksi konteks dari kata, tangkap semantic similarity
- CBOW → prediksi kata dari konteks, cenderung lebih smooth
