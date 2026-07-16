import os
import re
import math
import pickle
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from collections import defaultdict, Counter

# ── NLP / IR libs ─────────────────────────────────────────────────────────────
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer   # works for Indo too as fallback

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from gensim.models import Word2Vec

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH   = os.environ.get("CSV_PATH", "indonesian_news.csv")
MAX_DOCS   = int(os.environ.get("MAX_DOCS", 5000))   # cap for speed
TOP_K      = 10                                        # results per query

# ── Indonesian stopwords (NLTK + extras) ─────────────────────────────────────
INDO_STOP = set(stopwords.words('indonesian')) if 'indonesian' in stopwords.fileids() else set()
INDO_STOP.update([
    "yang","dan","di","ke","dari","dengan","untuk","ini","itu","pada","dalam",
    "adalah","akan","juga","karena","oleh","sebagai","tersebut","atau","sudah",
    "tidak","bisa","ada","saat","tahun","hal","mereka","kami","kita","saya",
    "dia","ia","anda","itu","bahwa","jika","maka","namun","tetapi","sehingga",
    "antara","setelah","sebelum","ketika","lebih","sangat","hanya","pun",
    "hingga","sejak","melainkan","melalui","tentang","seperti","telah","sedang",
])

stemmer = PorterStemmer()

# ══════════════════════════════════════════════════════════════════════════════
# TEXT PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Lowercase, strip HTML, keep only alpha + space."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)         # remove HTML
    text = re.sub(r"[^a-z\s]", " ", text)         # keep letters only
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Clean → tokenize → remove stopwords → stem."""
    tokens = word_tokenize(clean_text(text))
    tokens = [t for t in tokens if t not in INDO_STOP and len(t) > 2]
    tokens = [stemmer.stem(t) for t in tokens]
    return tokens


def tokens_to_str(tokens: list[str]) -> str:
    return " ".join(tokens)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset(path: str) -> pd.DataFrame:
    """
    Load CSV and infer which column holds the main text body.
    Tries common column names: content, text, body, article, full_text, berita.
    Falls back to the longest-text column.
    """
    df = pd.read_csv(path, nrows=MAX_DOCS, on_bad_lines='skip')
    df = df.dropna(how="all")

    # Try to find title + content columns
    lower_cols = {c.lower(): c for c in df.columns}
    
    text_candidates = ["content","text","body","article","full_text","berita","konten","isi"]
    title_candidates = ["title","judul","headline","head"]

    text_col  = next((lower_cols[c] for c in text_candidates if c in lower_cols), None)
    title_col = next((lower_cols[c] for c in title_candidates if c in lower_cols), None)

    if text_col is None:
        # pick column with max avg string length
        str_cols = df.select_dtypes(include="object").columns.tolist()
        avg_lens = {c: df[c].dropna().astype(str).str.len().mean() for c in str_cols}
        text_col = max(avg_lens, key=avg_lens.get)

    if title_col is None:
        title_col = text_col   # fall back to text col

    df["_text"]  = df[text_col].fillna("").astype(str)
    df["_title"] = df[title_col].fillna("").astype(str)
    df["_id"]    = df.index.astype(str)
    df["_doc_id"]= df.index

    # keep relevant columns only
    keep = ["_id","_doc_id","_title","_text"]
    extra = [c for c in df.columns if c not in keep + [text_col, title_col]][:3]
    return df[keep + extra].reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# IR MODELS
# ══════════════════════════════════════════════════════════════════════════════

class IRSystem:
    def __init__(self):
        self.df          = None
        self.corpus_raw  = []    # raw text per doc
        self.corpus_tok  = []    # list of token-lists per doc
        self.corpus_str  = []    # joined token strings per doc

        # TF-IDF
        self.tfidf_vec   = None
        self.tfidf_mat   = None

        # Word2Vec
        self.w2v_sg      = None   # Skip-gram
        self.w2v_cbow    = None   # CBOW
        self.doc_vecs_sg = None
        self.doc_vecs_cbow = None

        self.ready = False

    # ── helpers ───────────────────────────────────────────────────────────────

    def _doc_vector(self, model: Word2Vec, tokens: list[str]) -> np.ndarray:
        """Average word vectors for a document; zeros if no token in vocab."""
        vecs = [model.wv[t] for t in tokens if t in model.wv]
        if not vecs:
            return np.zeros(model.vector_size)
        return np.mean(vecs, axis=0)

    def _w2v_search(self, model: Word2Vec, doc_vecs: np.ndarray,
                    query_tokens: list[str], top_k: int) -> list[dict]:
        qvec = self._doc_vector(model, query_tokens)
        if np.linalg.norm(qvec) == 0:
            return []
        
        # cosine similarity
        norms = np.linalg.norm(doc_vecs, axis=1) + 1e-10
        scores = doc_vecs @ qvec / (norms * np.linalg.norm(qvec))
        top_idx = np.argsort(scores)[::-1][:top_k]
        return self._format_results(top_idx, scores)

    def _format_results(self, indices, scores) -> list[dict]:
        results = []
        for rank, i in enumerate(indices, 1):
            score = float(scores[i])
            if score <= 0:
                continue
            row = self.df.iloc[i]
            snippet = row["_text"][:250].strip() + "…"
            results.append({
                "rank"    : rank,
                "doc_id"  : int(i),
                "title"   : row["_title"][:120],
                "snippet" : snippet,
                "score"   : round(score, 6),
            })
        return results

    # ── build ─────────────────────────────────────────────────────────────────

    def build(self, df: pd.DataFrame):
        self.df         = df
        self.corpus_raw = df["_text"].tolist()

        print("[IR] Tokenising corpus…")
        self.corpus_tok = [tokenize(t) for t in self.corpus_raw]
        self.corpus_str = [tokens_to_str(t) for t in self.corpus_tok]

        print("[IR] Building TF-IDF…")
        self.tfidf_vec = TfidfVectorizer(max_features=20_000)
        self.tfidf_mat = self.tfidf_vec.fit_transform(self.corpus_str)

        print("[IR] Training Word2Vec Skip-gram…")
        self.w2v_sg = Word2Vec(
            sentences=self.corpus_tok,
            vector_size=150,
            window=5,
            min_count=2,
            sg=1,           # Skip-gram
            workers=4,
            epochs=5,
        )

        print("[IR] Training Word2Vec CBOW…")
        self.w2v_cbow = Word2Vec(
            sentences=self.corpus_tok,
            vector_size=150,
            window=5,
            min_count=2,
            sg=0,           # CBOW
            workers=4,
            epochs=5,
        )

        print("[IR] Pre-computing document vectors…")
        n = len(self.corpus_tok)
        self.doc_vecs_sg   = np.vstack([self._doc_vector(self.w2v_sg,   t) for t in self.corpus_tok])
        self.doc_vecs_cbow = np.vstack([self._doc_vector(self.w2v_cbow, t) for t in self.corpus_tok])

        self.ready = True
        print(f"[IR] Ready — {n} docs indexed.")

    # ── search ────────────────────────────────────────────────────────────────

    def search_tfidf(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_tok = tokens_to_str(tokenize(query))
        q_vec = self.tfidf_vec.transform([q_tok])
        scores_mat = cosine_similarity(q_vec, self.tfidf_mat).flatten()
        top_idx = np.argsort(scores_mat)[::-1][:top_k]
        return self._format_results(top_idx, scores_mat)

    def search_w2v_sg(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_tok = tokenize(query)
        return self._w2v_search(self.w2v_sg, self.doc_vecs_sg, q_tok, top_k)

    def search_w2v_cbow(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_tok = tokenize(query)
        return self._w2v_search(self.w2v_cbow, self.doc_vecs_cbow, q_tok, top_k)


# ── Global singleton ──────────────────────────────────────────────────────────
ir = IRSystem()


def init_ir():
    global ir
    if not os.path.exists(CSV_PATH):
        print(f"[WARN] CSV not found at '{CSV_PATH}'. Using demo data.")
        demo_data = {
            "_id": list(map(str, range(10))),
            "_doc_id": list(range(10)),
            "_title": [
                "Pemerintah Naikkan Anggaran Pendidikan",
                "Teknologi AI Semakin Berkembang di Indonesia",
                "Inflasi Naik Tipis di Kuartal Kedua",
                "Tim Nasional Sepak Bola Menang Dramatis",
                "Bencana Banjir Melanda Jakarta Utara",
                "Startup Fintech Indonesia Raih Pendanaan",
                "Kebijakan Baru Impor Kendaraan Listrik",
                "Festival Budaya Nusantara Digelar di Bali",
                "Rupiah Menguat Terhadap Dolar Amerika",
                "Penelitian Vaksin Dengue Capai Tahap Baru",
            ],
            "_text": [
                "Pemerintah Indonesia mengumumkan kenaikan anggaran pendidikan sebesar 20 persen untuk tahun depan guna meningkatkan kualitas guru dan infrastruktur sekolah.",
                "Kecerdasan buatan atau artificial intelligence semakin banyak digunakan di berbagai sektor industri di Indonesia termasuk kesehatan dan keuangan.",
                "Bank Indonesia melaporkan inflasi naik tipis sebesar 0.2 persen pada kuartal kedua tahun ini akibat kenaikan harga pangan dan energi.",
                "Timnas Indonesia berhasil memenangkan pertandingan dramatis melawan Vietnam dengan skor 2-1 di semifinal Piala AFF.",
                "Banjir besar melanda wilayah Jakarta Utara setelah hujan deras mengguyur selama 12 jam berturut-turut menyebabkan ribuan warga mengungsi.",
                "Startup fintech asal Jakarta berhasil meraih pendanaan seri B senilai 50 juta dolar dari investor Asia Tenggara untuk ekspansi regional.",
                "Pemerintah menetapkan kebijakan baru terkait impor kendaraan listrik dengan memberikan insentif pajak untuk mendorong adopsi energi hijau.",
                "Festival Budaya Nusantara ke-10 resmi digelar di Denpasar Bali menampilkan ribuan seniman dari seluruh penjuru Indonesia.",
                "Nilai tukar rupiah menguat 150 poin terhadap dolar Amerika Serikat seiring membaiknya kondisi ekonomi global dan surplus neraca dagang.",
                "Tim peneliti dari Universitas Indonesia mengumumkan terobosan baru dalam pengembangan vaksin dengue yang lebih efektif dan terjangkau.",
            ],
        }
        df = pd.DataFrame(demo_data)
    else:
        df = load_dataset(CSV_PATH)
    ir.build(df)


# ══════════════════════════════════════════════════════════════════════════════
# FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    status = {
        "ready"    : ir.ready,
        "n_docs"   : len(ir.df) if ir.ready else 0,
        "csv_path" : CSV_PATH,
    }
    return render_template("index.html", status=status)


@app.route("/api/search", methods=["POST"])
def api_search():
    if not ir.ready:
        return jsonify({"error": "Model not ready yet. Please wait."}), 503

    data  = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    method = data.get("method", "all")   # tfidf | sg | cbow | all
    top_k  = min(int(data.get("top_k", TOP_K)), 20)

    if not query:
        return jsonify({"error": "Query kosong."}), 400

    q_tokens = tokenize(query)

    result = {"query": query, "q_tokens": q_tokens, "method": method}

    if method in ("tfidf", "all"):
        result["tfidf"] = ir.search_tfidf(query, top_k)
    if method in ("sg", "all"):
        result["skipgram"] = ir.search_w2v_sg(query, top_k)
    if method in ("cbow", "all"):
        result["cbow"] = ir.search_w2v_cbow(query, top_k)

    return jsonify(result)


@app.route("/api/status")
def api_status():
    return jsonify({
        "ready" : ir.ready,
        "n_docs": len(ir.df) if ir.ready else 0,
    })


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    init_ir()
    app.run(debug=False, port=5000)
