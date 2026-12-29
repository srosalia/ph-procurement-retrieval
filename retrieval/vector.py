"""Local ONNX vector retriever using BAAI/bge-small-en-v1.5 with provenance & matrix checksum validation."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from .corpus import PageRecord, SOURCE_FILES, load_corpus_pages
from .limits import validate_top_k

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
POOLING = "cls"
NORMALIZATION = "l2"
SIMILARITY = "cosine (dot product on L2-normalized vectors)"
MAX_SEQ_LENGTH = 512
MAX_CONTENT_TOKENS = 510  # Reserves [CLS] and [SEP]
CHUNK_STRIDE = 384        # 126-token overlap for pages > 510 tokens
PAGE_AGGREGATION = "max"
EMBEDDING_DIM = 384
INDEX_SCHEMA_VERSION = 2
EMBEDDINGS_CHECKSUM_SPEC = "sha256(dtype=<dtype.str>;shape=<shape>;order=C\\n + contiguous_row_major_bytes)"

REQUIRED_META_FIELDS = {
    "schema_version",
    "model_id",
    "model_revision",
    "model_sha256",
    "tokenizer_sha256",
    "query_prefix",
    "pooling",
    "normalization",
    "similarity",
    "max_seq_length",
    "max_content_tokens",
    "chunk_stride",
    "page_aggregation",
    "embedding_dim",
    "embeddings_sha256",
    "corpus_provenance",
    "indexed_pages",
    "indexed_chunks",
    "chunk_meta",
}


class IndexValidationError(ValueError):
    """Raised when a saved vector index is missing provenance or mismatches current inputs."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def sha256_token_ids(token_ids: List[int]) -> str:
    payload = ",".join(str(t) for t in token_ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def sha256_embedding_matrix(embeddings: np.ndarray) -> str:
    """Compute a row-order-sensitive SHA-256 digest over dtype, shape, and contiguous row-major bytes."""
    arr = np.ascontiguousarray(embeddings)
    h = hashlib.sha256()
    header = f"dtype={arr.dtype.str};shape={arr.shape};order=C\n".encode("ascii")
    h.update(header)
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def rebuild_hint(corpus_dir: Path | None, index_dir: Path) -> str:
    c_str = str(corpus_dir) if corpus_dir is not None else "<corpus_dir>"
    return f"Rebuild the index with: python3 -m retrieval.cli index --corpus-dir {c_str} --index-dir {index_dir}"


def compute_corpus_provenance(corpus_dir: Path, pages: List[PageRecord]) -> Dict[str, Dict[str, Any]]:
    page_counts: Dict[str, int] = {}
    for pg in pages:
        page_counts[pg.source_id] = page_counts.get(pg.source_id, 0) + 1
    prov: Dict[str, Dict[str, Any]] = {}
    for sid, fname in SOURCE_FILES.items():
        pdf_path = corpus_dir / fname
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing corpus PDF: {pdf_path}")
        prov[sid] = {
            "filename": fname,
            "sha256": sha256_file(pdf_path),
            "pages": page_counts.get(sid, 0),
        }
    return prov


def split_token_ids(token_ids: List[int], max_tokens: int = MAX_CONTENT_TOKENS, stride: int = CHUNK_STRIDE) -> List[List[int]]:
    """Deterministically split token IDs into overlapping chunks within model length limits."""
    if not token_ids:
        return [[]]
    if len(token_ids) <= max_tokens:
        return [token_ids]
    chunks: List[List[int]] = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        chunks.append(token_ids[start:end])
        if end == len(token_ids):
            break
        start += stride
    return chunks


def build_chunk_plan(pages: List[PageRecord], tokenizer: Tokenizer) -> Tuple[List[Dict[str, Any]], List[List[int]], int]:
    """Deterministically map corpus pages to chunk metadata records and token ID lists."""
    chunk_records: List[Dict[str, Any]] = []
    token_chunks: List[List[int]] = []
    split_pages = 0
    for pg in pages:
        ids = tokenizer.encode(pg.text, add_special_tokens=False).ids
        chunks = split_token_ids(ids, max_tokens=MAX_CONTENT_TOKENS, stride=CHUNK_STRIDE)
        if len(chunks) > 1:
            split_pages += 1
        for ch_idx, ch in enumerate(chunks):
            chunk_records.append({
                "source_id": pg.source_id,
                "page": pg.page,
                "chunk_index": ch_idx,
                "token_count": len(ch),
                "token_sha256": sha256_token_ids(ch),
            })
            token_chunks.append(ch)
    return chunk_records, token_chunks, split_pages


def aggregate_chunk_scores(chunk_meta: List[Tuple[str, int]], chunk_scores: np.ndarray) -> List[Tuple[str, int, float]]:
    """Aggregate chunk similarity scores into one unique page score via max(chunk_scores)."""
    page_best: Dict[Tuple[str, int], float] = {}
    for (sid, page_num), score in zip(chunk_meta, chunk_scores):
        key = (sid, page_num)
        val = float(score)
        if key not in page_best or val > page_best[key]:
            page_best[key] = val
    ranked = sorted(page_best.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    return [(sid, pg, sc) for (sid, pg), sc in ranked]


class BGEOnnxEmbedder:
    """CPU-only local embedder for BAAI/bge-small-en-v1.5 (CLS pooling + L2 normalization)."""

    def __init__(self, model_dir: Path | None = None):
        if model_dir is not None:
            model_path = Path(model_dir) / "model.onnx"
            tok_path = Path(model_dir) / "tokenizer.json"
            if not model_path.exists() or not tok_path.exists():
                raise FileNotFoundError(
                    f"Specified --model-dir {model_dir} must contain both model.onnx and tokenizer.json."
                )
        else:
            tok_path = Path(hf_hub_download(repo_id=MODEL_ID, filename="tokenizer.json", revision=MODEL_REVISION))
            model_path = Path(hf_hub_download(repo_id=MODEL_ID, filename="onnx/model.onnx", revision=MODEL_REVISION))

        self.model_path = model_path
        self.tokenizer_path = tok_path
        self.model_sha256 = sha256_file(model_path)
        self.tokenizer_sha256 = sha256_file(tok_path)

        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.tokenizer.no_truncation()
        self.cls_id = self.tokenizer.token_to_id("[CLS]")
        self.sep_id = self.tokenizer.token_to_id("[SEP]")
        self.pad_id = self.tokenizer.token_to_id("[PAD]")
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def encode_token_chunks(self, token_chunks: List[List[int]], batch_size: int = 16, *, trace=None) -> np.ndarray:
        """Encode pre-split content token ID lists into L2-normalized float32 embeddings."""
        all_vecs = []
        for i in range(0, len(token_chunks), batch_size):
            batch = token_chunks[i : i + batch_size]
            if trace:
                trace.emit("batch_start", batch=i // batch_size + 1, completed=i, chunks=len(token_chunks))
            seqs = [[self.cls_id] + ch[:MAX_CONTENT_TOKENS] + [self.sep_id] for ch in batch]
            max_len = max(len(s) for s in seqs)
            input_ids = np.full((len(seqs), max_len), self.pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(seqs), max_len), dtype=np.int64)
            token_type_ids = np.zeros((len(seqs), max_len), dtype=np.int64)
            for row_idx, seq in enumerate(seqs):
                input_ids[row_idx, : len(seq)] = seq
                attention_mask[row_idx, : len(seq)] = 1

            outputs = self.session.run(
                None,
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids,
                },
            )
            cls_emb = outputs[0][:, 0, :].astype(np.float32)  # CLS pooling per BGE-v1.5 spec
            norms = np.linalg.norm(cls_emb, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            all_vecs.append(cls_emb / norms)
            if trace:
                trace.emit("batch_computed", batch=i // batch_size + 1,
                           completed=i + len(batch), chunks=len(token_chunks))
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a search query with the official BGE-v1.5 query instruction prefix."""
        ids = self.tokenizer.encode(QUERY_PREFIX + query, add_special_tokens=False).ids[:MAX_CONTENT_TOKENS]
        return self.encode_token_chunks([ids], batch_size=1)[0]


def validate_index_provenance(
    meta: Dict[str, Any],
    embeddings: np.ndarray,
    corpus_dir: Path,
    pages: List[PageRecord],
    embedder: BGEOnnxEmbedder,
    index_dir: Path,
) -> List[Tuple[str, int]]:
    """Validate saved index metadata, hashes, array shape, embedding checksum, and chunk-to-page alignment."""
    hint = rebuild_hint(corpus_dir, index_dir)

    missing = sorted(REQUIRED_META_FIELDS - set(meta.keys()))
    if missing == ["embeddings_sha256"] and meta.get("schema_version") == INDEX_SCHEMA_VERSION:
        raise IndexValidationError(
            f"Missing embedding matrix checksum ('embeddings_sha256') in {index_dir}. {hint}"
        )
    if missing or meta.get("schema_version") != INDEX_SCHEMA_VERSION:
        raise IndexValidationError(
            f"Legacy or incomplete vector index in {index_dir} (missing fields: {missing or 'schema_version mismatch'}). {hint}"
        )
    if not isinstance(meta.get("embeddings_sha256"), str) or not meta["embeddings_sha256"].strip():
        raise IndexValidationError(
            f"Missing embedding matrix checksum ('embeddings_sha256') in {index_dir}. {hint}"
        )

    # 1. Verify model & tokenizer identity and actual file fingerprints
    if meta["model_id"] != MODEL_ID or meta["model_revision"] != MODEL_REVISION:
        raise IndexValidationError(
            f"Model identity mismatch: index built with {meta['model_id']}@{meta['model_revision']}, "
            f"expected {MODEL_ID}@{MODEL_REVISION}. {hint}"
        )
    if meta["model_sha256"] != embedder.model_sha256:
        raise IndexValidationError(
            f"Model binary SHA-256 mismatch: index={meta['model_sha256']}, active={embedder.model_sha256} "
            f"({embedder.model_path}). {hint}"
        )
    if meta["tokenizer_sha256"] != embedder.tokenizer_sha256:
        raise IndexValidationError(
            f"Tokenizer SHA-256 mismatch: index={meta['tokenizer_sha256']}, active={embedder.tokenizer_sha256} "
            f"({embedder.tokenizer_path}). {hint}"
        )

    # 2. Verify embedding & chunking configuration
    expected_cfg = {
        "query_prefix": QUERY_PREFIX,
        "pooling": POOLING,
        "normalization": NORMALIZATION,
        "similarity": SIMILARITY,
        "max_seq_length": MAX_SEQ_LENGTH,
        "max_content_tokens": MAX_CONTENT_TOKENS,
        "chunk_stride": CHUNK_STRIDE,
        "page_aggregation": PAGE_AGGREGATION,
        "embedding_dim": EMBEDDING_DIM,
    }
    for k, exp_v in expected_cfg.items():
        if meta.get(k) != exp_v:
            raise IndexValidationError(
                f"Embedding/chunking config mismatch for '{k}': index={meta.get(k)!r}, expected={exp_v!r}. {hint}"
            )

    # 3. Verify corpus source IDs, filenames, PDF byte hashes, and page counts
    actual_prov = compute_corpus_provenance(corpus_dir, pages)
    saved_prov = meta["corpus_provenance"]
    if set(saved_prov.keys()) != set(actual_prov.keys()):
        raise IndexValidationError(
            f"Corpus source_id set mismatch: index={sorted(saved_prov.keys())}, active={sorted(actual_prov.keys())}. {hint}"
        )
    for sid, act in actual_prov.items():
        sav = saved_prov[sid]
        if sav.get("filename") != act["filename"] or sav.get("sha256") != act["sha256"] or sav.get("pages") != act["pages"]:
            raise IndexValidationError(
                f"Corpus PDF mismatch for '{sid}' ({act['filename']}): "
                f"index sha256={sav.get('sha256')} (pages={sav.get('pages')}), "
                f"active sha256={act['sha256']} (pages={act['pages']}). {hint}"
            )

    # 4. Validate embedding array shape, finiteness, and row-order-sensitive matrix checksum
    saved_chunks = meta["chunk_meta"]
    if not isinstance(saved_chunks, list):
        raise IndexValidationError(f"Invalid chunk_meta format in {index_dir}. {hint}")
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise IndexValidationError(
            f"Embedding array shape mismatch: got {embeddings.shape}, expected (*, {EMBEDDING_DIM}). {hint}"
        )
    if embeddings.shape[0] != len(saved_chunks) or embeddings.shape[0] != meta["indexed_chunks"]:
        raise IndexValidationError(
            f"Embedding row count mismatch: array has {embeddings.shape[0]} rows, "
            f"chunk_meta has {len(saved_chunks)}, indexed_chunks={meta['indexed_chunks']}. {hint}"
        )
    if not np.all(np.isfinite(embeddings)):
        raise IndexValidationError(f"Embedding array contains NaN or infinite values in {index_dir}. {hint}")

    actual_emb_sha = sha256_embedding_matrix(embeddings)
    if meta["embeddings_sha256"] != actual_emb_sha:
        raise IndexValidationError(
            f"Embedding matrix checksum mismatch: index={meta['embeddings_sha256']}, actual={actual_emb_sha}. {hint}"
        )

    # 5. Validate page references and exact chunk-to-page correspondence against current corpus + tokenizer
    expected_chunks, _, _ = build_chunk_plan(pages, embedder.tokenizer)
    if len(saved_chunks) != len(expected_chunks):
        raise IndexValidationError(
            f"Chunk count mismatch against current corpus/tokenizer: index={len(saved_chunks)}, expected={len(expected_chunks)}. {hint}"
        )
    chunk_pairs: List[Tuple[str, int]] = []
    for row_idx, (sav_ch, exp_ch) in enumerate(zip(saved_chunks, expected_chunks)):
        if not isinstance(sav_ch, dict):
            raise IndexValidationError(f"Legacy chunk_meta entry at row {row_idx} in {index_dir}. {hint}")
        sid = sav_ch.get("source_id")
        pg = sav_ch.get("page")
        if sid not in actual_prov or not isinstance(pg, int) or pg < 1 or pg > actual_prov[sid]["pages"]:
            raise IndexValidationError(
                f"Invalid page reference at chunk row {row_idx}: ({sid!r}, {pg!r}). {hint}"
            )
        if sav_ch != exp_ch:
            raise IndexValidationError(
                f"Chunk-to-page metadata mismatch at row {row_idx}: "
                f"index={sav_ch}, expected={exp_ch}. {hint}"
            )
        chunk_pairs.append((sid, pg))

    return chunk_pairs


class VectorRetriever:
    """Exact cosine-similarity retriever over validated chunked PDF page embeddings."""

    def __init__(self, embedder: BGEOnnxEmbedder, chunk_meta: List[Tuple[str, int]], embeddings: np.ndarray):
        self.embedder = embedder
        self.chunk_meta = chunk_meta
        self.embeddings = embeddings  # shape (num_chunks, 384), L2-normalized

    @classmethod
    def build_and_save(
        cls,
        corpus_dir: Path,
        index_dir: Path,
        pages: List[PageRecord] | None = None,
        model_dir: Path | None = None,
        *, trace=None, checkpoint=False,
    ) -> "VectorRetriever":
        if pages is None:
            pages = load_corpus_pages(corpus_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        if trace:
            trace.emit("model_load")
        embedder = BGEOnnxEmbedder(model_dir=model_dir)
        if trace:
            trace.context.update(model_sha256=embedder.model_sha256,
                                 tokenizer_sha256=embedder.tokenizer_sha256)
            trace.emit("chunk_plan")
        chunk_records, token_chunks, split_pages = build_chunk_plan(pages, embedder.tokenizer)
        corpus_prov = compute_corpus_provenance(corpus_dir, pages)

        if trace:
            trace.emit("planned", chunks=len(chunk_records), pages=len(pages))
        if checkpoint:
            from .recovery import encode
            embeddings = encode(trace, embedder, chunk_records, token_chunks, EMBEDDING_DIM)
        else:
            embeddings = np.ascontiguousarray(embedder.encode_token_chunks(token_chunks, trace=trace), dtype=np.float32)
        if trace:
            trace.emit("write_index")
        emb_sha256 = sha256_embedding_matrix(embeddings)
        np.savez(index_dir / "vector_index.npz", embeddings=embeddings)
        meta = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "model_sha256": embedder.model_sha256,
            "tokenizer_sha256": embedder.tokenizer_sha256,
            "query_prefix": QUERY_PREFIX,
            "pooling": POOLING,
            "normalization": NORMALIZATION,
            "similarity": SIMILARITY,
            "max_seq_length": MAX_SEQ_LENGTH,
            "max_content_tokens": MAX_CONTENT_TOKENS,
            "chunk_stride": CHUNK_STRIDE,
            "page_aggregation": PAGE_AGGREGATION,
            "embedding_dim": EMBEDDING_DIM,
            "embeddings_checksum_spec": EMBEDDINGS_CHECKSUM_SPEC,
            "embeddings_sha256": emb_sha256,
            "corpus_provenance": corpus_prov,
            "indexed_pages": len(pages),
            "split_pages_count": split_pages,
            "indexed_chunks": len(chunk_records),
            "chunk_meta": chunk_records,
        }
        (index_dir / "vector_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        chunk_pairs = [(r["source_id"], r["page"]) for r in chunk_records]
        return cls(embedder=embedder, chunk_meta=chunk_pairs, embeddings=embeddings)

    @classmethod
    def load(
        cls,
        index_dir: Path,
        corpus_dir: Path,
        pages: List[PageRecord] | None = None,
        model_dir: Path | None = None,
    ) -> "VectorRetriever":
        meta_path = index_dir / "vector_meta.json"
        npz_path = index_dir / "vector_index.npz"
        if not meta_path.exists() or not npz_path.exists():
            raise IndexValidationError(
                f"Vector index files not found in {index_dir}. {rebuild_hint(corpus_dir, index_dir)}"
            )
        if pages is None:
            pages = load_corpus_pages(corpus_dir)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeddings = np.load(npz_path)["embeddings"]
        embedder = BGEOnnxEmbedder(model_dir=model_dir)
        chunk_pairs = validate_index_provenance(
            meta=meta,
            embeddings=embeddings,
            corpus_dir=corpus_dir,
            pages=pages,
            embedder=embedder,
            index_dir=index_dir,
        )
        return cls(embedder=embedder, chunk_meta=chunk_pairs, embeddings=embeddings)

    def retrieve(self, query: str, top_k: int | None = None) -> List[Tuple[str, int, float]]:
        validate_top_k(top_k)
        q_vec = self.embedder.encode_query(query)
        scores = self.embeddings @ q_vec  # Exact cosine similarity
        ranked = aggregate_chunk_scores(self.chunk_meta, scores)
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked
