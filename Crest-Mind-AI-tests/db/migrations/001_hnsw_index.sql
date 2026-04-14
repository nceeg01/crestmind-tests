-- =============================================================
-- Migration 001 — HNSW Vector Index
-- CrestMind AI | Run when documents table exceeds 10,000 rows
-- =============================================================
--
-- Why HNSW?
--   With fewer than 10k rows, sequential scan is faster and this
--   index adds write overhead with no read benefit. Above 10k rows,
--   HNSW provides ~10x speedup on similarity queries.
--
-- How to run:
--   1. Check row count first:
--        SELECT COUNT(*) FROM documents;
--   2. If > 10,000, run this file in the Supabase SQL Editor.
--   3. CONCURRENTLY means no table lock during build — safe for production.
--      Expect 2-5 minutes on 100k rows.
--
-- Tuning notes:
--   m = 16           — number of connections per layer (default, good balance)
--   ef_construction = 64  — build-time search width (higher = better recall, slower build)
--   For higher recall at search time, increase ef_search at query time:
--     SET hnsw.ef_search = 100;
--
-- ON-PREMISE SWAP:
--   Same SQL works on any PostgreSQL 15+ instance with pgvector >= 0.5.0.
-- =============================================================

CREATE INDEX CONCURRENTLY IF NOT EXISTS documents_embedding_hnsw
    ON documents
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
