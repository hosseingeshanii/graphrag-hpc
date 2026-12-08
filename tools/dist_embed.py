"""Distributed text embedding: K worker processes, each with its own embedding client.

Drop-in replacement for graphrag's embed_text operation (patched in by
tools/graphrag_hpc.py when EMBED_MODE=dist).

Stock graphrag embeds from its single process: it buffers batch_size * concurrent_requests
rows, sends them, and then, still in that process, converts the vectors and writes them to
the vector store before it sends the next buffer, so the embedding GPU idles while one CPU
core does the rest (the stage takes ~40% of a run on the large corpora).

What changes: the rows are cut into blocks; K worker processes pull the next block from a
shared queue, embed it with graphrag's own run_embed_text and graphrag's own embedding
client (its own event loop and HTTP connections), and send the vectors back; the parent
writes them to the vector store in the original row order while the workers keep sending.
What stays the same: graphrag's text splitting, batching (batch_size, batch_max_tokens),
model, and the documents written to the vector store (same ids, same vectors, same order).
Like our other workers, they do not write graphrag's on-disk response cache, which is only
used to resume an interrupted run.

env: EMBED_BACKENDS  comma-separated embedding-server base URLs (workers are spread over them)
     EMBED_WORKERS   number of worker processes (default 8)
     EMBED_TRUNCATE  ask the server to truncate inputs to this many tokens (default 8192)
     GRAPHRAG_ROOT   graphrag root (settings.yaml)
"""
import asyncio
import csv
import multiprocessing as mp
import os
import time

BLOCK_BATCHES = 64          # a block = 64 API batches of batch_size texts (1,024 rows by default)
THREADS_PER_WORKER = 64     # requests in flight per worker (graphrag's num_threads per call)


def _make_model(url):
    from graphrag.config.load_config import load_config
    from graphrag_llm.embedding import create_embedding
    cfg = load_config(root_dir=os.environ["GRAPHRAG_ROOT"])
    mc = cfg.get_embedding_model_config(cfg.embed_text.embedding_model_id)
    args = dict(mc.call_args or {})
    trunc = int(os.environ.get("EMBED_TRUNCATE", "8192"))
    if trunc > 0:
        args["extra_body"] = {**args.get("extra_body", {}), "truncate_prompt_tokens": trunc}
    return create_embedding(mc.model_copy(update={"api_base": url.rstrip("/") + "/v1",
                                                  "call_args": args}))


async def _worker_async(k, model, task_q, out_q):
    import numpy as np
    from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
    from graphrag.index.operations.embed_text.run_embed_text import run_embed_text
    loop, cb = asyncio.get_running_loop(), NoopWorkflowCallbacks()
    while True:
        item = await loop.run_in_executor(None, task_q.get)
        field, b, texts, batch_size, batch_max_tokens, t0 = item
        ts = time.time()
        res = await run_embed_text(texts, cb, model, model.tokenizer, batch_size,
                                   batch_max_tokens, THREADS_PER_WORKER)
        vecs = [None if v is None else np.asarray(v) for v in (res.embeddings or [None] * len(texts))]
        out_q.put(("result", k, (field, b), (vecs, ts - t0, time.time() - t0)))


def _worker(k, url, task_q, out_q):
    """Started at launch (warm_embed_workers): pays graphrag's import and client set-up
    while the LLM stages run, then serves every embedded field."""
    model = _make_model(url)
    out_q.put(("ready", k, None, None))
    asyncio.run(_worker_async(k, model, task_q, out_q))


_POOL = None   # (procs, task_q, out_q)


def warm_embed_workers():
    global _POOL
    if _POOL is None:
        backends = [u for u in os.environ["EMBED_BACKENDS"].split(",") if u]
        n = int(os.environ.get("EMBED_WORKERS", "8"))
        ctx = mp.get_context("spawn")
        task_q, out_q = ctx.Queue(maxsize=4 * n), ctx.Queue()
        procs = [ctx.Process(target=_worker, args=(k, backends[k % len(backends)], task_q, out_q),
                             daemon=True) for k in range(n)]
        for p in procs:
            p.start()
        _POOL = (procs, task_q, out_q)
    return _POOL


_LOG = []      # (field, block, worker, rows, t_start, t_end) over all fields
_CALLS = 0     # one id per embed_text call, so a result can never be taken for another field


async def dist_embed_text(input_table, callbacks, model, tokenizer, embed_column, batch_size,
                          batch_max_tokens, num_threads, vector_store, id_column="id",
                          output_table=None):
    """Same signature and return value as graphrag's embed_text operation."""
    import threading
    from graphrag.index.operations.embed_text.embed_text import VectorStoreDocument
    t0 = time.time()
    vector_store.create_index()
    ids, texts = [], []
    async for row in input_table:                      # same rows, same text as stock
        text = row.get(embed_column)
        ids.append(row[id_column])
        texts.append("" if text is None else text)
    n_rows, block = len(ids), batch_size * BLOCK_BATCHES
    blocks = [(s, min(s + block, n_rows)) for s in range(0, n_rows, block)]
    procs, task_q, out_q = warm_embed_workers()
    global _CALLS
    _CALLS += 1
    call = _CALLS
    field = getattr(vector_store, "index_name", None) or embed_column
    print(f"[dist_embed] {field}: {n_rows} rows in {len(blocks)} blocks over {len(procs)} workers",
          flush=True)

    def feeder():                                      # blocks while the queue is full
        for b, (s, e) in enumerate(blocks):
            task_q.put((call, b, texts[s:e], batch_size, batch_max_tokens, t0))
    threading.Thread(target=feeder, daemon=True).start()

    loop, pending, nxt, skipped = asyncio.get_running_loop(), {}, 0, 0
    while nxt < len(blocks):                           # until every block of this call is written
        tag, k, key, payload = await loop.run_in_executor(None, out_q.get)
        if tag != "result":
            continue
        c, b = key
        if c != call:
            raise RuntimeError(f"[dist_embed] result of call {c} arrived during call {call}")
        vecs, ts, te = payload
        pending[b] = vecs
        s, e = blocks[b]
        _LOG.append((field, b, k, e - s, ts, te))
        while nxt in pending:                          # write in the original row order
            vecs = pending.pop(nxt)
            s, e = blocks[nxt]
            docs = []
            for doc_id, v in zip(ids[s:e], vecs, strict=True):
                if v is None:
                    skipped += 1
                    continue
                docs.append(VectorStoreDocument(id=doc_id, vector=v.tolist()))
            vector_store.load_documents(docs)
            if output_table is not None:
                for doc_id, v in zip(ids[s:e], vecs, strict=True):
                    if v is not None:
                        await output_table.write({"id": doc_id, "embedding": v.tolist()})
            nxt += 1
    if skipped:
        print(f"[dist_embed] skipped {skipped} rows with no embedding", flush=True)
    print(f"[dist_embed] {field}: done in {time.time() - t0:.0f} s", flush=True)
    here = os.path.dirname(os.path.abspath(os.environ["GRAPHRAG_ROOT"]))
    with open(os.path.join(here, "embed_requests.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["field", "block", "worker", "rows", "t_start", "t_end"])
        w.writerows(_LOG)
    return n_rows
