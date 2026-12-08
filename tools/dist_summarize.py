"""Distributed description summarization: one worker process per GPU, pulling items.

Drop-in replacement for graphrag's summarize_descriptions operation (patched in by
tools/graphrag_hpc.py when SUMMARIZE_MODE=dist).

After extraction, an entity (or relationship) seen in several chunks has several
descriptions; graphrag asks the LLM to rewrite them into one. Stock graphrag issues
all these short requests from its single process, which runs out of CPU at ~23
requests/s, so only ~30-50 are in flight on 8 GPUs. It also finishes every entity
before starting any relationship.

What changes: the items that need the LLM (more than one description) are spread
over K worker processes, one per GPU, each pulling the next item from a shared
counter (fetch-and-add) whenever it has a free slot; entities and relationships
share one queue, largest first.
What stays the same: each item is summarized by graphrag's own SummarizeExtractor
with graphrag's own model client (prompt, max_length, max_input_tokens, call_args,
retries from settings.yaml); items with 0 or 1 description never reach the LLM,
exactly as in stock; the returned frames are the ones stock returns.

env: CHAT_BACKENDS  comma-separated vLLM base URLs, one per GPU
     GRAPHRAG_ROOT  graphrag root (settings.yaml)
     PER_GPU        requests in flight per GPU (default 64)
"""
import asyncio
import csv
import multiprocessing as mp
import os
import time


def _make_model(url):
    from graphrag.config.load_config import load_config
    from graphrag_llm.completion import create_completion
    cfg = load_config(root_dir=os.environ["GRAPHRAG_ROOT"])
    mc = cfg.get_completion_model_config(cfg.summarize_descriptions.completion_model_id)
    return create_completion(mc.model_copy(update={"api_base": url.rstrip("/") + "/v1"}))


async def _worker_async(k, model, items, prompt, max_len, max_in, counter, per_gpu, out_q, t0):
    from graphrag.index.operations.summarize_descriptions.description_summary_extractor import (
        SummarizeExtractor)
    ex = SummarizeExtractor(model=model, max_summary_length=max_len, max_input_tokens=max_in,
                            summarization_prompt=prompt)

    async def one(j):
        kind, key, descs = items[j]
        ts, ok = time.time(), True
        try:
            text = (await ex(id=key, descriptions=descs)).description
        except Exception:                  # stock would abort the run; keep the descriptions
            text, ok = " ".join(descs), False
        out_q.put(("result", j, text, (k, kind, len(descs), ts - t0, time.time() - t0, ok)))

    def take():                            # fetch-and-add on the shared counter
        with counter.get_lock():
            j = counter.value
            counter.value += 1
        return j if j < len(items) else None

    running = set()
    while True:
        while len(running) < per_gpu:
            j = take()
            if j is None:
                break
            running.add(asyncio.create_task(one(j)))
        if not running:
            break
        done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        for d in done:
            d.result()


def _worker(k, url, counter, per_gpu, inbox, out_q):
    """Started early (warm_workers): pay graphrag's import and client set-up while
    extraction runs, then wait for this run's items."""
    model = _make_model(url)
    out_q.put(("ready", k, None, None))
    job = inbox.get()
    if job is not None:
        items, prompt, max_len, max_in, t0 = job
        asyncio.run(_worker_async(k, model, items, prompt, max_len, max_in, counter, per_gpu, out_q, t0))
    out_q.put(("done", k, None, None))


_POOL = None   # (procs, counter, inboxes, out_q)


def warm_workers():
    """Start one summarization worker per GPU now; call at launch (graphrag_hpc.py)."""
    global _POOL
    if _POOL is None:
        backends = [u for u in os.environ["CHAT_BACKENDS"].split(",") if u]
        per_gpu = int(os.environ.get("PER_GPU", 64))
        ctx = mp.get_context("spawn")
        counter, out_q = ctx.Value("l", 0), ctx.Queue()
        inboxes = [ctx.Queue() for _ in backends]
        procs = [ctx.Process(target=_worker, args=(k, u, counter, per_gpu, inboxes[k], out_q), daemon=True)
                 for k, u in enumerate(backends)]
        for p in procs:
            p.start()
        _POOL = (procs, counter, inboxes, out_q)
    return _POOL


async def dist_summarize_descriptions(entities_df, relationships_df, callbacks, model,
                                      max_summary_length, max_input_tokens, prompt, num_threads):
    """Same signature and return value as graphrag's summarize_descriptions operation."""
    import pandas as pd
    t0 = time.time()
    # the same keys and description lists stock builds (str title / (str src, str tgt), sorted set)
    ent = [(str(r.title), sorted(set(r.description))) for r in entities_df.itertuples(index=False)]
    rel = [((str(r.source), str(r.target)), sorted(set(r.description)))
           for r in relationships_df.itertuples(index=False)]
    ent_out = [d[0] if len(d) == 1 else "" for _, d in ent]   # 0 or 1 description: no LLM, as stock
    rel_out = [d[0] if len(d) == 1 else "" for _, d in rel]
    items, where = [], []
    for kind, rows in (("e", ent), ("r", rel)):
        for i, (key, d) in enumerate(rows):
            if len(d) > 1:
                items.append((kind, key, d))
                where.append((kind, i))
    order = sorted(range(len(items)), key=lambda j: -sum(len(x) for x in items[j][2]))  # largest first
    items, where = [items[j] for j in order], [where[j] for j in order]

    backends = [u for u in os.environ["CHAT_BACKENDS"].split(",") if u]
    per_gpu = int(os.environ.get("PER_GPU", 64))
    print(f"[dist_summarize] {len(ent) + len(rel)} items, {len(items)} need the LLM, "
          f"over {len(backends)} GPUs x {per_gpu}", flush=True)
    log_rows = []
    procs, counter, inboxes, out_q = warm_workers()       # already running if warmed at launch
    for q in inboxes:
        q.put((items, prompt, max_summary_length, max_input_tokens, t0) if items else None)
    finished, got, ready, loop = 0, 0, 0, asyncio.get_running_loop()
    while finished < len(procs):
        tag, j, text, rec = await loop.run_in_executor(None, out_q.get)
        if tag == "ready":
            ready += 1
            continue
        if tag == "done":
            finished += 1
            continue
        kind, i = where[j]
        (ent_out if kind == "e" else rel_out)[i] = text or ""
        log_rows.append(rec)
        got += 1
        if got % 1000 == 0:
            print(f"[dist_summarize] {got}/{len(items)}", flush=True)
    for p in procs:
        p.join()
    global _POOL
    _POOL = None                                          # workers are finished

    here = os.path.dirname(os.path.abspath(os.environ["GRAPHRAG_ROOT"]))
    with open(os.path.join(here, "summarize_requests.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["gpu", "kind", "n_descriptions", "t_start", "t_end", "ok"])
        w.writerows(sorted(log_rows, key=lambda r: r[3]))
    failed = sum(1 for r in log_rows if not r[5])
    print(f"[dist_summarize] done: {len(items)} summaries ({failed} failed) in {time.time() - t0:.0f} s",
          flush=True)
    return (pd.DataFrame({"title": [k for k, _ in ent], "description": ent_out}),
            pd.DataFrame({"source": [k[0] for k, _ in rel], "target": [k[1] for k, _ in rel],
                          "description": rel_out}))
