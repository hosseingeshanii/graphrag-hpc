"""Distributed graph extraction: one worker process per GPU, pulling chunks.

Drop-in replacement for graphrag.index.operations.extract_graph.extract_graph
(patched in by tools/graphrag_hpc.py when EXTRACT_MODE=dist).

What changes versus stock graphrag:
  * no single client process: K worker processes (K = number of chat GPUs), each
    with its own event loop and HTTP client, talking straight to its own vLLM server
  * pull scheduling: workers take the next chunk index from a shared counter
    (fetch-and-add, the multiprocessing analogue of MPI_Fetch_and_op) whenever
    they have fewer than PER_GPU requests in flight
  * affinity: both turns of a chunk (extract + gleaning) go to the same GPU, so
    the gleaning turn hits that GPU's prefix cache
What stays the same: graphrag's prompt, gleaning prompt, request parameters
(seed, max_tokens from settings.yaml) and graphrag's own parser and merge.

env: CHAT_BACKENDS  comma-separated vLLM base URLs (http://node:port), one per GPU
     GRAPHRAG_ROOT  graphrag root (reads settings.yaml for call_args)
     PER_GPU        requests in flight per GPU (default 64)
     EXTRACT_LOG    CSV of every request (default $GRAPHRAG_ROOT/../extract_requests.csv)
     EXTRACT_RAW    if set, JSONL of raw outputs per chunk (for loop analysis)
"""
import asyncio
import csv
import json
import logging
import multiprocessing as mp
import os
import time

import yaml

log = logging.getLogger("dist_extract")


def _call_args():
    cfg = yaml.safe_load(open(os.path.join(os.environ["GRAPHRAG_ROOT"], "settings.yaml")))
    mid = cfg["extract_graph"].get("completion_model_id", "default_completion_model")
    m = cfg["completion_models"][mid]
    return m.get("model", "chat"), dict(m.get("call_args") or {})


async def _post(session, url, body, retries=3):
    import aiohttp
    for attempt in range(retries + 1):
        try:
            async with session.post(url + "/v1/chat/completions", json=body) as r:
                data = await r.json(content_type=None)
                if r.status == 200:
                    ch = data["choices"][0]
                    u = data.get("usage") or {}
                    return (ch["message"].get("content") or "", ch.get("finish_reason"),
                            u.get("prompt_tokens", 0), u.get("completion_tokens", 0), r.status)
                if r.status == 400 or attempt == retries:   # e.g. context overflow: give up, like stock
                    return "", "error", 0, 0, r.status
        except (aiohttp.ClientError, asyncio.TimeoutError):
            if attempt == retries:
                return "", "error", 0, 0, -1
        await asyncio.sleep(2 ** attempt)


async def _worker_async(k, url, texts, prompt_fmt, max_gleanings, counter, per_gpu, out_q, t0):
    import aiohttp
    from graphrag.prompts.index.extract_graph import CONTINUE_PROMPT
    model, args = _call_args()
    timeout = aiohttp.ClientTimeout(total=3600)
    conn = aiohttp.TCPConnector(limit=per_gpu * 2)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        async def one(i):
            msgs = [{"role": "user", "content": prompt_fmt(texts[i])}]
            out, reqs = "", []
            for turn in range(1 + max_gleanings):
                if turn:
                    msgs.append({"role": "user", "content": CONTINUE_PROMPT})
                ts = time.time()
                content, fin, pt, ct, st = await _post(s, url, dict(model=model, messages=msgs, **args))
                reqs.append((k, i, turn, ts - t0, time.time() - t0, pt, ct, fin, st))
                if turn == 0 and fin == "error":
                    break                      # stock graphrag drops the chunk on error
                msgs.append({"role": "assistant", "content": content})
                out += content
            out_q.put((i, out, reqs))

        def take():                            # fetch-and-add on the shared counter
            with counter.get_lock():
                i = counter.value
                counter.value += 1
            return i if i < len(texts) else None

        running = set()
        while True:
            while len(running) < per_gpu:
                i = take()
                if i is None:
                    break
                running.add(asyncio.create_task(one(i)))
            if not running:
                break
            done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            for d in done:
                d.result()


def _worker(k, url, texts, prompt, entity_types, max_gleanings, counter, per_gpu, out_q, t0):
    fmt = lambda t: prompt.format(input_text=t, entity_types=",".join(entity_types))  # noqa: E731
    asyncio.run(_worker_async(k, url, texts, fmt, max_gleanings, counter, per_gpu, out_q, t0))
    out_q.put(("done", k, None))


async def dist_extract_graph(text_units, callbacks, text_column, id_column, model, prompt,
                             entity_types, max_gleanings, num_threads, async_type):
    """Same signature and return value as graphrag's extract_graph operation."""
    import pandas as pd
    from graphrag.index.operations.extract_graph import extract_graph as E
    from graphrag.index.operations.extract_graph.graph_extractor import (
        RECORD_DELIMITER, TUPLE_DELIMITER, GraphExtractor)
    from graphrag.index.operations.extract_graph.utils import filter_orphan_relationships

    backends = [u for u in os.environ["CHAT_BACKENDS"].split(",") if u]
    per_gpu = int(os.environ.get("PER_GPU", 64))
    texts = [str(t).strip() for t in text_units[text_column]]
    ids = list(text_units[id_column])
    log.info("dist extract: %d chunks, %d GPUs, %d in flight each", len(texts), len(backends), per_gpu)
    print(f"[dist_extract] {len(texts)} chunks over {len(backends)} GPUs x {per_gpu}", flush=True)

    ctx = mp.get_context("spawn")
    counter, out_q, t0 = ctx.Value("l", 0), ctx.Queue(), time.time()
    procs = [ctx.Process(target=_worker, args=(k, u, texts, prompt, entity_types, max_gleanings,
                                               counter, per_gpu, out_q, t0), daemon=True)
             for k, u in enumerate(backends)]
    for p in procs:
        p.start()

    parser = GraphExtractor(model=None, prompt=prompt, max_gleanings=max_gleanings)
    outputs, requests, finished, loop = {}, [], 0, asyncio.get_running_loop()
    while finished < len(procs):
        item = await loop.run_in_executor(None, out_q.get)
        if item[0] == "done":
            finished += 1
            continue
        i, out, reqs = item
        outputs[i] = out
        requests.extend(reqs)
        if len(outputs) % 100 == 0:
            print(f"[dist_extract] {len(outputs)}/{len(texts)} chunks", flush=True)
    for p in procs:
        p.join()

    here = os.path.dirname(os.path.abspath(os.environ["GRAPHRAG_ROOT"]))
    with open(os.environ.get("EXTRACT_LOG", os.path.join(here, "extract_requests.csv")), "w") as f:
        w = csv.writer(f)
        w.writerow(["gpu", "chunk", "turn", "t_start", "t_end", "prompt_tokens",
                    "completion_tokens", "finish_reason", "status"])
        w.writerows(sorted(requests, key=lambda r: r[3]))
    if os.environ.get("EXTRACT_RAW"):
        with open(os.environ["EXTRACT_RAW"], "w") as f:
            for i in sorted(outputs):
                f.write(json.dumps({"chunk": i, "id": ids[i], "output": outputs[i]}) + "\n")

    ents, rels = [], []
    for i in range(len(texts)):          # parse in chunk order, exactly as stock does
        if i not in outputs or not outputs[i]:
            continue
        e, r = parser._process_result(outputs[i], ids[i], TUPLE_DELIMITER, RECORD_DELIMITER)
        ents.append(e)
        rels.append(r)
    entities = E._merge_entities(ents)
    relationships = filter_orphan_relationships(E._merge_relationships(rels), entities)
    print(f"[dist_extract] done: {len(entities)} entities, {len(relationships)} relationships, "
          f"{len(requests)} requests in {time.time() - t0:.0f} s", flush=True)
    return entities, relationships
