"""Parallel community-report stage (patched in by tools/graphrag_hpc.py).

1. pool_sort_context_batch  (CONTEXT_PROCS=N > 0)                 output unchanged
   graphrag builds each community's report input with sort_context(), which adds
   one relationship at a time and re-renders + re-tokenizes the whole CSV after
   every addition, for all ~3,000 communities, serially. Communities are
   independent, so we run the SAME sort_context() on N processes (order kept).

2. dist_generate_reports  (REPORT_SCHEDULE=dist-lpt | dist-ready)
   One worker process per GPU, PER_GPU reports in flight each, taking tasks from a
   queue that the parent fills largest-context first. Every worker builds
   graphrag's own completion client (only api_base -> its GPU) and calls graphrag's
   own _generate_report(), so prompt, JSON schema and parsing are stock.

3. REPORT_SEED_RETRY=1   (fix 1: retries are no longer copies of the failed request)
   Attempt a uses seed 42+a (attempt 0 is exactly stock), REPORT_ATTEMPTS attempts
   (default 8 = stock's 1 + 7 retries), output cap REPORT_MAX_TOKENS (default: stock).
   Every attempt is logged.

4. REPORT_SCHEDULE=dist-ready   (fix 3: graphrag's sub-community substitution, enabled)
   graphrag trims each context to max_input_length BEFORE computing
   CONTEXT_EXCEED_FLAG, so the flag is never set and parents are never built from
   their children's reports. We compute the flag on the untrimmed size; a flagged
   community with children waits until all its children have finished (ready
   queue, not a level barrier), then its input is built by graphrag's own
   build_level_context() / build_mixed_context() from those children's reports.

env: GRAPHRAG_ROOT, CHAT_BACKENDS, PER_GPU, CONTEXT_PROCS, REPORT_LOG,
     REPORT_SEED_RETRY, REPORT_ATTEMPTS, REPORT_MAX_TOKENS, REPORT_FIX_FLAG
"""
import asyncio
import csv
import heapq
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor

import graphrag.data_model.schemas as schemas

_POOL = None
_TOK = None
S = schemas


def _make_tokenizer():
    """Built exactly as the workflow does: model.tokenizer of the reports model."""
    from graphrag.config.load_config import load_config
    from graphrag_llm.completion import create_completion
    cfg = load_config(root_dir=os.environ["GRAPHRAG_ROOT"])
    return create_completion(cfg.get_completion_model_config(cfg.community_reports.completion_model_id)).tokenizer


def _init_pool():
    global _TOK
    _TOK = _make_tokenizer()


def _full_tokens(local_context):
    """Token count of the UNtrimmed context: the string sort_context() would build
    if it never stopped (same dedup and ordering, rendered once)."""
    import pandas as pd
    edges = [{**e, S.SHORT_ID: int(e[S.SHORT_ID])} for r in local_context
             for e in r.get(S.EDGE_DETAILS, []) if isinstance(e, dict)]
    nodes = {r[S.TITLE]: {**r[S.NODE_DETAILS], S.SHORT_ID: int(r[S.NODE_DETAILS][S.SHORT_ID])}
             for r in local_context}
    claims = {r[S.TITLE]: [{**c, S.SHORT_ID: int(c[S.SHORT_ID])} for c in r.get(S.CLAIM_DETAILS, [])
                           if isinstance(c, dict) and c.get(S.SHORT_ID) is not None]
              for r in local_context if isinstance(r.get(S.CLAIM_DETAILS), list)}
    edges.sort(key=lambda x: (-x.get(S.EDGE_DEGREE, 0), x.get(S.SHORT_ID, "")))
    seen_e, seen_n, seen_c, E, N, C = set(), set(), set(), [], [], []
    for e in edges:
        for n in (nodes.get(e[S.EDGE_SOURCE]), nodes.get(e[S.EDGE_TARGET])):
            if n and n[S.SHORT_ID] not in seen_n:
                seen_n.add(n[S.SHORT_ID]); N.append(n)
        for cl in (claims.get(e[S.EDGE_SOURCE]), claims.get(e[S.EDGE_TARGET])):
            for c in cl or []:
                if c[S.SHORT_ID] not in seen_c:
                    seen_c.add(c[S.SHORT_ID]); C.append(c)
        if e[S.SHORT_ID] not in seen_e:
            seen_e.add(e[S.SHORT_ID]); E.append(e)
    parts = [f"-----{lab}-----\n{pd.DataFrame(d).to_csv(index=False, sep=',')}"
             for lab, d in (("Entities", N), ("Claims", C), ("Relationships", E)) if d]
    return _TOK.num_tokens("\n\n".join(parts))


def _sort_one(args):
    local_context, max_context_tokens, fix_flag = args
    from graphrag.index.operations.summarize_communities.graph_context.sort_context import sort_context
    s = sort_context(local_context, _TOK, max_context_tokens=max_context_tokens)
    n = _TOK.num_tokens(s)
    full = n
    # a context that was cut ends within one edge (+2 nodes) of the limit; one well
    # below the limit was not cut, so only near-limit ones need the full count
    if fix_flag and n > max_context_tokens - 3000:
        full = _full_tokens(local_context)
    return s, n, full


def _pool():
    global _POOL
    if _POOL is None:
        n = int(os.environ.get("CONTEXT_PROCS", "0")) or 8
        _POOL = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_init_pool)
    return _POOL


def pool_sort_context_batch(community_df, tokenizer, max_context_tokens, parallel=False):
    """Drop-in for graph_context.sort_context.parallel_sort_context_batch."""
    t0 = time.time()
    fix = os.environ.get("REPORT_FIX_FLAG", "0") == "1"
    jobs = [(c, max_context_tokens, fix) for c in community_df[S.ALL_CONTEXT]]
    out = list(_pool().map(_sort_one, jobs, chunksize=2))
    community_df[S.CONTEXT_STRING] = [s for s, _, _ in out]
    community_df[S.CONTEXT_SIZE] = [n for _, n, _ in out]
    if fix:   # flag on the untrimmed size (graphrag computes it on the trimmed one)
        community_df[S.CONTEXT_EXCEED_FLAG] = [f > max_context_tokens for _, _, f in out]
    else:
        community_df[S.CONTEXT_EXCEED_FLAG] = community_df[S.CONTEXT_SIZE] > max_context_tokens
    print(f"[dist_reports] sort_context: {len(jobs)} communities on {_pool()._max_workers} procs "
          f"in {time.time() - t0:.1f} s, {int(community_df[S.CONTEXT_EXCEED_FLAG].sum())} over the limit",
          flush=True)
    return community_df


def level_context_no_reports(local_context_df, level):
    """What graphrag's build_level_context returns when the report list is empty (the
    call summarize_communities makes for every level), without redoing work.

    In that case build_level_context keeps the communities that fit and re-trims the
    over-limit ones with sort_context(ALL_CONTEXT, max_context_tokens), serially.
    build_local_context already stored exactly that string (same call, same arguments)
    in CONTEXT_STRING and its token count in CONTEXT_SIZE, so we reuse them. Same rows,
    same order (fitting ones first), same columns; checked by tools/check_level_context.py.
    """
    import pandas as pd
    lvl = local_context_df.loc[local_context_df.loc[:, S.COMMUNITY_LEVEL] == level]
    valid = lvl.loc[~lvl.loc[:, S.CONTEXT_EXCEED_FLAG]]
    invalid = lvl.loc[lvl.loc[:, S.CONTEXT_EXCEED_FLAG]]
    if invalid.empty:
        return valid
    invalid = invalid.copy()
    invalid[S.CONTEXT_EXCEED_FLAG] = False
    return pd.concat([valid, invalid])


def _warm(_):
    time.sleep(2)
    return os.getpid()


def warm_pool():
    """Start the context processes at launch so their startup overlaps extraction."""
    return [_pool().submit(_warm, i) for i in range(_pool()._max_workers)]


def shutdown_pool():
    global _POOL
    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None


def _mixed_one(args):
    """graphrag's own substitution for ONE community, given its children's reports."""
    import pandas as pd
    from graphrag.index.operations.summarize_communities.graph_context import context_builder as CB
    cid, level, report_rows, hier, local, max_tokens = args
    rep = pd.DataFrame(report_rows)
    out = CB.build_level_context(rep, community_hierarchy_df=hier, local_context_df=local,
                                 tokenizer=_TOK, level=level, max_context_tokens=max_tokens)
    row = out[out[S.COMMUNITY_ID] == cid].iloc[0]
    return row[S.CONTEXT_STRING], int(row[S.CONTEXT_SIZE])


# ---------------------------------------------------------------- report workers
def _report_models(url):
    """graphrag's own completion clients for one GPU (one per attempt with seed retries)."""
    from graphrag.config.load_config import load_config
    from graphrag_llm.completion import create_completion
    cfg = load_config(root_dir=os.environ["GRAPHRAG_ROOT"])
    mc = cfg.get_completion_model_config(cfg.community_reports.completion_model_id)
    base = {"api_base": url.rstrip("/") + "/v1"}
    if os.environ.get("REPORT_SEED_RETRY", "0") == "1":
        args = dict(mc.call_args or {})
        seed0 = int(args.get("seed", 42))
        if os.environ.get("REPORT_MAX_TOKENS"):
            args["max_tokens"] = int(os.environ["REPORT_MAX_TOKENS"])
        n_att = int(os.environ.get("REPORT_ATTEMPTS", "8"))
        # one client per attempt; graphrag's own retry off, so each attempt is one request
        models = [create_completion(mc.model_copy(update={**base, "retry": None,
                                                          "call_args": {**args, "seed": seed0 + a}}))
                  for a in range(n_att)]
    else:
        models = [create_completion(mc.model_copy(update=base))]   # stock: graphrag retries inside
    return models


async def _report_worker_async(k, models, prompt, max_report_length, per_gpu, task_q, out_q, t0):
    from graphrag.index.operations.summarize_communities import summarize_communities as SC

    async def one(item):
        i, cid, level, context = item
        rep = None
        for a, model in enumerate(models):
            ts = time.time()
            try:
                rep = await SC._generate_report(SC.run_extractor, model=model, extraction_prompt=prompt,
                                                community_id=cid, community_level=level,
                                                community_context=context,
                                                max_report_length=max_report_length)
            except Exception:
                rep = None
            out_q.put(("attempt", (k, i, cid, level, a, ts - t0, time.time() - t0, rep is not None)))
            if rep is not None:
                break
        out_q.put(("result", i, rep))

    loop, sem, tasks = asyncio.get_running_loop(), asyncio.Semaphore(per_gpu), set()
    while True:
        await sem.acquire()                                     # a free slot on this GPU
        item = await loop.run_in_executor(None, task_q.get)     # next task, largest first
        if item is None:
            sem.release()
            break
        t = asyncio.create_task(one(item))
        tasks.add(t)
        t.add_done_callback(lambda t: (sem.release(), tasks.discard(t)))
    if tasks:
        await asyncio.gather(*tasks)


def _report_worker(k, url, per_gpu, task_q, out_q, inbox):
    """Builds its clients, then waits for (prompt, max_report_length, t0) on its inbox.
    Started either when the report stage begins or, with warm_report_workers(), at launch."""
    models = _report_models(url)
    job = inbox.get()
    if job is not None:
        prompt, max_report_length, t0 = job
        asyncio.run(_report_worker_async(k, models, prompt, max_report_length, per_gpu, task_q, out_q, t0))
    out_q.put(("done", k, None))


_WORKERS = None   # (procs, task_q, out_q, inboxes)


def warm_report_workers():
    """Start the report workers now (at launch), so graphrag's import and client set-up
    overlap extraction instead of delaying the first report request."""
    global _WORKERS
    if _WORKERS is None:
        backends = [u for u in os.environ["CHAT_BACKENDS"].split(",") if u]
        per_gpu = int(os.environ.get("PER_GPU", 64))
        c = mp.get_context("spawn")
        task_q, out_q = c.Queue(maxsize=4 * len(backends)), c.Queue()
        inboxes = [c.Queue() for _ in backends]
        procs = [c.Process(target=_report_worker, daemon=True,
                           args=(k, u, per_gpu, task_q, out_q, inboxes[k]))
                 for k, u in enumerate(backends)]
        for p in procs:
            p.start()
        _WORKERS = (procs, task_q, out_q, inboxes)
    return _WORKERS


async def dist_generate_reports(ctx, prompt, max_report_length, tick=None, deps=None):
    """ctx: graphrag's context frame. deps (dist-ready only): dict with
       'waiting'  {row: set(child community ids)}   rows whose input needs children's reports
       'make_args' callable(row, child_reports) -> args for _mixed_one (run in the pool)
    Returns reports in ctx row order."""
    backends = [u for u in os.environ["CHAT_BACKENDS"].split(",") if u]
    per_gpu = int(os.environ.get("PER_GPU", 64))
    cids = ctx[S.COMMUNITY_ID].tolist()
    levels = ctx[S.COMMUNITY_LEVEL].tolist()
    texts = ctx[S.CONTEXT_STRING].tolist()
    sizes = ctx[S.CONTEXT_SIZE].fillna(0).tolist() if S.CONTEXT_SIZE in ctx else [0] * len(ctx)
    n = len(cids)
    row_of = {c: i for i, c in enumerate(cids)}
    waiting = {i: {c for c in kids if c in row_of} for i, kids in (deps or {}).get("waiting", {}).items()}
    waiting = {i: kids for i, kids in waiting.items() if kids}
    parents_of = {}
    for i, kids in waiting.items():
        for c in kids:
            parents_of.setdefault(c, []).append(i)
    print(f"[dist_reports] {n} reports over {len(backends)} GPUs x {per_gpu}; "
          f"{len(waiting)} wait for their children", flush=True)

    t0 = time.time()
    procs, task_q, out_q, inboxes = warm_report_workers()   # already running if warmed at launch
    for q in inboxes:
        q.put((prompt, max_report_length, t0))

    heap, cv = [(-sizes[i], i) for i in range(n) if i not in waiting], threading.Condition()
    heapq.heapify(heap)

    def feeder():                    # largest ready context first; blocks while the queue is full
        for _ in range(n):
            with cv:
                while not heap:
                    cv.wait()
                _, i = heapq.heappop(heap)
            task_q.put((i, cids[i], levels[i], texts[i]))
        for _ in procs:
            task_q.put(None)
    threading.Thread(target=feeder, daemon=True).start()

    loop, reports, attempts, finished, done_rows = asyncio.get_running_loop(), [None] * n, [], 0, 0
    builds, ready_log = [], []

    async def release(i):            # all children done: build input from their reports, enqueue
        kids = [row_of[k] for k in (deps["waiting"][i]) if k in row_of]
        child_reports = [reports[j] for j in kids if reports[j] is not None]
        ts = time.time() - t0
        texts[i], sizes[i] = await loop.run_in_executor(_pool(), _mixed_one, deps["make_args"](i, child_reports))
        ready_log.append((i, cids[i], levels[i], len(kids), len(child_reports), ts, time.time() - t0, sizes[i]))
        with cv:
            heapq.heappush(heap, (-sizes[i], i))
            cv.notify()

    while finished < len(procs):
        item = await loop.run_in_executor(None, out_q.get)
        if item[0] == "done":
            finished += 1
            continue
        if item[0] == "attempt":
            attempts.append(item[1])
            continue
        _, i, rep = item
        reports[i] = rep
        done_rows += 1
        if tick:
            tick()
        for p in parents_of.get(cids[i], []):
            waiting[p].discard(cids[i])
            if not waiting[p]:
                builds.append(asyncio.create_task(release(p)))
        if done_rows % 250 == 0:
            print(f"[dist_reports] {done_rows}/{n} reports", flush=True)
    for p in procs:
        p.join()
    global _WORKERS
    _WORKERS = None
    for b in builds:
        b.result()

    here = os.path.dirname(os.path.abspath(os.environ["GRAPHRAG_ROOT"]))
    with open(os.environ.get("REPORT_LOG", os.path.join(here, "report_requests.csv")), "w") as f:
        w = csv.writer(f)
        w.writerow(["gpu", "row", "community", "level", "attempt", "t_start", "t_end", "ok"])
        w.writerows(sorted(attempts, key=lambda r: r[5]))
    if ready_log:
        with open(os.path.join(here, "report_ready.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(["row", "community", "level", "children", "children_with_report",
                        "t_build_start", "t_ready", "context_tokens"])
            w.writerows(ready_log)
    ok = sum(r is not None for r in reports)
    print(f"[dist_reports] done: {ok}/{n} reports, {len(attempts)} attempts in {time.time() - t0:.0f} s",
          flush=True)
    return reports
