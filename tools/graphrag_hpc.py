"""Run graphrag's own CLI with our scheduling patches applied (same outputs, new order).

usage: python tools/graphrag_hpc.py index --root RUN        (same arguments as `graphrag`)
env:   REPORT_SCHEDULE = level     stock graphrag: one level at a time, barrier between levels
                         flat      all communities of all levels in ONE task pool
                         flat-lpt  same, largest context first (longest-processing-time first)
                         dist-lpt  flat-lpt order, sent by one worker process per GPU (tools/dist_reports.py)
                         dist-ready dist-lpt + graphrag's sub-community substitution enabled (fix 3)
       CONTEXT_PROCS = N > 0: build report inputs (sort_context) on N processes
       EXTRACT_MODE  = dist: one worker process per GPU for extraction (tools/dist_extract.py)
       SUMMARIZE_MODE = dist: same for description summarization (tools/dist_summarize.py)
       EMBED_MODE    = dist: text embeddings on EMBED_WORKERS client processes (tools/dist_embed.py)

Why "flat" is safe in graphrag 3.3: summarize_communities() builds every level's
context up front, while its `reports` list is still empty, so the sub-community
report substitution in build_level_context() never fires. No report reads another
report, so the per-level barrier protects no data dependency. We build exactly the
same contexts (same call, same empty report frame) and only change the order in
which the LLM requests are issued.
"""
import logging
import os
import sys

import pandas as pd

import graphrag.data_model.schemas as schemas
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.operations.summarize_communities import summarize_communities as S
from graphrag.index.operations.summarize_communities.utils import get_levels
from graphrag.index.utils.derive_from_rows import derive_from_rows
from graphrag.index.workflows import create_community_reports as W
from graphrag.logger.progress import progress_ticker

log = logging.getLogger("graphrag_hpc")
SCHEDULE = os.environ.get("REPORT_SCHEDULE", "level")


async def flat_summarize_communities(nodes, communities, local_contexts, level_context_builder,
                                     callbacks, model, prompt, tokenizer, max_input_length,
                                     max_report_length, num_threads, async_type):
    import time
    t0 = time.time()
    print(f"[graphrag_hpc] summarize_communities entered ({len(local_contexts)} local contexts)", flush=True)
    tick = progress_ticker(callbacks.progress, len(local_contexts))
    hierarchy = (communities.explode("children")
                 .rename({"children": "sub_community"}, axis=1)
                 .loc[:, ["community", "level", "sub_community"]]).dropna()
    # identical to stock: every level's context is built with an empty report frame
    if os.environ.get("SUMMARIZE_MODE") == "dist" and CONTEXT_PROCS > 0:
        # design ours+sum: same frame, without re-trimming the over-limit communities serially
        from dist_reports import level_context_no_reports
        ctx = pd.concat([level_context_no_reports(local_contexts, lvl) for lvl in get_levels(nodes)],
                        ignore_index=True)
    else:
        ctx = pd.concat([level_context_builder(pd.DataFrame([]), community_hierarchy_df=hierarchy,
                                               local_context_df=local_contexts, level=lvl,
                                               tokenizer=tokenizer, max_context_tokens=max_input_length)
                         for lvl in get_levels(nodes)], ignore_index=True)
    if SCHEDULE in ("flat-lpt", "dist-lpt", "dist-ready"):
        size = (ctx[schemas.CONTEXT_SIZE] if schemas.CONTEXT_SIZE in ctx
                else ctx[schemas.CONTEXT_STRING].map(tokenizer.num_tokens))
        ctx = ctx.assign(_size=size.fillna(0)).sort_values("_size", ascending=False).drop(columns="_size")
    print(f"[graphrag_hpc] report schedule {SCHEDULE}: {len(ctx)} communities, contexts ready in "
          f"{time.time() - t0:.1f} s, {num_threads} in flight", flush=True)

    if SCHEDULE == "dist-lpt":
        from dist_reports import dist_generate_reports, shutdown_pool
        shutdown_pool()                          # free the context-building processes
        reports = await dist_generate_reports(ctx, prompt, max_report_length, tick)
        return pd.DataFrame([r for r in reports if r is not None])

    if SCHEDULE == "dist-ready":
        # fix 3: over-limit communities with children wait for exactly their children
        # (needs REPORT_FIX_FLAG=1, else nothing is flagged and this equals dist-lpt)
        from dist_reports import dist_generate_reports
        ctx = ctx.reset_index(drop=True)
        kids = {int(c): [int(x) for x in ch] for c, ch in zip(communities["community"], communities["children"])
                if ch is not None and len(ch) > 0}
        flag = dict(zip(local_contexts[schemas.COMMUNITY_ID].astype(int), local_contexts[schemas.CONTEXT_EXCEED_FLAG]))
        waiting = {i: set(kids[int(c)]) for i, c in enumerate(ctx[schemas.COMMUNITY_ID])
                   if flag.get(int(c)) and int(c) in kids}
        hier = hierarchy.assign(community=hierarchy["community"].astype(int),
                                sub_community=hierarchy["sub_community"].astype(int))
        lc = local_contexts.assign(**{schemas.COMMUNITY_ID: local_contexts[schemas.COMMUNITY_ID].astype(int)})

        def make_args(i, child_reports):
            cid, lvl = int(ctx.at[i, schemas.COMMUNITY_ID]), int(ctx.at[i, schemas.COMMUNITY_LEVEL])
            return (cid, lvl, child_reports, hier[hier["community"] == cid],
                    lc[lc[schemas.COMMUNITY_ID].isin([cid] + kids[cid])], max_input_length)

        reports = await dist_generate_reports(ctx, prompt, max_report_length, tick,
                                              deps={"waiting": waiting, "make_args": make_args})
        return pd.DataFrame([r for r in reports if r is not None])

    async def run_generate(record):
        result = await S._generate_report(
            S.run_extractor, community_id=record[schemas.COMMUNITY_ID],
            community_level=record[schemas.COMMUNITY_LEVEL],
            community_context=record[schemas.CONTEXT_STRING], model=model,
            extraction_prompt=prompt, max_report_length=max_report_length)
        tick()
        return result

    reports = await derive_from_rows(ctx, run_generate, callbacks=NoopWorkflowCallbacks(),
                                     num_threads=num_threads, async_type=async_type,
                                     progress_msg="all levels summarize communities progress: ")
    return pd.DataFrame([r for r in reports if r is not None])


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if SCHEDULE in ("flat", "flat-lpt", "dist-lpt", "dist-ready"):
    W.summarize_communities = flat_summarize_communities   # the name the workflow calls
elif SCHEDULE != "level":
    sys.exit(f"unknown REPORT_SCHEDULE={SCHEDULE}")

# EXTRACT_MODE=dist: one worker process per GPU pulling chunks (tools/dist_extract.py)
EXTRACT_MODE = os.environ.get("EXTRACT_MODE", "stock")
if EXTRACT_MODE == "dist":
    from dist_extract import dist_extract_graph
    from graphrag.index.workflows import extract_graph as XW
    XW.extractor = dist_extract_graph                      # the name the workflow calls
elif EXTRACT_MODE != "stock":
    sys.exit(f"unknown EXTRACT_MODE={EXTRACT_MODE}")
# SUMMARIZE_MODE=dist: description summarization on per-GPU workers (tools/dist_summarize.py)
SUMMARIZE_MODE = os.environ.get("SUMMARIZE_MODE", "stock")
if SUMMARIZE_MODE == "dist":
    from dist_summarize import dist_summarize_descriptions
    from graphrag.index.workflows import extract_graph as XW2
    XW2.summarize_descriptions = dist_summarize_descriptions   # the name the workflow calls
elif SUMMARIZE_MODE != "stock":
    sys.exit(f"unknown SUMMARIZE_MODE={SUMMARIZE_MODE}")
# EMBED_MODE=dist: text embeddings from several client processes (tools/dist_embed.py)
EMBED_MODE = os.environ.get("EMBED_MODE", "stock")
if EMBED_MODE == "dist":
    from dist_embed import dist_embed_text
    from graphrag.index.workflows import generate_text_embeddings as EW
    EW.embed_text = dist_embed_text                            # the name the workflow calls
elif EMBED_MODE != "stock":
    sys.exit(f"unknown EMBED_MODE={EMBED_MODE}")
CONTEXT_PROCS = int(os.environ.get("CONTEXT_PROCS", "0"))
if CONTEXT_PROCS > 0:
    from dist_reports import pool_sort_context_batch
    from graphrag.index.operations.summarize_communities.graph_context import context_builder as CB
    CB.parallel_sort_context_batch = pool_sort_context_batch   # the name build_local_context calls

if __name__ == "__main__":   # guard: spawned extraction workers re-import this file
    print(f"[graphrag_hpc] REPORT_SCHEDULE={SCHEDULE} EXTRACT_MODE={EXTRACT_MODE} "
          f"CONTEXT_PROCS={CONTEXT_PROCS} SUMMARIZE_MODE={SUMMARIZE_MODE} EMBED_MODE={EMBED_MODE}",
          flush=True)
    if CONTEXT_PROCS > 0:
        from dist_reports import warm_pool
        warm_pool()
    if SUMMARIZE_MODE == "dist":
        from dist_summarize import warm_workers
        warm_workers()   # import graphrag + build clients during extraction, not after it
        if SCHEDULE in ("dist-lpt", "dist-ready"):
            from dist_reports import warm_report_workers
            warm_report_workers()   # same for the report workers (design "ours+sum")
    if EMBED_MODE == "dist":
        from dist_embed import warm_embed_workers
        warm_embed_workers()   # client set-up overlaps the LLM stages
    from graphrag.cli.main import app

    sys.argv[0] = "graphrag"
    app()
