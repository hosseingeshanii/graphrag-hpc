"""Offline check of fix 3 on a finished run: corrected over-limit flag, and graphrag's
substitution for one community built from that run's children's reports.
usage: CONTEXT_PROCS=4 REPORT_FIX_FLAG=1 python tools/check_fix3.py RUN_OUT_DIR COMMUNITY"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import graphrag.data_model.schemas as schemas
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.workflows import create_community_reports as W
from graphrag.index.operations.summarize_communities.explode_communities import explode_communities
from graphrag.index.operations.summarize_communities.graph_context import context_builder as CB
import dist_reports as D

if __name__ == "__main__":
    out, cid = sys.argv[1], int(sys.argv[2])
    os.environ["GRAPHRAG_ROOT"] = os.path.join(out, "root")
    o = os.path.join(out, "output")
    ents, rels, comms, reps = (pd.read_parquet(f"{o}/{t}.parquet") for t in
                               ("entities", "relationships", "communities", "community_reports"))
    tok = D._make_tokenizer()
    CB.parallel_sort_context_batch = D.pool_sort_context_batch
    t = time.time()
    lc = CB.build_local_context(W._prep_nodes(explode_communities(comms, ents)), W._prep_edges(rels),
                                None, tok, NoopWorkflowCallbacks(), 8000)
    lc = lc.merge(comms[["community", "children"]], on="community", how="left")
    has = lc.children.map(lambda c: c is not None and len(c) > 0)
    f = lc[schemas.CONTEXT_EXCEED_FLAG]
    print(f"local contexts {time.time()-t:.0f} s; over limit {int(f.sum())}, with children {int((f & has).sum())}; by level",
          lc[f].groupby(schemas.COMMUNITY_LEVEL).size().to_dict())
    kids = [int(x) for x in comms.set_index("community").at[cid, "children"]]
    child_reports = reps[reps.community.isin(kids)].to_dict("records")
    hier = comms.explode("children").rename({"children": "sub_community"}, axis=1)[["community", "level", "sub_community"]].dropna()
    hier = hier.assign(community=hier.community.astype(int), sub_community=hier.sub_community.astype(int))
    lc2 = lc.drop(columns="children")
    lvl = int(comms.set_index("community").at[cid, "level"])
    args = (cid, lvl, child_reports, hier[hier.community == cid], lc2[lc2.community.isin([cid] + kids)], 8000)
    s, n = D._pool().submit(D._mixed_one, args).result()
    old = lc2.loc[lc2.community == cid, schemas.CONTEXT_STRING].iloc[0]
    print(f"community {cid} (level {lvl}): {len(kids)} children, {len(child_reports)} have reports")
    print(f"stock input: {tok.num_tokens(old)} tokens, starts: {old[:160]!r}")
    print(f"fixed input: {n} tokens, starts: {s[:400]!r}")
    print("sections in fixed input:", [l for l in s.splitlines() if l.startswith("----")])
    D.shutdown_pool()
