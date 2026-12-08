"""Check: parallel sort_context (tools/dist_reports.py) gives identical report inputs.
usage: CONTEXT_PROCS=4 python tools/check_context_pool.py RUN_OUT_DIR  (absolute path)"""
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
    out = sys.argv[1]
    os.environ["GRAPHRAG_ROOT"] = os.path.join(out, "root")
    tok = D._make_tokenizer()
    o = os.path.join(out, "output")
    ents, rels, comms = (pd.read_parquet(f"{o}/{t}.parquet") for t in ("entities", "relationships", "communities"))
    nodes = W._prep_nodes(explode_communities(comms, ents)); edges = W._prep_edges(rels)
    stock_fn = CB.parallel_sort_context_batch
    t = time.time(); a = CB.build_local_context(nodes, edges, None, tok, NoopWorkflowCallbacks(), 8000); ts = time.time() - t
    CB.parallel_sort_context_batch = D.pool_sort_context_batch
    D._pool()
    t = time.time(); b = CB.build_local_context(nodes, edges, None, tok, NoopWorkflowCallbacks(), 8000); tp = time.time() - t
    D.shutdown_pool()
    same = all((a[c].astype(str) == b[c].astype(str)).all() for c in
               (schemas.CONTEXT_STRING, schemas.CONTEXT_SIZE, schemas.CONTEXT_EXCEED_FLAG, "community"))
    print(f"rows {len(a)} vs {len(b)}; identical={same}; stock {ts:.1f} s, pool({os.environ['CONTEXT_PROCS']}) {tp:.1f} s")
