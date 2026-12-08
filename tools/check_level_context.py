"""Check: dist_reports.level_context_no_reports == graphrag's build_level_context with an
empty report list, for every level (strings, sizes, flags, row order).
usage: CONTEXT_PROCS=8 REPORT_FIX_FLAG=1 python tools/check_level_context.py RUN_OUT_DIR"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import graphrag.data_model.schemas as S
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.workflows import create_community_reports as W
from graphrag.index.operations.summarize_communities.explode_communities import explode_communities
from graphrag.index.operations.summarize_communities.graph_context import context_builder as CB
from graphrag.index.operations.summarize_communities.utils import get_levels
import dist_reports as D

if __name__ == "__main__":
    out = sys.argv[1]
    os.environ["GRAPHRAG_ROOT"] = os.path.join(out, "root")
    tok = D._make_tokenizer()
    o = os.path.join(out, "output")
    ents, rels, comms = (pd.read_parquet(f"{o}/{t}.parquet") for t in ("entities", "relationships", "communities"))
    nodes = W._prep_nodes(explode_communities(comms, ents)); edges = W._prep_edges(rels)
    CB.parallel_sort_context_batch = D.pool_sort_context_batch
    local = CB.build_local_context(nodes, edges, None, tok, NoopWorkflowCallbacks(), 8000)
    D.shutdown_pool()
    hier = (comms.explode("children").rename({"children": "sub_community"}, axis=1)
            .loc[:, ["community", "level", "sub_community"]]).dropna()
    ok, t_stock, t_fast = True, 0.0, 0.0
    for lvl in get_levels(nodes):
        t = time.time()
        a = CB.build_level_context(pd.DataFrame([]), community_hierarchy_df=hier, local_context_df=local,
                                   tokenizer=tok, level=lvl, max_context_tokens=8000)
        t_stock += time.time() - t; t = time.time()
        b = D.level_context_no_reports(local, lvl)
        t_fast += time.time() - t
        same = (list(a.columns) == list(b.columns) and list(a.index) == list(b.index) and
                all((a[c].astype(str).values == b[c].astype(str).values).all()
                    for c in (S.COMMUNITY_ID, S.CONTEXT_STRING, S.CONTEXT_SIZE, S.CONTEXT_EXCEED_FLAG)))
        print(f"level {lvl}: {len(a)} rows, {int(local[local[S.COMMUNITY_LEVEL] == lvl][S.CONTEXT_EXCEED_FLAG].sum())} over the limit, identical={same}", flush=True)
        ok &= same
    print(f"ALL IDENTICAL={ok}; stock {t_stock:.1f} s, shortcut {t_fast:.2f} s")
