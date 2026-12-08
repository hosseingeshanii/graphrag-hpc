"""How many communities' own context exceeds max_input_length (they would need
their children's reports in the paper / graphrag 1.x algorithm)?
usage: python tools/count_oversized.py RUN_OUT_DIR   (containing root/ and output/)"""
import sys, os
import pandas as pd
import graphrag.data_model.schemas as schemas
from graphrag.config.load_config import load_config
from graphrag_llm.completion import create_completion
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.workflows import create_community_reports as W
from graphrag.index.operations.summarize_communities.explode_communities import explode_communities
from graphrag.index.operations.summarize_communities.graph_context.context_builder import build_local_context

out = sys.argv[1]
cfg = load_config(root_dir=os.path.join(out, "root"))
tok = create_completion(cfg.get_completion_model_config(cfg.community_reports.completion_model_id)).tokenizer
lim = cfg.community_reports.max_input_length
o = os.path.join(out, "output")
ents, rels, comms = (pd.read_parquet(f"{o}/{t}.parquet") for t in ("entities", "relationships", "communities"))
nodes = W._prep_nodes(explode_communities(comms, ents))
ctx = build_local_context(nodes, W._prep_edges(rels), None, tok, NoopWorkflowCallbacks(), lim)
ctx = ctx.merge(comms[["community", "children"]], on="community", how="left")
ctx["has_children"] = ctx["children"].map(lambda c: c is not None and len(c) > 0)
print(f"max_input_length={lim}")
g = ctx.groupby(schemas.COMMUNITY_LEVEL).agg(
    communities=("community", "count"),
    oversized=(schemas.CONTEXT_EXCEED_FLAG, "sum"),
    oversized_with_children=("has_children", lambda s: int((s & ctx.loc[s.index, schemas.CONTEXT_EXCEED_FLAG]).sum())))
print(g); print("total", len(ctx), "oversized", int(ctx[schemas.CONTEXT_EXCEED_FLAG].sum()),
                "oversized with children", int(g.oversized_with_children.sum()))

# The flag above is computed AFTER sort_context() trims to the limit, so it is
# (almost) never True. Measure the untrimmed size: how many contexts were cut?
from graphrag.index.operations.summarize_communities.graph_context.sort_context import sort_context
full = ctx[schemas.ALL_CONTEXT].map(lambda c: tok.num_tokens(sort_context(c, tok, max_context_tokens=None)))
ctx["full_tokens"] = full
ctx["trimmed"] = full > lim
t = ctx.groupby(schemas.COMMUNITY_LEVEL).agg(communities=("community", "count"), trimmed=("trimmed", "sum"),
                                           trimmed_with_children=("trimmed", lambda s: int((s & ctx.loc[s.index, "has_children"]).sum())),
                                           median_full_tokens=("full_tokens", "median"), max_full_tokens=("full_tokens", "max"))
print(t); print("total trimmed", int(ctx.trimmed.sum()), "of", len(ctx), "; with children", int(t.trimmed_with_children.sum()))
