"""Gradio Space showing ONLY measured evidence, never manufactured numbers."""
import json
from pathlib import Path
import pandas as pd
import gradio as gr

ROOT=Path(__file__).parent
DATA=ROOT/"evidence.csv"
META=ROOT/"metadata.json"
def load():
    if DATA.exists():
        df=pd.read_csv(DATA)
        return df
    return pd.DataFrame(columns=["paper_id","model","seed","metric","value","protocol","source"])

def refresh(paper_id,metric):
    df=load()
    if not df.empty:
        if paper_id!="All":df=df[df["paper_id"].astype(str)==paper_id]
        if metric!="All":df=df[df["metric"].astype(str)==metric]
    note="These are recorded measurements, not independently verified causal explanations. Inspect the protocol and source columns."
    if df.empty:note="No measured results have been imported. No numbers will be invented."
    return df, note

df=load()
papers=["All"]+sorted(df["paper_id"].dropna().astype(str).unique().tolist()) if not df.empty else ["All"]
metrics=["All"]+sorted(df["metric"].dropna().astype(str).unique().tolist()) if not df.empty else ["All"]
meta=json.loads(META.read_text()) if META.exists() else {}
with gr.Blocks(title="NeurIPS 2026 Evidence Explorer") as demo:
    gr.Markdown("# NeurIPS 2026 · Evidence Explorer\nInteractive, source-grounded experiments — no simulated results.")
    gr.Markdown("**Protocol warning:** EST Table 5 uses two graphs for *training and evaluation*; those accuracies are not held-out.")
    with gr.Row():
        p=gr.Dropdown(papers,value="All",label="Paper")
        m=gr.Dropdown(metrics,value="All",label="Metric")
    view=gr.Dataframe(value=df,interactive=False,label="Actual measured rows")
    message=gr.Markdown("Import measured evidence via scripts/build_space.py")
    p.change(refresh,[p,m],[view,message])
    m.change(refresh,[p,m],[view,message])
    gr.Markdown("## How to verify\nCheck code, experiment command, raw logs, environment and per-seed artifacts before drawing a conclusion. A community vote is not scientific validation.")
    if meta:
        gr.JSON(value=meta,label="Evidence provenance")
if __name__=="__main__":demo.launch()
