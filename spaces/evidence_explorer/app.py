"""Readable, engaging evidence dashboard that NEVER invents scores."""
import json
import re
from pathlib import Path
import gradio as gr
import pandas as pd
import plotly.express as px

BASE=Path(__file__).parent
SOURCE=BASE/"evidence.csv"
META=BASE/"evidence_manifest.json"
df=pd.read_csv(SOURCE) if SOURCE.exists() else pd.DataFrame(
    columns=["paper_id","model","seed","metric","value","protocol","source"])
meta=json.loads(META.read_text()) if META.is_file() else {}
if not df.empty:
    df["paper_id"]=df.paper_id.astype(str)
    df["seed"]=df.seed.astype(int)
    df["value"]=pd.to_numeric(df.value,errors="coerce")
    df=df.dropna(subset=["value"])

CSS="""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.gradio-container {font-family:'DM Sans',system-ui,sans-serif !important;max-width:1220px !important}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif !important;letter-spacing:-.03em}
.hero {padding:26px 30px;border-radius:20px;border:1px solid var(--border-color-primary);background:var(--background-fill-secondary)}
.note {font-size:13px !important;line-height:1.55}
"""

def unique(col):
    return sorted(df[col].dropna().astype(str).unique()) if not df.empty else []

def display(paper,metric,model):
    filtered=df.copy()
    if paper!="All":filtered=filtered[filtered.paper_id==paper]
    if metric!="All":filtered=filtered[filtered.metric==metric]
    if model!="All":filtered=filtered[filtered.model==model]
    if filtered.empty:
        return None,filtered,"No measured observations satisfy these filters. No synthetic results are shown."
    chart=px.scatter(filtered,x="seed",y="value",color="model",symbol="metric",
        hover_data=["paper_id","protocol","source"],title="Measured results, one point per recorded observation",
        template="plotly_white")
    chart.update_traces(marker=dict(size=10,opacity=.85))
    chart.update_layout(height=450,legend_title_text="",margin=dict(l=20,r=20,t=70,b=20))
    stats=filtered.groupby(["paper_id","model","metric"],as_index=False)["value"].agg(["count","mean","std"]).reset_index()
    text=("**Observations:** "+str(len(filtered))+"  ·  **Unique seeds:** "+
          str(filtered.seed.nunique())+"  ·  **Model/condition variants:** "+
          str(filtered.model.nunique())+
          "\n\nA point is a measurement, not a proof of falsification. "
          "Check the protocol, number of independent seeds, source and metric semantics. "
          "Do not interpret tiny floating-point argmax differences as meaningful distinctions.")
    return chart,filtered,text

title=meta.get("paper_title","NeurIPS 2026 · Reproduction Evidence")
scope=meta.get("scope","Data are measured observations only; underlying claims require independent verification.")
with gr.Blocks(css=CSS,title="Research Evidence • NeurIPS 2026") as demo:
    gr.HTML("<div class='hero'><div style='letter-spacing:.14em;font-size:12px;font-weight:700;color:#687b99'>OPEN RESEARCH · NEURIPS REPRODUCIBILITY</div>"
            "<h1 style='font-size:34px;margin:12px 0 0'>Measure the claim. Inspect the evidence.</h1>"
            "<p style='max-width:770px;color:#74839a'>Explore actual model runs, compare measured behaviors and check the provenance of each point.</p></div>")
    gr.Markdown("### "+title+"\n"+scope)
    with gr.Row():
        paper=gr.Dropdown(["All"]+unique("paper_id"),value="All",label="Paper")
        metric=gr.Dropdown(["All"]+unique("metric"),value="All",label="Metric")
        model=gr.Dropdown(["All"]+unique("model"),value="All",label="Model or condition")
    chart=gr.Plot(label="Evidence plot")
    stats=gr.Markdown()
    table=gr.Dataframe(interactive=False,label="Source-linked measured observations")
    gr.Markdown("### How to interpret these measurements\nThe same metric may cover very different evaluation settings. "
        "Source metadata and logs are essential; some studies use an in-sample fit rather than a held-out test. "
        "No endorsement or scientific verdict is implied by a plotted accuracy.")
    paper.change(display,[paper,metric,model],[chart,table,stats])
    metric.change(display,[paper,metric,model],[chart,table,stats])
    model.change(display,[paper,metric,model],[chart,table,stats])
    demo.load(display,[paper,metric,model],[chart,table,stats])
if __name__=="__main__":
    demo.launch()
