"""PRISM Evidence Lab: aggregate-only ARFP workflow, no photographs or identities."""
import json
from pathlib import Path
import gradio as gr
import pandas as pd
import plotly.express as px

HERE=Path(__file__).resolve().parent
SUMMARY=HERE/"evidence"/"summary.json"

def load_data():
    if not SUMMARY.is_file():
        return None
    content=json.loads(SUMMARY.read_text(encoding="utf-8"))
    if content.get("paper_id")!="2605.01217" or content.get("status")!="measured_analysis_not_claim_verdict":
        raise ValueError("Invalid provenance or paper ID in evidence")
    return content

def view(data,attack):
    if data is None:
        return None,pd.DataFrame(),("**No genuine ARFP results have been bundled yet.** "
            "The workflow is ready for vetted aggregate measurements.")
    frame=pd.DataFrame(data.get("metrics",[]))
    if frame.empty:
        return None,frame,"No aggregate measurements available."
    if attack!="All":
        frame=frame[frame.attack==attack]
    plotdata=frame.melt(id_vars=["attack"],
        value_vars=["proxy_psr_before","proxy_psr_after"],
        var_name="condition",value_name="proxy_psr")
    fig=px.bar(plotdata,x="attack",y="proxy_psr",color="condition",
        barmode="group",range_y=[0,1],
        title="Paired protection-success proxy: before vs after transformation")
    fig.update_layout(height=390)
    note=(
        "**Measured records:** "+str(data.get("n_records","?"))+
        " · **Pseudonymous identity clusters:** "+str(data.get("n_identities","?"))+
        "\n\n**Scientific verdict:** "+data.get("claim_verdict","inconclusive")+
        "\n\nOperational proxy only: the exact author PSR definition and threat-model "
        "parity must be checked before interpreting the plot as reproduction evidence.")
    return fig,frame,note

def build():
    data=load_data()
    attacks=["All"]+(sorted({m["attack"] for m in data["metrics"]}) if data else [])
    with gr.Blocks(title="PRISM | Evidence Lab") as demo:
        gr.Markdown("# PRISM · Evidence Lab\n**When does reversible face privacy survive an attempted restoration?**\n\n"
          "Research workflow for arXiv:2605.01217. This Space processes no facial photos, "
          "biometric feature vectors, or private credentials.")
        with gr.Tab("Compare actual results"):
            selection=gr.Dropdown(attacks,value="All",label="Attack / transformation")
            chart=gr.Plot(label="Protection outcome")
            table=gr.Dataframe(label="Aggregated run evidence",interactive=False)
            text=gr.Markdown()
            selection.change(lambda a:view(data,a),selection,[chart,table,text])
            demo.load(lambda:view(data,"All"),None,[chart,table,text])
        with gr.Tab("Falsification workflow"):
            gr.Markdown("## Six independent evidence gates\n"
              "1. **Real source** — author ARFP code and checkpoint revision, not a simulator.\n"
              "2. **Official claim** — exact hackathon metric, comparator and falsification criterion.\n"
              "3. **Consen(t) + parity** — licensed identities, frozen encoder/gallery/threshold, disjoint splits.\n"
              "4. **Matched attacker** — document restoration protocol, budget and seeds.\n"
              "5. **Uncertainty** — paired observations, subject-cluster confidence intervals and failures.\n"
              "6. **Verdict** — an in-scope, independently checked contradiction is required.\n\n"
              "**Until all are satisfied: inconclusive.**")
        with gr.Tab("Successful reproduction → workflow"):
            gr.Markdown("## Build the Protect–Restore–Verify workflow\n"
              "Use real model outputs to compare **protected → benign transform / independent restorer "
              "→ credential-gated recovery → nonce tamper check**.\n\n"
              "Show paired attack statistics, valid/wrong-key recovery utility, benign false alarms "
              "and model/encoder provenance. Use schematic graphics for faces rather than leaking "
              "real facial images.\n\n"
              "If the claim fails under matching settings, turn the same workflow into a measurable "
              "failure-case explorer. An out-of-scope attack is a *limitation*, not automatic falsification.")
        with gr.Tab("Reproduce & inspect"):
            gr.Markdown("Full protocol: `docs/ARFP_FALSIFICATION_AND_WORKFLOW.md`. "
              "Analysis runner: `tasks/arfp_evidence.py`. "
              "Publishing a workflow requires verified author-model measurements, "
              "full logs, reproducible environment, reference comparison, and a real agent trace.")
    return demo

if __name__=="__main__":
    build().launch()
