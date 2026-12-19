"""LoopShield AI dashboard. Run with: streamlit run app.py"""
import os
import tempfile
import uuid

import altair as alt
import pandas as pd
import streamlit as st

from agent.llm import PROVIDERS, LLMError, RealLLM
from agent.simulator import (SCENARIOS, explain_stop, run_scenario,
                             run_unguarded)
from db.database import (DB_PATH, clear_all, get_alerts, get_events,
                         get_runs, get_summary)
from guard.monitor import GuardConfig

st.set_page_config(page_title="LoopShield AI", page_icon="\U0001F6E1",
                   layout="wide")

NOTES = {
    "normal": "A healthy task. It should finish untouched.",
    "direct_loop": "Retries the same failing action again and again.",
    "oscillating_loop": "Two actions take turns and never make progress.",
    "runaway": "Always new work, but the prompt and the bill keep growing.",
}

st.title("LoopShield AI")
st.caption("A safety layer that watches an AI agent and stops it when it "
           "loops or overspends.")
with st.expander("How it works"):
    st.markdown(
        "1. The agent asks the AI model what to do next, then runs a tool.\n"
        "2. **Every** model and tool call passes through LoopShield first.\n"
        "3. LoopShield counts steps, API calls, tokens, cost and time, and "
        "fingerprints each action.\n"
        "4. If a limit is broken, or a loop (A-A-A or A-B-A-B) appears, it "
        "raises an error and the run stops with a clear reason.\n"
        "5. Every run is saved, so alerts, traces and costs can be reviewed.")

# ---------- sidebar ----------
with st.sidebar:
    st.header("1. Choose the AI")
    mode = st.radio("AI mode", ["Mock AI (free, instant)",
                                "Live AI (free API key)"],
                    label_visibility="collapsed")
    live = mode.startswith("Live")
    base_url = model = api_key = custom_task = ""
    if live:
        provider = st.selectbox("Provider", list(PROVIDERS))
        preset = PROVIDERS[provider]
        st.caption(preset["hint"])
        base_url = st.text_input("Base URL", preset["base_url"],
                                 key=f"url_{provider}")
        model = st.text_input("Model name", preset["model"],
                              key=f"model_{provider}")
        api_key = st.text_input("API key", type="password",
                                value=os.getenv("LOOPSHIELD_API_KEY", ""))
        st.caption("The key stays in this browser session. It is never "
                   "saved or logged.")
        custom_task = st.text_area("Custom task (optional)")
        if st.button("Test connection"):
            if not (base_url and model and api_key):
                st.error("Fill in the base URL, model name and key first.")
            else:
                try:
                    reply, _, _ = RealLLM(api_key, model, base_url).chat(
                        [{"role": "user",
                          "content": "Reply with the single word: ok"}])
                    st.success("Connected. The model replied: "
                               f"{reply.strip()[:40] or '(empty reply)'}")
                except LLMError as exc:
                    st.error(str(exc))
    else:
        st.caption("A scripted model that behaves the same every time. "
                   "No account and no cost.")

    st.header("2. Guard limits")
    usd_to_inr = st.number_input(
        "USD to INR rate", min_value=50.0, max_value=150.0, value=94.85,
        step=0.05, format="%.2f",
        help="Costs are calculated in dollars inside the guard and shown "
             "in rupees. Change this to today's rate if you like.")
    config = GuardConfig(
        max_steps=st.slider("Max steps", 1, 50, 15),
        max_api_calls=st.slider("Max API calls (model + tool)", 2, 100, 25),
        max_tokens=st.slider("Max tokens", 500, 30000, 6000, step=500),
        max_cost_usd=st.slider("Max cost (\u20b9)", 0.10, 20.00, 5.00,
                               step=0.10, format="%.2f") / usd_to_inr,
        repeat_threshold=st.slider("Identical repeats (A-A-A)", 2, 6, 3),
        cycle_repeats=st.slider("Cycle repeats (A-B-A-B)", 2, 4, 2),
    )
    delay = st.slider("Trace delay (seconds)", 0.0, 1.0, 0.2, step=0.1)

    st.header("3. History")
    local_history = st.checkbox(
        "Keep history in loopshield.db (local use only)", value=False,
        help="Off: each browser session gets its own private history, "
             "which suits a public demo.")


def current_db():
    if local_history:
        return DB_PATH
    if "db_path" not in st.session_state:
        name = f"loopshield_{uuid.uuid4().hex}.db"
        st.session_state.db_path = os.path.join(tempfile.gettempdir(), name)
    return st.session_state.db_path


def make_llm():
    if not live:
        return None
    if not (base_url and model and api_key):
        st.error("Enter the base URL, model name and API key in the "
                 "sidebar first.")
        st.stop()
    return RealLLM(api_key, model, base_url)


def inr(usd):
    """Dollars (used inside the guard) shown as rupees."""
    value = usd * usd_to_inr
    return f"\u20b9{value:,.2f}" if value >= 1 else f"\u20b9{value:.4f}"


def percent(part, whole):
    return 0.0 if whole <= 0 else 100.0 * part / whole


db = current_db()

# ---------- scenario buttons ----------
st.subheader("Run a test scenario")
if live:
    st.caption("Live AI: the real model gets a task designed to tempt it "
               "into looping or overspending. Results can differ from run "
               "to run, and LoopShield reacts to whatever it does.")
else:
    st.caption("Mock AI: scripted behaviour, so every run is repeatable.")
chosen = None
for column, (key, info) in zip(st.columns(len(SCENARIOS)), SCENARIOS.items()):
    if column.button(info["label"], width="stretch"):
        chosen = key
    column.caption(NOTES[key])

if chosen:
    llm = make_llm()
    st.markdown("**Live execution trace**")
    trace_box = st.empty()
    lines = []

    def show(event):
        lines.append(f"step {event['step']:>2} | {event['type']:<5} | "
                     f"{event['detail']}")
        trace_box.code("\n".join(lines), language="text")

    result = run_scenario(chosen, config, llm=llm,
                          task=custom_task or None, on_event=show,
                          delay=delay, db_path=db)
    st.session_state.last = {
        "result": result,
        "compare": None if live else run_unguarded(chosen),
        "limit": config.max_tokens,
        "explanation": None,
    }
    st.rerun()


# ---------- result of the latest run ----------
def metric_card(column, label, value, note="", badge=""):
    with column.container(border=True):
        st.metric(label, value)
        if badge:
            st.markdown(badge)
        if note:
            st.caption(note)


def usage_chart(last):
    """Bar chart: tokens used so far at each step, with the budget line."""
    with_name = "With LoopShield"
    without_name = "Without LoopShield (stopped by hand at 50 steps)"
    rows = [{"Step": u["step"], "Tokens": u["tokens"], "Series": with_name}
            for u in last["result"]["usage"]]
    names, colors = [with_name], ["#1f7a5c"]
    if last["compare"]:
        rows += [{"Step": u["step"], "Tokens": u["tokens"],
                  "Series": without_name} for u in last["compare"]["usage"]]
        names.append(without_name)
        colors.append("#d64545")
    frame = pd.DataFrame(rows)
    encode = dict(
        x=alt.X("Step:O", title="Step"),
        y=alt.Y("Tokens:Q", title="Tokens used so far (compressed scale)",
                scale=alt.Scale(type="symlog", constant=500)),
        color=alt.Color("Series:N", title=None,
                        scale=alt.Scale(domain=names, range=colors),
                        legend=alt.Legend(orient="bottom")),
        tooltip=["Series", "Step", "Tokens"])
    if int(alt.__version__.split(".")[0]) >= 5:
        encode["xOffset"] = "Series:N"
    bars = alt.Chart(frame).mark_bar().encode(**encode)
    budget = pd.DataFrame({"Tokens": [last["limit"]],
                           "Label": [f"Token budget ({last['limit']:,})"]})
    line = alt.Chart(budget).mark_rule(
        color="#12261f", strokeDash=[6, 4], size=2).encode(y="Tokens:Q")
    label = alt.Chart(budget).mark_text(
        align="left", dy=-8, color="#12261f", fontWeight="bold").encode(
        y="Tokens:Q", text="Label:N", x=alt.value(4))
    return (bars + line + label).properties(height=380)


last = st.session_state.get("last")
if last:
    res, cmp = last["result"], last["compare"]
    st.markdown("**Execution trace**")
    st.code("\n".join(
        f"step {e['step']:>2} | {e['type']:<5} | {e['detail']}"
        for e in res["events"]), language="text")

    if res["status"] == "COMPLETED":
        st.success(f"Completed: {res['final_output']}")
    elif res["status"] == "TERMINATED":
        st.error(f"LoopShield stopped the agent. "
                 f"{res['termination_reason']}: {res['message']}")
        st.info(res["final_output"])
    else:
        st.warning(f"Run failed: {res['message']}")

    cols = st.columns(4)
    metric_card(cols[0], "Steps", res["steps"])
    metric_card(cols[1], "API calls", res["api_calls"])
    metric_card(cols[2], "Tokens", f"{res['tokens']:,}")
    metric_card(cols[3], "Cost", inr(res["cost"]))

    if res["status"] == "TERMINATED" and res["mode"] == "real":
        if st.button("Explain this stop with AI"):
            try:
                last["explanation"] = explain_stop(make_llm(), res)
            except LLMError as exc:
                last["explanation"] = f"Could not get an explanation: {exc}"
        if last["explanation"]:
            st.info(last["explanation"])

    st.subheader("With vs without LoopShield")
    if cmp:
        saved = max(0.0, cmp["cost"] - res["cost"])
        base = cmp["cost"]
        kept_pct = percent(res["cost"], base)
        saved_pct = percent(saved, base)
        cols = st.columns(3)
        metric_card(cols[0], "Without LoopShield", inr(base),
                    f"{cmp['steps']} steps, {cmp['tokens']:,} tokens "
                    "(stopped by hand at 50 steps)",
                    badge=":gray[**100.0% of cost (baseline)**]")
        metric_card(cols[1], "With LoopShield", inr(res["cost"]),
                    f"{res['steps']} steps, {res['tokens']:,} tokens",
                    badge=f":blue[**{kept_pct:.1f}% of baseline cost**]")
        metric_card(cols[2], "Cost avoided (measured)", inr(saved),
                    "Same agent, same mock AI, safety net removed.",
                    badge=f":green[**{saved_pct:.1f}% efficiency "
                          "(cost saved)**]")
        st.caption("Costs use illustrative model prices, converted to "
                   f"rupees at \u20b9{usd_to_inr:.2f} per US dollar "
                   "(change it in the sidebar).")
    else:
        st.caption("Live AI runs are not repeated without protection, so "
                   "your free quota is not spent on a runaway.")
    if res["usage"]:
        st.caption("Tokens used so far, step by step. A run that crosses "
                   "the dashed budget line is stopped. The vertical axis is "
                   "compressed so small and huge runs both stay visible.")
        st.altair_chart(usage_chart(last), width="stretch")

# ---------- history ----------
st.divider()
st.subheader("Overall protection summary")
summary = get_summary(db)
cols = st.columns(4)
metric_card(cols[0], "Total runs", summary["total_runs"])
metric_card(cols[1], "Blocked loops", summary["blocked_loops"])
metric_card(cols[2], "Budget stops", summary["budget_stops"])
metric_card(cols[3], "Estimated cost saved", inr(summary["total_saved"]))
st.caption("Saved cost is a projection: average cost per step so far, "
           "extended to an assumed 50-step runaway. Prices are illustrative.")

runs = get_runs(db)
if not runs:
    st.info("No runs yet. Press a scenario button above.")
    st.stop()

alerts_tab, runs_tab, trace_tab = st.tabs(["Alerts", "Run history", "Trace"])
with alerts_tab:
    alerts = get_alerts(db)
    if alerts:
        st.dataframe(pd.DataFrame(alerts), hide_index=True)
    else:
        st.write("No alerts yet.")
with runs_tab:
    st.dataframe(pd.DataFrame(runs), hide_index=True)
with trace_tab:
    run_id = st.selectbox("Run id", [r["id"] for r in runs])
    st.dataframe(pd.DataFrame(get_events(run_id, db)), hide_index=True)

if st.button("Clear history"):
    clear_all(db)
    st.session_state.pop("last", None)
    st.rerun()
