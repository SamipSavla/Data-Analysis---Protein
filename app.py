"""
Plant-Based Protein — India Market-Entry Validation Dashboard
=============================================================
A consultant-style Streamlit app for founder decision-making.

Sections:
  1. Overview & KPIs
  2. Descriptive Analysis (cross-tabs by Purchase Intent)
  3. Diagnostic — Buyer Motivation & Segment Deep-Dive
  4. Classification Models (KNN, Decision Tree, Random Forest, Gradient Boosting)
  5. Model Evaluation (metrics, ROC, confusion matrices, FP/FN %)
  6. Findings & Recommendations

Run locally:   streamlit run app.py
Deploy:        push to GitHub -> share.streamlit.io -> point to app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import core

st.set_page_config(page_title="Plant Protein — Market Entry", layout="wide",
                   page_icon="🌱", initial_sidebar_state="expanded")

GREEN = "#2E7D32"; LIME = "#7CB342"; AMBER = "#F9A825"; RED = "#C62828"
GREY = "#90A4AE"; INK = "#1B2A1B"
SEQ = ["#1B5E20", "#388E3C", "#66BB6A", "#A5D6A7", "#C8E6C9", "#E8F5E9"]
INTENT_COLORS = {"High Intent (4-5)": GREEN, "Low Intent (1-3)": GREY}


# ---------------------------------------------------------------- data + models
@st.cache_data(show_spinner=False)
def get_data():
    return core.add_readable(core.load_data())

@st.cache_resource(show_spinner=True)
def get_models(test_size, seed):
    return core.train_and_evaluate(core.load_data(), test_size=test_size, random_state=seed)

df = get_data()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🌱 Market-Entry Validation")
st.sidebar.caption("Plant-Based Protein · India · n = {:,}".format(len(df)))
page = st.sidebar.radio("Navigate", [
    "1 · Overview",
    "2 · Descriptive Analysis",
    "3 · Diagnostic Deep-Dive",
    "4 · Classification Models",
    "5 · Model Evaluation",
    "6 · Sales Pipeline & Opportunity",
    "7 · Findings",
])
st.sidebar.markdown("---")
test_size = st.sidebar.slider("Test set size", 0.15, 0.40, 0.25, 0.05)
seed = st.sidebar.number_input("Random seed", 0, 9999, 42, 1)
st.sidebar.markdown("---")
st.sidebar.info("Target = **High Intent** (Q21 Purchase Intent ≥ 4).")


def kpi(col, label, value, help=None):
    col.metric(label, value, help=help)


# ================================================================ 1. OVERVIEW
if page.startswith("1"):
    st.title("Plant-Based Protein — India Market-Entry Validation")
    st.markdown("**Problem:** Despite health & eco trends, plant-based protein stays niche in India. "
                "This dashboard validates *which products, price, and positioning* break through "
                "mass-market skepticism — and how reliably we can **predict a high-intent buyer.**")

    pos = df["Intent_High"].mean()
    c = st.columns(4)
    kpi(c[0], "Respondents", f"{len(df):,}")
    kpi(c[1], "High Purchase Intent", f"{pos*100:.1f}%", "Q21 score of 4 or 5")
    kpi(c[2], "Avg WTP / serving", "₹"+core.WTP[int(round(df['Q20_WTP'].mean()))],
        "Most-common willingness-to-pay band")
    kpi(c[3], "Currently buy protein", f"{(df['Q16_CurrentPurchase']>=3).mean()*100:.0f}%",
        "Monthly or more often")

    c = st.columns(2)
    fig = px.histogram(df, x="Q21_Intent", color="IntentLabel", color_discrete_map=INTENT_COLORS,
                       category_orders={"Q21_Intent":[1,2,3,4,5]},
                       title="Purchase-Intent distribution (Q21)")
    fig.update_layout(bargap=0.15, xaxis_title="Intent score (1=very unlikely → 5=very likely)",
                      yaxis_title="Respondents", legend_title="")
    c[0].plotly_chart(fig, use_container_width=True)

    pref = (df.groupby("Positioning")["Intent_High"].agg(["size","mean"])
              .reset_index().sort_values("mean", ascending=False))
    fig = px.bar(pref, x="Positioning", y="mean", text=pref["mean"].map(lambda v:f"{v*100:.0f}%"),
                 color="mean", color_continuous_scale="Greens",
                 title="High-intent rate by preferred positioning (Q24)")
    fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False, yaxis_title="% High Intent")
    c[1].plotly_chart(fig, use_container_width=True)

    st.success("Use the left nav to move from **descriptive → diagnostic → predictive**. "
               "Every section is interactive; modeling controls live in the sidebar.")


# ================================================================ 2. DESCRIPTIVE
elif page.startswith("2"):
    st.title("Descriptive Analysis")
    st.caption("Who the market is, and how each cut relates to **Purchase Intent**.")

    dims = {"Age":"Age","Income":"Income","City":"City","Education":"Education",
            "Diet":"Diet","Exercise":"Exercise","Current purchase":"CurrentPurchase",
            "Willingness to pay":"WTP","Decision maker":"DecisionMaker"}
    pick = st.selectbox("Cross-tabulate Purchase Intent by:", list(dims.keys()))
    col = dims[pick]

    order = {"Age":list(core.AGE.values()),"Income":list(core.INCOME.values()),
             "City":list(core.CITY.values()),"Education":list(core.EDU.values()),
             "Diet":list(core.DIET.values()),"Exercise":list(core.EXERCISE.values()),
             "CurrentPurchase":list(core.PURCHASE.values()),"WTP":list(core.WTP.values()),
             "DecisionMaker":list(core.DECISION.values())}.get(col)

    ct = pd.crosstab(df[col], df["IntentLabel"])
    if order: ct = ct.reindex(order)
    ct_pct = ct.div(ct.sum(axis=1), axis=0)

    c = st.columns(2)
    fig = px.bar(ct.reset_index().melt(id_vars=col), x=col, y="value", color="IntentLabel",
                 color_discrete_map=INTENT_COLORS, title=f"Counts — Intent by {pick}",
                 category_orders={col:order} if order else None)
    fig.update_layout(yaxis_title="Respondents", legend_title="")
    c[0].plotly_chart(fig, use_container_width=True)

    fig = px.bar(ct_pct.reset_index().melt(id_vars=col), x=col, y="value", color="IntentLabel",
                 color_discrete_map=INTENT_COLORS, title=f"100%-stacked — Intent share by {pick}",
                 category_orders={col:order} if order else None)
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Share", legend_title="", barmode="stack")
    c[1].plotly_chart(fig, use_container_width=True)

    st.subheader(f"Detailed cross-tabulation — {pick} × Purchase Intent")
    tab = ct.copy()
    tab["Total"] = tab.sum(axis=1)
    tab["% High Intent"] = (ct["High Intent (4-5)"]/tab["Total"]*100).round(1)
    base = df["Intent_High"].mean()*100
    tab["Index vs avg"] = (tab["% High Intent"]/base*100).round(0).astype(int)
    st.dataframe(tab.style.background_gradient(subset=["% High Intent"], cmap="Greens")
                 .format({"% High Intent":"{:.1f}%"}), use_container_width=True)
    st.caption(f"Baseline high-intent rate = **{base:.1f}%**. "
               "*Index vs avg* >100 = over-indexes on high intent (a beachhead); <100 = laggard.")

    st.markdown("---")
    st.subheader("Format & channel demand (top-of-funnel sizing)")
    c = st.columns(2)
    fmt = {c_.replace("Q18fmt_",""):df[c_].mean() for c_ in df.columns if c_.startswith("Q18fmt_") and not c_.endswith("none")}
    fmt = pd.Series(fmt).sort_values()
    fig = px.bar(fmt, orientation="h", title="Willingness to try — by format (Q18)",
                 color=fmt.values, color_continuous_scale="Greens")
    fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False, yaxis_title="", xaxis_title="% willing")
    c[0].plotly_chart(fig, use_container_width=True)

    chan = {c_.replace("Q17chan_",""):df[c_].mean() for c_ in df.columns if c_.startswith("Q17chan_") and not c_.endswith("none")}
    chan = pd.Series(chan).sort_values()
    fig = px.bar(chan, orientation="h", title="Current purchase channels (Q17)",
                 color=chan.values, color_continuous_scale="Greens")
    fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False, yaxis_title="", xaxis_title="% using")
    c[1].plotly_chart(fig, use_container_width=True)


# ================================================================ 3. DIAGNOSTIC
elif page.startswith("3"):
    st.title("Diagnostic Deep-Dive — What Really Drives the Market?")
    st.caption("Probing the bias: is demand health-, fitness-, value-, sustainability-, "
               "taste-, or trust-driven? Each respondent is scored on all six lenses "
               "(standardized) and assigned to their **dominant** driver.")

    dom, ds = core.dominant_driver(core.load_data())
    work = df.copy(); work["Driver"] = dom.values

    share = work["Driver"].value_counts(normalize=True).sort_values(ascending=False)
    conv = work.groupby("Driver")["Intent_High"].mean().reindex(share.index)

    c = st.columns([1.1,1])
    fig = px.bar(share, title="Market share by dominant driver",
                 color=share.values, color_continuous_scale="Greens",
                 text=share.map(lambda v:f"{v*100:.0f}%"))
    fig.update_layout(yaxis_tickformat=".0%", coloraxis_showscale=False,
                      xaxis_title="", yaxis_title="% of respondents", showlegend=False)
    c[0].plotly_chart(fig, use_container_width=True)

    comp = pd.DataFrame({"Share":share, "HighIntent":conv})
    fig = px.scatter(comp.reset_index(), x="Share", y="HighIntent", text="Driver",
                     size=[40]*len(comp), color="HighIntent", color_continuous_scale="Greens",
                     title="Driver attractiveness: size of segment vs. conversion")
    fig.update_traces(textposition="top center")
    fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                      xaxis_title="Segment size", yaxis_title="% High Intent", coloraxis_showscale=False)
    c[1].plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Segment-wise deep dive")
    seg = st.selectbox("Choose a driver segment to profile:", list(share.index))
    sub = work[work["Driver"]==seg]; rest = work[work["Driver"]!=seg]

    c = st.columns(4)
    kpi(c[0],"Segment size",f"{len(sub):,}",f"{len(sub)/len(work)*100:.1f}% of market")
    kpi(c[1],"High intent",f"{sub['Intent_High'].mean()*100:.0f}%",
        f"vs {rest['Intent_High'].mean()*100:.0f}% rest")
    kpi(c[2],"Avg WTP band",core.WTP[int(round(sub['Q20_WTP'].mean()))])
    kpi(c[3],"Already buy ≥monthly",f"{(sub['Q16_CurrentPurchase']>=3).mean()*100:.0f}%")

    # Radar: this segment vs market on the six drivers
    seg_means = ds.loc[sub.index].mean(); mkt_means = ds.mean()
    cats = list(ds.columns)
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=mkt_means[cats].values, theta=cats, fill="toself",
                                  name="Whole market", line_color=GREY))
    fig.add_trace(go.Scatterpolar(r=seg_means[cats].values, theta=cats, fill="toself",
                                  name=seg, line_color=GREEN))
    fig.update_layout(title=f"Driver fingerprint — {seg} vs market (standardized)",
                      polar=dict(radialaxis=dict(visible=True)), showlegend=True)
    c2 = st.columns(2)
    c2[0].plotly_chart(fig, use_container_width=True)

    # Demographic skew of the segment
    demo = (pd.crosstab(sub["Age"], columns="seg", normalize=True)["seg"]
              .reindex(list(core.AGE.values())).fillna(0))
    demo_all = (pd.crosstab(work["Age"], columns="all", normalize=True)["all"]
                  .reindex(list(core.AGE.values())).fillna(0))
    comp2 = pd.DataFrame({seg:demo, "Market":demo_all})
    fig = px.bar(comp2.reset_index().melt(id_vars="Age"), x="Age", y="value", color="variable",
                 barmode="group", color_discrete_map={seg:GREEN,"Market":GREY},
                 title=f"Age mix — {seg} vs market")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_title="Share", legend_title="")
    c2[1].plotly_chart(fig, use_container_width=True)

    # Top claims & triggers for the segment
    st.subheader(f"What moves the {seg} segment")
    c = st.columns(2)
    claims = {k.replace("Q23claim_",""):sub[k].mean() for k in df.columns if k.startswith("Q23claim_") and not k.endswith("none")}
    claims = pd.Series(claims).sort_values().tail(8)
    fig = px.bar(claims, orientation="h", title="Most persuasive claims (Q23)",
                 color=claims.values, color_continuous_scale="Greens")
    fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False, xaxis_title="% selecting", yaxis_title="")
    c[0].plotly_chart(fig, use_container_width=True)

    trig = {k.replace("Q13trig_",""):sub[k].mean() for k in df.columns if k.startswith("Q13trig_") and not k.endswith("nothing")}
    trig = pd.Series(trig).sort_values().tail(8)
    fig = px.bar(trig, orientation="h", title="Strongest purchase triggers (Q13)",
                 color=trig.values, color_continuous_scale="Greens")
    fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False, xaxis_title="% selecting", yaxis_title="")
    c[1].plotly_chart(fig, use_container_width=True)

    with st.expander("How driver scores are built"):
        st.write(core.DRIVER_MAP)
        st.caption("Each component is z-scored across respondents, averaged within a driver, "
                   "and the highest-scoring driver per respondent is their dominant lens.")


# ================================================================ 4. MODELS
elif page.startswith("4"):
    st.title("Supervised Learning — Classification Models")
    st.caption("Predicting **High Purchase Intent**. Feature engineering applied before training.")
    res, meta = get_models(test_size, seed)

    c = st.columns(4)
    kpi(c[0],"Engineered features",meta["n_features"])
    kpi(c[1],"Train rows",f"{meta['n_train']:,}")
    kpi(c[2],"Test rows",f"{meta['n_test']:,}")
    kpi(c[3],"Positive class rate",f"{meta['pos_rate']*100:.1f}%")

    with st.expander("Feature engineering applied (before training)"):
        st.markdown("""
- **Leakage removed:** dropped `Q21_Intent` (target source) and `Q22_Frequency` (post-liking behaviour).
- **One-hot multi-selects:** awareness, brands, triggers, barriers, channels, formats, claims, positioning, decision-maker.
- **Composite scores:** motivation / barrier / attribute means, health-eco mean, awareness & brand counts.
- **Interaction features:** `Mot_minus_Barrier` (net pull), `Total_Awareness`, `Engagement_Index`,
  `Behaviour_x_Motivation`.
- **Scaling:** StandardScaler (essential for KNN; harmless for trees).
- **Split:** stratified train/test to preserve class balance.
        """)

    summ = pd.DataFrame({n:{"Train Acc":r["train_acc"],"Test Acc":r["test_acc"],
                            "Precision":r["precision"],"Recall":r["recall"],
                            "F1":r["f1"],"ROC-AUC":r["roc_auc"]} for n,r in res.items()}).T
    st.subheader("Model leaderboard")
    st.dataframe(summ.style.background_gradient(cmap="Greens")
                 .format("{:.3f}"), use_container_width=True)
    best = summ["ROC-AUC"].idxmax()
    st.success(f"🏆 Best ROC-AUC: **{best}** ({summ.loc[best,'ROC-AUC']:.3f}) · "
               f"Best F1: **{summ['F1'].idxmax()}** ({summ['F1'].max():.3f})")

    st.subheader("Feature importance (best tree-based model)")
    imp = res[best]["importances"]
    if imp is None:
        imp = res["Random Forest"]["importances"]; best = "Random Forest"
    top = imp.head(15)[::-1]
    fig = px.bar(top, orientation="h", color=top.values, color_continuous_scale="Greens",
                 title=f"Top 15 predictors of High Intent — {best}")
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Importance", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)


# ================================================================ 5. EVALUATION
elif page.startswith("5"):
    st.title("Model Evaluation & Stability")
    res, meta = get_models(test_size, seed)
    names = list(res.keys())

    # ---- grouped metric bars ----
    st.subheader("Accuracy, Precision, Recall, F1")
    mlong = []
    for n,r in res.items():
        for m in ["train_acc","test_acc","precision","recall","f1"]:
            mlong.append({"Model":n,"Metric":m.replace("_"," ").title(),"Value":r[m]})
    mlong = pd.DataFrame(mlong)
    fig = px.bar(mlong, x="Model", y="Value", color="Metric", barmode="group",
                 color_discrete_sequence=SEQ, title="Per-model metric comparison")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0,1])
    st.plotly_chart(fig, use_container_width=True)

    c = st.columns(2)
    gap = pd.Series({n:res[n]["train_acc"]-res[n]["test_acc"] for n in names})
    fig = px.bar(gap, title="Overfitting check: Train − Test accuracy gap",
                 color=gap.values, color_continuous_scale="RdYlGn_r")
    fig.update_layout(yaxis_tickformat=".1%", coloraxis_showscale=False, xaxis_title="", yaxis_title="Gap")
    c[0].plotly_chart(fig, use_container_width=True)
    c[0].caption("Smaller gap = more stable / less overfit.")

    # ---- ROC curves ----
    fig = go.Figure()
    pal = [GREEN, AMBER, "#1565C0", RED]
    for (n,r),col in zip(res.items(), pal):
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], name=f"{n} (AUC={r['roc_auc']:.2f})",
                                 line=dict(color=col, width=2)))
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(dash="dash",color=GREY),name="Chance"))
    fig.update_layout(title="ROC curves", xaxis_title="False Positive Rate",
                      yaxis_title="True Positive Rate", legend=dict(x=0.45,y=0.05))
    c[1].plotly_chart(fig, use_container_width=True)

    # ---- confusion matrices ----
    st.subheader("Confusion matrices  &  False-Positive / False-Negative contribution")
    cols = st.columns(2)
    labels = ["Low (0)","High (1)"]
    for i,(n,r) in enumerate(res.items()):
        cm = r["cm"]; total = cm.sum()
        pct = cm/total*100
        z = cm
        ann = [[f"{cm[a,b]}<br>({pct[a,b]:.1f}%)" for b in range(2)] for a in range(2)]
        fig = go.Figure(data=go.Heatmap(z=z, x=["Pred Low","Pred High"], y=["True Low","True High"],
                        colorscale="Greens", showscale=False, text=ann, texttemplate="%{text}"))
        fig.update_layout(title=f"{n}", height=320,
                          yaxis_autorange="reversed")
        cols[i%2].plotly_chart(fig, use_container_width=True)

    st.subheader("False-positive vs false-negative breakdown (% of test set)")
    fpfn = pd.DataFrame({n:{"False Positive %":r["fp_pct"],"False Negative %":r["fn_pct"],
                           "Total Error %":r["fp_pct"]+r["fn_pct"]} for n,r in res.items()}).T
    c = st.columns([1,1])
    fig = px.bar(fpfn[["False Positive %","False Negative %"]].reset_index().melt(id_vars="index"),
                 x="index", y="value", color="variable", barmode="group",
                 color_discrete_map={"False Positive %":AMBER,"False Negative %":RED},
                 title="FP vs FN contribution by model")
    fig.update_layout(xaxis_title="", yaxis_title="% of test predictions", legend_title="")
    c[0].plotly_chart(fig, use_container_width=True)
    c[1].dataframe(fpfn.style.background_gradient(cmap="Reds").format("{:.1f}%"),
                   use_container_width=True)
    c[1].caption("**False Positive** = predicted high-intent but actually low → wasted acquisition spend.  \n"
                 "**False Negative** = predicted low but actually high → missed customer.")


# ================================================================ 6. PIPELINE
elif page.startswith("6"):
    st.title("Sales Pipeline & Opportunity Sizing")
    st.caption("From validated demand to an actionable launch plan: funnel, pricing, "
               "hero claims, SKU/channel map, retention value and what's blocking the rest.")
    raw = core.load_data()

    # ---- conversion funnel ----
    st.subheader("Validation-to-sales funnel")
    aware = (raw["BrandAware_Count"] > 0).mean()
    buyer = (df["Q16_CurrentPurchase"] >= 3).mean()
    intent = df["Intent_High"].mean()
    repeat = (df["Q22_Frequency"] >= 4).mean()
    stages = ["Category aware\n(know a brand)", "Active protein buyer\n(≥monthly)",
              "High purchase intent\n(Q21 ≥ 4)", "Likely repeat\n(≥4×/month)"]
    vals = [aware*100, buyer*100, intent*100, repeat*100]
    fig = go.Figure(go.Funnel(y=stages, x=vals, textinfo="value+percent initial",
                              marker=dict(color=[GREEN, LIME, AMBER, "#1565C0"])))
    fig.update_layout(title="Demand funnel (% of respondents)", height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"**{aware*100:.0f}%** are category-aware yet only **{buyer*100:.0f}%** buy regularly today — "
               f"a large *awareness-to-trial* gap a new brand can convert. **{intent*100:.0f}%** are ready to try, "
               f"and **{repeat*100:.0f}%** signal repeat behaviour (the subscription core).")

    # ---- pricing / WTP ----
    st.markdown("---")
    st.subheader("Price sensitivity & willingness-to-pay (Q20)")
    c = st.columns([1.3, 1])
    wtp = (df["WTP"].value_counts(normalize=True).reindex(list(core.WTP.values()))*100).round(1)
    fig = px.bar(wtp, title="WTP per 25-30g serving (₹)", color=wtp.values,
                 color_continuous_scale="Greens", text=wtp.map(lambda v: f"{v:.0f}%"))
    fig.update_layout(coloraxis_showscale=False, xaxis_title="₹ band", yaxis_title="% respondents", showlegend=False)
    c[0].plotly_chart(fig, use_container_width=True)
    prem = (raw["Q20_WTP"] >= 3).mean()
    hi_prem = ((df.Intent_High == 1) & (raw.Q20_WTP >= 4)).mean()
    kpi(c[1], "Willing ≥ ₹100/serving", f"{prem*100:.0f}%")
    kpi(c[1], "Premium core (High intent & ≥₹150)", f"{hi_prem*100:.0f}%",
        "Target segment for a premium hero SKU")
    c[1].caption("Anchor the hero serving in the **₹100–150** band (modal + above-median WTP); "
                 "use a sub-₹50 sachet as the trial wedge.")

    # ---- claim lift ----
    st.markdown("---")
    st.subheader("Which claims actually move intent? (Q23 — message testing)")
    base = df["Intent_High"].mean()
    rows = []
    for col in [x for x in df.columns if x.startswith("Q23claim_") and not x.endswith("none")]:
        w = df[df[col] == 1]["Intent_High"].mean()
        wo = df[df[col] == 0]["Intent_High"].mean()
        rows.append({"Claim": col.replace("Q23claim_", ""),
                     "Lift (pp)": (w-wo)*100, "Reach %": df[col].mean()*100,
                     "High-intent rate %": w*100})
    cl = pd.DataFrame(rows).sort_values("Lift (pp)")
    fig = px.bar(cl, x="Lift (pp)", y="Claim", orientation="h", color="Lift (pp)",
                 color_continuous_scale="RdYlGn", title="Claim → High-intent lift (pp vs non-selectors)")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    c = st.columns(2)
    c[0].success("**Hero claims:** “30g+ protein”, “100% plant-based”, “zero artificial”, "
                 "“eco-friendly packaging” — strong positive lift.")
    c[0].caption("“30g protein” has the highest lift (+49pp) but modest reach (16%) → use it as the "
                 "**performance hook**; “100% plant-based” pairs high lift with ~50% reach → the **mass message**.")
    c[1].error("**Avoid as primary:** “cheaper per serving” and “tastes Indian” show *negative* lift — "
               "discount-led / taste-led framing attracts low-intent, price-shoppers.")
    c[1].caption("Counter-intuitive but important: leading on price signals a commodity and depresses "
                 "the premium core. Keep value as a *secondary reassurance*, not the headline.")

    # ---- SKU x channel launch map ----
    st.markdown("---")
    st.subheader("Launch SKU & channel map (demand among high-intent buyers)")
    c = st.columns(2)
    hi = df[df.Intent_High == 1]
    fmt = {k.replace("Q18fmt_", ""): hi[k].mean() for k in df.columns
           if k.startswith("Q18fmt_") and not k.endswith("none")}
    fmt = pd.Series(fmt).sort_values()
    fig = px.bar(fmt, orientation="h", color=fmt.values, color_continuous_scale="Greens",
                 title="Format demand — high-intent buyers (Q18)")
    fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", xaxis_title="% willing", yaxis_title="")
    c[0].plotly_chart(fig, use_container_width=True)
    chan = {k.replace("Q17chan_", ""): hi[k].mean() for k in df.columns
            if k.startswith("Q17chan_") and not k.endswith("none")}
    chan = pd.Series(chan).sort_values()
    fig = px.bar(chan, orientation="h", color=chan.values, color_continuous_scale="Greens",
                 title="Channel reach — high-intent buyers (Q17)")
    fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", xaxis_title="% using", yaxis_title="")
    c[1].plotly_chart(fig, use_container_width=True)
    st.caption("**SKU priority:** Powder → Protein bar → RTD shake. "
               "**Channel priority:** Amazon/Flipkart → Supermarket → Brand D2C → Gym. "
               "Kirana indexes low among high-intent — not a launch priority.")

    # ---- retention / LTV proxy + household veto ----
    st.markdown("---")
    c = st.columns(2)
    freq = (hi["Q22_Frequency"].value_counts(normalize=True).sort_index()*100).round(1)
    freq.index = freq.index.map({1: "0×", 2: "1×", 3: "2-3×", 4: "4-6×", 5: "7+×"})
    fig = px.bar(freq, title="Repeat frequency of high-intent buyers (Q22 — LTV proxy)",
                 color=freq.values, color_continuous_scale="Greens", text=freq.map(lambda v: f"{v:.0f}%"))
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Purchases / month", yaxis_title="% of high-intent", showlegend=False)
    c[0].plotly_chart(fig, use_container_width=True)
    c[0].caption(f"**{(hi['Q22_Frequency']>=4).mean()*100:.0f}%** of high-intent buyers would purchase ≥4×/month "
                 "→ a real subscription/auto-replenish opportunity to lock in LTV.")
    veto = (df.groupby("DecisionMaker")["Intent_High"].mean()*100).reindex(list(core.DECISION.values())).round(1)
    fig = px.bar(veto, title="High-intent rate by household decision-maker (Q25)",
                 color=veto.values, color_continuous_scale="Greens", text=veto.map(lambda v: f"{v:.0f}%"))
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="% High Intent", showlegend=False)
    c[1].plotly_chart(fig, use_container_width=True)
    c[1].caption("**Self-deciders convert ~53%** vs joint/parent households ~21-33%. Target individual "
                 "decision-makers first; household 'veto' is a real conversion drag to design around (family-nutrition messaging).")

    # ---- barrier teardown ----
    st.markdown("---")
    st.subheader("What blocks the low-intent majority? (Q15 — objections to overcome)")
    low = df[df.Intent_High == 0]
    bar = {k.replace("Q15barr_", ""): low[k].mean() for k in df.columns
           if k.startswith("Q15barr_") and not k.endswith("already_buy")}
    bar = pd.Series(bar).sort_values()
    fig = px.bar(bar, orientation="h", color=bar.values, color_continuous_scale="Reds",
                 title="Active barriers among low-intent respondents")
    fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", xaxis_title="% citing barrier", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Top objections: **price (69%), not-traditional (61%), chemical-processing fear (55%), "
               "protein-quality doubt (52%)**. Counter with trial-pack pricing, Indian-recipe formats, "
               "‘zero artificial’ + clinical/30g-protein proof — directly mapping to the high-lift claims above.")


# ================================================================ 7. FINDINGS
elif page.startswith("7"):
    st.title("Findings & Recommendations")
    res, meta = get_models(test_size, seed)
    best = max(res, key=lambda n: res[n]["roc_auc"])
    dom, ds = core.dominant_driver(core.load_data())
    work = df.copy(); work["Driver"]=dom.values
    share = work["Driver"].value_counts(normalize=True)
    conv = work.groupby("Driver")["Intent_High"].mean()

    st.subheader("1 · Is the idea validated?")
    st.markdown(f"""
- **{df['Intent_High'].mean()*100:.0f}%** of respondents show **high purchase intent** for a new
  plant-based protein launched in the next 3 months — a credible mass-market beachhead, not a niche.
- Intent is **predictable**: the best model (**{best}**, ROC-AUC **{res[best]['roc_auc']:.2f}**,
  F1 **{res[best]['f1']:.2f}**) cleanly separates high- from low-intent buyers, so acquisition spend
  can be **targeted** rather than sprayed.
""")

    st.subheader("2 · What kind of market is it? (driver bias)")
    top_share = share.idxmax(); top_conv = conv.idxmax()
    st.markdown(f"""
- **Largest segment:** *{top_share}* ({share.max()*100:.0f}% of the market).
- **Highest-converting segment:** *{top_conv}* ({conv.max()*100:.0f}% high intent).
- The market is **not** primarily price-led; **health and fitness/performance** motivations dominate
  the high-intent core, with **trust** acting as the key unlock and **taste/Indian-flavour** as the
  retention lever. (Explore the Diagnostic tab for the full fingerprint.)
""")

    st.subheader("3 · Go-to-market implications")
    st.markdown("""
- **Product:** lead with formats that over-index among high-intent buyers (powder → protein bar → RTD);
  use a low-risk **₹30–50 sachet / trial pack** as the conversion SKU.
- **Price:** anchor the hero serving in the **₹100–150** band (modal + above-median WTP). Do **not**
  headline "cheaper than whey" — the data shows discount-led framing has *negative* intent lift; keep
  value as secondary reassurance.
- **Message (tested):** hero claims are **"30g+ protein" (performance hook)** and **"100% plant-based"
  (mass message)**, reinforced by **"zero artificial"** and **eco packaging**; overlay
  *made-in-India / doctor-developed* for trust.
- **Channel:** prioritize where high-intent buyers already are — **Amazon/Flipkart → Supermarket →
  Brand D2C → Gym** (kirana indexes low).
- **Retention:** ~28% would buy ≥4×/month → launch an **auto-replenish / subscription** to capture LTV.
- See the **Sales Pipeline & Opportunity** tab for the full funnel, claim-lift, SKU/channel and barrier teardown.
""")

    st.subheader("4 · Model reliability for the sales pipeline")
    fp = np.mean([r["fp_pct"] for r in res.values()])
    fn = np.mean([r["fn_pct"] for r in res.values()])
    st.markdown(f"""
- Across models, **false positives ≈ {fp:.1f}%** (wasted spend) and
  **false negatives ≈ {fn:.1f}%** (missed buyers) of the test set.
- For a launch, tune the threshold toward **lower false negatives** to maximize reach; once CAC is
  understood, rebalance toward precision to protect margin.
""")

    st.info("This dashboard is reproducible end-to-end: clean data → feature engineering → "
            "four classifiers → evaluation → findings. Adjust the test split / seed in the sidebar "
            "to confirm stability.")

st.sidebar.markdown("---")
st.sidebar.caption("Built for founder decision-making · reproducible & deployable.")
