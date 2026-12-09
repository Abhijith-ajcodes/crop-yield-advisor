"""Crop Yield Advisory Assistant - Streamlit UI."""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

import analysis as an
import llm_client as llm

st.set_page_config(page_title="Crop Yield Advisory Assistant", page_icon="🌾", layout="wide")
SAMPLE_CSV = Path(__file__).parent / "data" / "crop_yield.csv"

st.title("🌾 Crop Yield Advisory Assistant")
st.caption("Compare farm yields, find low-yield farms, and draft a cautious advisory in English and Tamil/Hindi.")
st.info("This tool only describes what the data shows. **Local agriculture experts must confirm any action** "
        "before it is shared with a farmer. Do not upload real personal or confidential data.")

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    basis = st.radio("Compare each farm with", [an.BASIS_DISTRICT_CROP, an.BASIS_DISTRICT],
                     help="Comparing a paddy farm with a sugarcane farm is not meaningful, so the default is "
                          "the same crop in the same district.")
    threshold_pct = st.slider("Low-yield threshold (% of average)", 50, 100, 80, step=5)
    language = st.selectbox("Translate advisory into", list(llm.LANGUAGES))
    prompt_version = st.selectbox("Prompt version", ["v2", "v1"],
                                  help="v1 = baseline prompt, v2 = after the one prompt improvement (see README).")
    st.caption(f"Model: `{llm.get_model()}`")
    if not llm.get_api_key():
        st.warning("GROQ_API_KEY not found. Add it to Streamlit secrets or a .env file to enable the AI features.")

threshold = threshold_pct / 100

# ---------------- 1. upload ----------------
st.header("1. Upload data")
uploaded = st.file_uploader("Upload crop_yield.csv", type=["csv"])
use_sample = st.checkbox("Use the bundled synthetic sample data (data/crop_yield.csv)")

source = None
if uploaded is not None:
    source = io.BytesIO(uploaded.getvalue())
elif use_sample:
    source = SAMPLE_CSV
if source is None:
    st.info("Upload a CSV with columns: " + ", ".join(an.REQUIRED_COLUMNS) + " - or tick the sample data box.")
    st.stop()

try:
    df, warnings = an.load_and_validate(source)
except an.DataError as e:
    st.error(str(e))
    st.stop()
for w in warnings:
    st.warning(w)

st.subheader("Data preview")
st.dataframe(df, height=250)

data = an.add_benchmarks(df, basis, threshold)
low = an.low_yield_table(data)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Farms", len(data))
c2.metric("Districts", data["district"].nunique())
c3.metric("Low-yield farms", len(low))
c4.metric("Not comparable (only 1 farm in group)", int((~data["comparable"]).sum()))
if (~data["comparable"]).any():
    st.caption("Farms that are alone in their comparison group cannot be compared, so they are never flagged.")

# ---------------- 2. comparison ----------------
st.header("2. Yield comparison")
left, right = st.columns(2)
with left:
    st.subheader("Average yield per district and crop")
    st.dataframe(an.average_yield_table(df))
with right:
    st.subheader("District comparison chart")
    crop = st.selectbox("Crop", sorted(df["crop"].unique()))
    st.bar_chart(an.district_chart_data(df, crop, threshold))
    st.caption("Yield in quintals per acre. Each crop is shown separately because crop yields are on very different scales.")

# ---------------- 3. low-yield farms ----------------
st.header("3. Low-yield farms")
if low.empty:
    st.success(f"No farms are below {threshold_pct}% of their group average.")
    st.stop()
st.dataframe(low.rename(columns={
    "yield_qtl": "yield (qtl/acre)", "peer_avg_yield": "group avg (qtl/acre)", "pct_of_avg": "% of avg",
    "rainfall_mm": "rainfall (mm)", "fertilizer_kg": "fertilizer (kg/acre)", "peer_count": "farms in group"}))

# ---------------- 4. advisory ----------------
st.header("4. Advisory for a selected farm")
labels = {r.farm_id: f"{r.farm_id} - {r.crop}, {r.district} ({r.pct_of_avg:.0f}% of average)"
          for r in low.itertuples()}
farm_id = st.selectbox("Select a low-yield farm", list(labels), format_func=labels.get)
row = data.loc[data["farm_id"] == farm_id].iloc[0]
facts = an.farm_facts(row, basis, threshold)
with st.expander("Facts sent to the AI (computed with pandas - nothing else is sent)"):
    st.json(facts)

if st.button("Generate advisory", type="primary", disabled=not llm.get_api_key()):
    try:
        client = llm.make_client()
        with st.spinner("Writing the English advisory..."):
            en = llm.generate_advisory(facts, client=client, prompt_version=prompt_version)
        with st.spinner(f"Translating into {language}..."):
            tr, tr_warn = llm.translate(en, language, client=client)
        st.session_state["result"] = dict(farm_id=farm_id, language=language, en=en, tr=tr, warn=tr_warn)
    except llm.AdvisoryError as e:
        st.session_state.pop("result", None)
        st.error(str(e))
    except Exception:
        st.session_state.pop("result", None)
        st.error("Something unexpected went wrong while generating the advisory. Please try again.")

res = st.session_state.get("result")
if res:
    st.subheader(f"Advisory for farm {res['farm_id']}")
    for w in res["warn"]:
        st.warning(w)
    col_en, col_tr = st.columns(2)
    with col_en:
        st.markdown("#### English")
        st.write(res["en"]["advisory"])
        st.markdown("**Questions to ask the farmer**")
        for q in res["en"]["questions"]:
            st.markdown(f"- {q}")
    with col_tr:
        st.markdown(f"#### {res['language']}")
        st.write(res["tr"]["advisory"])
        st.markdown("**Questions to ask the farmer**")
        for q in res["tr"]["questions"]:
            st.markdown(f"- {q}")
    st.caption("AI-generated and machine-translated. A local agriculture expert must confirm any action, and a "
               "native speaker should review the translation before it is used with farmers.")
    text = (f"Farm {res['farm_id']}\n\nENGLISH\n{res['en']['advisory']}\n\n"
            + "\n".join(f"- {q}" for q in res["en"]["questions"])
            + f"\n\n{res['language'].upper()}\n{res['tr']['advisory']}\n\n"
            + "\n".join(f"- {q}" for q in res["tr"]["questions"]))
    st.download_button("Download advisory (.txt)", text, file_name=f"advisory_{res['farm_id']}.txt")
