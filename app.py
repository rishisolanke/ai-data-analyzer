import streamlit as st
import pandas as pd
import anthropic
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NEURAL·ANALYST",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Exo+2:wght@300;400;600&display=swap');

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #020510 !important;
    color: #c8d8f0 !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 50% at 50% -10%, rgba(0,255,200,0.07) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 80% 80%, rgba(0,120,255,0.06) 0%, transparent 60%),
        repeating-linear-gradient(0deg, transparent, transparent 39px, rgba(0,255,180,0.03) 40px),
        repeating-linear-gradient(90deg, transparent, transparent 39px, rgba(0,255,180,0.03) 40px),
        #020510 !important;
}

[data-testid="stHeader"] { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }
.block-container { padding: 2rem 3rem !important; max-width: 1400px !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #020510; }
::-webkit-scrollbar-thumb { background: #00ffc8; border-radius: 2px; }

/* ── HERO HEADER ── */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.hero-eyebrow {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.4em;
    color: #00ffc8;
    text-transform: uppercase;
    margin-bottom: 1rem;
    animation: fadeSlideDown 0.8s ease both;
}
.hero-title {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(2.5rem, 6vw, 5rem);
    font-weight: 900;
    letter-spacing: 0.08em;
    line-height: 1;
    background: linear-gradient(135deg, #00ffc8 0%, #00aaff 50%, #bf00ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: fadeSlideDown 0.8s 0.1s ease both;
    filter: drop-shadow(0 0 40px rgba(0,255,200,0.3));
}
.hero-sub {
    font-family: 'Exo 2', sans-serif;
    font-size: 0.95rem;
    font-weight: 300;
    color: rgba(200,216,240,0.5);
    letter-spacing: 0.15em;
    margin-top: 0.8rem;
    animation: fadeSlideDown 0.8s 0.2s ease both;
}
.hero-line {
    width: 200px;
    height: 1px;
    background: linear-gradient(90deg, transparent, #00ffc8, transparent);
    margin: 1.5rem auto 0;
    animation: expandLine 1s 0.4s ease both;
}

/* ── GLOWING DIVIDER ── */
.glow-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent 0%, rgba(0,255,200,0.4) 30%, rgba(0,170,255,0.4) 70%, transparent 100%);
    margin: 1.5rem 0;
    position: relative;
}
.glow-divider::after {
    content: '';
    position: absolute;
    top: -2px; left: 30%;
    width: 40%; height: 5px;
    background: linear-gradient(90deg, transparent, rgba(0,255,200,0.2), transparent);
    filter: blur(4px);
}

/* ── UPLOAD ZONE ── */
.upload-wrapper {
    border: 1px solid rgba(0,255,200,0.2);
    border-radius: 4px;
    padding: 2rem;
    background: rgba(0,255,200,0.02);
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp 0.8s 0.3s ease both;
}
.upload-wrapper::before {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 100%; height: 1px;
    background: linear-gradient(90deg, transparent, #00ffc8, transparent);
    animation: scanline 3s linear infinite;
}
.upload-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.3em;
    color: #00ffc8;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

/* ── SECTION HEADERS ── */
.section-header {
    font-family: 'Orbitron', sans-serif;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.25em;
    color: #00ffc8;
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin: 2rem 0 1rem;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(0,255,200,0.3), transparent);
}

/* ── STAT CARDS ── */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 1rem;
    margin: 1rem 0;
}
.stat-card {
    background: rgba(0,255,200,0.03);
    border: 1px solid rgba(0,255,200,0.15);
    border-radius: 4px;
    padding: 1rem 1.2rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.3s, background 0.3s;
}
.stat-card:hover {
    border-color: rgba(0,255,200,0.5);
    background: rgba(0,255,200,0.06);
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, #00ffc8, #00aaff);
}
.stat-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.2em;
    color: rgba(200,216,240,0.4);
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.stat-value {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #00ffc8;
}
.stat-unit {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: rgba(0,255,200,0.5);
    margin-left: 0.3rem;
}

/* ── AI OUTPUT BOX ── */
.ai-output {
    background: rgba(0,10,20,0.8);
    border: 1px solid rgba(0,255,200,0.25);
    border-radius: 4px;
    padding: 1.8rem 2rem;
    font-family: 'Exo 2', sans-serif;
    font-size: 0.95rem;
    line-height: 1.8;
    color: #c8d8f0;
    position: relative;
    overflow: hidden;
}
.ai-output::before {
    content: 'AI · NEURAL OUTPUT';
    position: absolute;
    top: 0.6rem; right: 1rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.55rem;
    letter-spacing: 0.2em;
    color: rgba(0,255,200,0.3);
}
.ai-output::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, #00ffc8, #00aaff, #bf00ff);
}

/* ── STREAMLIT OVERRIDES ── */
[data-testid="stFileUploader"] {
    background: rgba(0,255,200,0.02) !important;
    border: 1px dashed rgba(0,255,200,0.25) !important;
    border-radius: 4px !important;
    padding: 1rem !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(0,255,200,0.6) !important;
    background: rgba(0,255,200,0.04) !important;
}
[data-testid="stFileUploader"] label {
    font-family: 'Share Tech Mono', monospace !important;
    color: rgba(200,216,240,0.6) !important;
    font-size: 0.8rem !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(0,255,200,0.15) !important;
    border-radius: 4px !important;
}
[data-testid="stDataFrame"] * {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.75rem !important;
}

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: rgba(0,20,40,0.8) !important;
    border: 1px solid rgba(0,255,200,0.2) !important;
    border-radius: 4px !important;
    color: #c8d8f0 !important;
    font-family: 'Share Tech Mono', monospace !important;
}
[data-testid="stSelectbox"] label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.7rem !important;
    letter-spacing: 0.15em !important;
    color: rgba(0,255,200,0.6) !important;
    text-transform: uppercase !important;
}

/* Button */
[data-testid="stButton"] > button {
    background: transparent !important;
    border: 1px solid #00ffc8 !important;
    color: #00ffc8 !important;
    font-family: 'Orbitron', sans-serif !important;
    font-size: 0.7rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    padding: 0.75rem 2.5rem !important;
    border-radius: 2px !important;
    transition: all 0.3s !important;
    position: relative !important;
    overflow: hidden !important;
}
[data-testid="stButton"] > button:hover {
    background: rgba(0,255,200,0.1) !important;
    box-shadow: 0 0 30px rgba(0,255,200,0.3), inset 0 0 30px rgba(0,255,200,0.05) !important;
    transform: translateY(-1px) !important;
}

/* Spinner */
[data-testid="stSpinner"] {
    font-family: 'Share Tech Mono', monospace !important;
    color: #00ffc8 !important;
}

/* Subheader */
h2, h3, [data-testid="stSubheader"] {
    font-family: 'Orbitron', sans-serif !important;
    color: #c8d8f0 !important;
    letter-spacing: 0.1em !important;
}

/* ── ANIMATIONS ── */
@keyframes fadeSlideDown {
    from { opacity: 0; transform: translateY(-20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes expandLine {
    from { width: 0; opacity: 0; }
    to   { width: 200px; opacity: 1; }
}
@keyframes scanline {
    from { left: -100%; }
    to   { left: 200%; }
}
@keyframes pulse-glow {
    0%, 100% { opacity: 0.4; }
    50%       { opacity: 1; }
}
@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0; }
}

/* ── CORNER DECORATIONS ── */
.corner-deco {
    position: fixed;
    width: 60px; height: 60px;
    pointer-events: none;
    z-index: 9999;
    opacity: 0.4;
}
.corner-deco.tl { top: 1rem; left: 1rem; border-top: 1px solid #00ffc8; border-left: 1px solid #00ffc8; }
.corner-deco.tr { top: 1rem; right: 1rem; border-top: 1px solid #00ffc8; border-right: 1px solid #00ffc8; }
.corner-deco.bl { bottom: 1rem; left: 1rem; border-bottom: 1px solid #00ffc8; border-left: 1px solid #00ffc8; }
.corner-deco.br { bottom: 1rem; right: 1rem; border-bottom: 1px solid #00ffc8; border-right: 1px solid #00ffc8; }

.status-bar {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.15em;
    color: rgba(0,255,200,0.3);
    text-align: center;
    padding: 0.5rem 0 2rem;
}
.status-bar span {
    color: #00ffc8;
    animation: pulse-glow 2s ease-in-out infinite;
}
</style>

<!-- Corner decorations -->
<div class="corner-deco tl"></div>
<div class="corner-deco tr"></div>
<div class="corner-deco bl"></div>
<div class="corner-deco br"></div>

<!-- HERO -->
<div class="hero">
    <div class="hero-eyebrow">⬡ SYSTEM ONLINE · AI-POWERED ANALYTICS ENGINE · v2.0</div>
    <div class="hero-title">NEURAL·ANALYST</div>
    <div class="hero-sub">UPLOAD · PROCESS · VISUALIZE · UNDERSTAND</div>
    <div class="hero-line"></div>
</div>
<div class="status-bar">AWAITING DATA INPUT · STATUS: <span>READY</span> · CORE: CLAUDE AI · GRID: NOMINAL</div>
""", unsafe_allow_html=True)

# ── UPLOAD ────────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">⬡ DATA INPUT</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("DROP CSV FILE TO INITIALIZE ANALYSIS", type="csv", label_visibility="visible")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()

    # ── STAT CARDS ──
    st.markdown('<div class="section-header">⬡ DATASET METRICS</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    metrics = [
        ("ROWS", f"{df.shape[0]:,}", "rec"),
        ("COLUMNS", str(df.shape[1]), "col"),
        ("NUMERIC", str(len(numeric_cols)), "fld"),
        ("NULL CELLS", str(df.isnull().sum().sum()), "err"),
    ]
    for col_ui, (label, val, unit) in zip(cols, metrics):
        col_ui.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{val}<span class="stat-unit">{unit}</span></div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # ── DATA TABLE ──
    st.markdown('<div class="section-header">⬡ RAW DATA MATRIX</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=280)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # ── VISUALIZATIONS ──
    st.markdown('<div class="section-header">⬡ VISUAL ANALYTICS</div>', unsafe_allow_html=True)

    if len(numeric_cols) == 0:
        st.markdown('<p style="font-family:\'Share Tech Mono\',monospace;color:rgba(200,216,240,0.4);font-size:0.8rem;">NO NUMERIC COLUMNS DETECTED</p>', unsafe_allow_html=True)
    else:
        c1, c2 = st.columns([1, 3])
        with c1:
            chart_type = st.selectbox("CHART TYPE", ["Bar Chart", "Line Chart", "Histogram", "Scatter Plot"])

        with c2:
            # Matplotlib cyberpunk style
            plt.rcParams.update({
                'figure.facecolor': '#020510',
                'axes.facecolor': '#050d1a',
                'axes.edgecolor': '#0a2040',
                'axes.labelcolor': '#00ffc8',
                'axes.titlecolor': '#00ffc8',
                'xtick.color': '#6888aa',
                'ytick.color': '#6888aa',
                'text.color': '#c8d8f0',
                'grid.color': '#0a2040',
                'grid.linestyle': '--',
                'grid.linewidth': 0.5,
                'font.family': 'monospace',
            })

            if chart_type in ["Bar Chart", "Line Chart", "Histogram"]:
                col_sel = st.selectbox("COLUMN", numeric_cols)
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.grid(True, alpha=0.3)

                if chart_type == "Bar Chart":
                    vals = df[col_sel].value_counts().head(20)
                    bars = ax.bar(range(len(vals)), vals.values,
                                  color='#00ffc8', alpha=0.7, width=0.6)
                    # Neon glow effect
                    ax.bar(range(len(vals)), vals.values,
                           color='none', edgecolor='#00ffc8', linewidth=1.5, width=0.6)
                    ax.set_xticks(range(len(vals)))
                    ax.set_xticklabels([str(x)[:10] for x in vals.index], rotation=45, ha='right', fontsize=7)

                elif chart_type == "Line Chart":
                    x = range(len(df[col_sel]))
                    ax.plot(x, df[col_sel], color='#00ffc8', linewidth=1.5, alpha=0.9)
                    ax.fill_between(x, df[col_sel], alpha=0.1, color='#00ffc8')
                    # Glow
                    ax.plot(x, df[col_sel], color='#00ffc8', linewidth=6, alpha=0.15)

                elif chart_type == "Histogram":
                    n, bins, patches = ax.hist(df[col_sel].dropna(), bins=25,
                                               color='#00aaff', alpha=0.7, edgecolor='#00ffc8', linewidth=0.5)
                    for patch in patches:
                        patch.set_facecolor(plt.cm.cool(patch.get_x() / bins[-1]))

                ax.set_title(f"[ {col_sel.upper()} ]", fontsize=9, pad=12)
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_color('#0a2040')
                ax.spines['bottom'].set_color('#0a2040')
                fig.tight_layout()
                st.pyplot(fig)
                plt.close()

            elif chart_type == "Scatter Plot":
                if len(numeric_cols) < 2:
                    st.warning("Need at least 2 numeric columns.")
                else:
                    cc1, cc2 = st.columns(2)
                    x_col = cc1.selectbox("X AXIS", numeric_cols, key="x")
                    y_col = cc2.selectbox("Y AXIS", numeric_cols, index=min(1, len(numeric_cols)-1), key="y")
                    fig, ax = plt.subplots(figsize=(9, 4))
                    ax.grid(True, alpha=0.3)
                    scatter = ax.scatter(df[x_col], df[y_col],
                                         c=np.arange(len(df)), cmap='cool',
                                         alpha=0.7, s=20, edgecolors='none')
                    # Glow
                    ax.scatter(df[x_col], df[y_col],
                               c='#00ffc8', alpha=0.05, s=80, edgecolors='none')
                    ax.set_xlabel(x_col.upper(), fontsize=8)
                    ax.set_ylabel(y_col.upper(), fontsize=8)
                    ax.set_title(f"[ {x_col.upper()} × {y_col.upper()} ]", fontsize=9, pad=12)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_color('#0a2040')
                    ax.spines['bottom'].set_color('#0a2040')
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close()

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

    # ── AI ANALYSIS ──
    st.markdown('<div class="section-header">⬡ AI NEURAL ANALYSIS</div>', unsafe_allow_html=True)

    if st.button("⬡ INITIALIZE AI ANALYSIS"):
        with st.spinner("NEURAL NETWORK PROCESSING · ANALYZING PATTERNS · GENERATING INSIGHTS..."):
            summary = f"""
            Dataset: {df.shape[0]} rows × {df.shape[1]} columns
            Columns: {list(df.columns)}
            Sample: {df.head(3).to_string()}
            Stats: {df.describe().to_string()}
            """
            client = anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
            message = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                messages=[{
                    "role": "user",
                    "content": f"Analyze this dataset and give me 5 interesting insights in plain English. Be specific about numbers and trends:\n\n{summary}"
                }]
            )
            result = message.content[0].text
            st.markdown(f'<div class="ai-output">{result}</div>', unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center; padding: 4rem 2rem; border: 1px dashed rgba(0,255,200,0.1); border-radius:4px; margin-top:1rem;">
        <div style="font-family:'Orbitron',sans-serif; font-size:3rem; color:rgba(0,255,200,0.15); margin-bottom:1rem;">⬡</div>
        <div style="font-family:'Share Tech Mono',monospace; font-size:0.75rem; letter-spacing:0.3em; color:rgba(0,255,200,0.25); text-transform:uppercase;">
            NO DATA LOADED · UPLOAD A CSV FILE TO BEGIN ANALYSIS
        </div>
    </div>
    """, unsafe_allow_html=True)