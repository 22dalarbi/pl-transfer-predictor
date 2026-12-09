import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Premier League Valuation Index | 2025–26",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Editorial styling: hide default Streamlit chrome, tighten spacing, style KPI cards
st.markdown(
    """
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        [data-testid="stMain"] .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }
        h1, h2, h3 {
            letter-spacing: -0.02em;
            font-weight: 700;
        }
        .subtitle {
            color: #94A3B8;
            font-size: 0.95rem;
            margin-top: -0.6rem;
            margin-bottom: 1.75rem;
        }
        div[data-testid="stMetric"] {
            background-color: #131926;
            border: 1px solid #1E293B;
            padding: 1rem 1.15rem;
            border-radius: 8px;
        }
        div[data-testid="stMetric"] label {
            color: #94A3B8;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .player-banner {
            background-color: #131926;
            border: 1px solid #1E293B;
            border-left: 4px solid #10B981;
            border-radius: 8px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .player-banner h3 {
            margin: 0 0 0.25rem 0;
            font-size: 1.4rem;
        }
        .player-meta {
            color: #94A3B8;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
  df = pd.read_csv("data/predictions.csv")
  df["actual_m"] = (df["market_value_in_eur"] / 1e6).round(2)
  df["predicted_m"] = (df["predicted_value_eur"] / 1e6).round(2)
  df["diff_m"] = (df["value_diff_eur"] / 1e6).round(2)
  df["club"] = df["current_club_name"].fillna(df.get("team_name", "Unknown"))
  return df


@st.cache_resource
def load_model():
  return joblib.load("models/transfer_model.pkl")


df = load_data()
model = load_model()

# Header
st.title("Premier League Transfer Valuation Index")
st.markdown(
    '<p class="subtitle">2025–26 Season Performance Model · Log-Linear'
    " Regression Benchmark (MAE €12.93M | n = 372 players)</p>",
    unsafe_allow_html=True,
)

# Top-level summary strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Players Evaluated", f"{len(df)}")
k2.metric("Median Market Value", f"€{df['actual_m'].median():.1f}M")
biggest_under = df.sort_values("diff_m", ascending=False).iloc[0]
k3.metric(
    "Top Undervalued",
    biggest_under["player_name"],
    f"+€{biggest_under['diff_m']:.1f}M vs market",
)
biggest_over = df.sort_values("diff_m", ascending=True).iloc[0]
k4.metric(
    "Top Overvalued",
    biggest_over["player_name"],
    f"€{biggest_over['diff_m']:.1f}M vs market",
    delta_color="inverse",
)

st.markdown("---")

tab_search, tab_market, tab_sim = st.tabs(
    ["Player Lookup", "Market Overview", "Valuation Simulator"]
)

# ---------------------------------------------------------
# TAB 1: PLAYER SEARCH & SCOUTING PROFILE
# ---------------------------------------------------------
with tab_search:
  f1, f2, f3 = st.columns([2, 1, 1])
  with f1:
    search_query = st.text_input(
        "Search player by name",
        placeholder="e.g., Bukayo Saka, Declan Rice, Cole Palmer...",
    )
  with f2:
    clubs = ["All Clubs"] + sorted(df["club"].dropna().unique().tolist())
    selected_club = st.selectbox("Filter by club", clubs)
  with f3:
    positions = ["All Positions", "Attack", "Midfield", "Defender", "Goalkeeper"]
    selected_pos = st.selectbox("Filter by position", positions)

  filtered = df.copy()
  if selected_club != "All Clubs":
    filtered = filtered[filtered["club"] == selected_club]
  if selected_pos != "All Positions":
    filtered = filtered[filtered["position_full"] == selected_pos]
  if search_query.strip():
    filtered = filtered[
        filtered["player_name"].str.contains(
            search_query.strip(), case=False, na=False
        )
    ]

  if filtered.empty:
    st.info("No players matched your search filters.")
  else:
    player_options = filtered.sort_values("actual_m", ascending=False)[
        "player_name"
    ].tolist()
    chosen_name = st.selectbox(
        f"Select player profile ({len(player_options)} matches)",
        player_options,
    )
    p = filtered[filtered["player_name"] == chosen_name].iloc[0]

    # Player Header Card
    st.markdown(
        f"""
        <div class="player-banner">
            <h3>{p['player_name']}</h3>
            <div class="player-meta">{p['club']} &nbsp;·&nbsp; {p['position_full']} &nbsp;·&nbsp; Age {p['age']:.1f} &nbsp;·&nbsp; {int(p['minutesPlayed']):,} mins played</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Actual Market Value", f"€{p['actual_m']:.2f}M")
    m2.metric(
        "Model Predicted Value",
        f"€{p['predicted_m']:.2f}M",
        f"{p['diff_m']:+.2f}M delta",
    )
    m3.metric(
        "Goals / Assists",
        f"{int(p['goals'])}G / {int(p['assists'])}A",
        f"{p['goal_contributions_per_90']:.2f} G+A / 90",
    )
    pos_peers = df[df["position_full"] == p["position_full"]]
    pct_rank = (pos_peers["predicted_m"] <= p["predicted_m"]).mean() * 100
    m4.metric(
        f"{p['position_full']} Value Percentile",
        f"{pct_rank:.0f}th",
        f"out of {len(pos_peers)} peers",
    )

    # Peer Comparison Bar Chart (Positional Cohort)
    st.markdown("#### Positional Peer Comparison")
    cohort = (
        pos_peers.assign(
            highlight=lambda d: np.where(
                d["player_name"] == chosen_name, "Selected Player", "Peers"
            )
        )
        .sort_values("actual_m", ascending=False)
        .head(20)
    )
    if chosen_name not in cohort["player_name"].values:
      cohort = pd.concat([
          cohort.iloc[:19],
          pos_peers[pos_peers["player_name"] == chosen_name].assign(
              highlight="Selected Player"
          ),
      ])

    fig_peer = px.bar(
        cohort.sort_values("predicted_m", ascending=True),
        x="predicted_m",
        y="player_name",
        orientation="h",
        color="highlight",
        color_discrete_map={
            "Selected Player": "#10B981",
            "Peers": "#334155",
        },
        labels={
            "predicted_m": "Model Predicted Value (€M)",
            "player_name": "",
        },
    )
    fig_peer.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=460,
        margin=dict(l=10, r=20, t=10, b=30),
    )
    st.plotly_chart(fig_peer, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: MARKET OVERVIEW
# ---------------------------------------------------------
with tab_market:
  st.subheader("Market Value vs. Performance-Predicted Value")
  st.caption(
      "Players above the dashed parity line outperform their current market"
      " valuation based on age, minutes, and per-90 output."
  )

  pos_filter = st.multiselect(
      "Positions",
      ["Attack", "Midfield", "Defender", "Goalkeeper"],
      default=["Attack", "Midfield", "Defender", "Goalkeeper"],
  )
  plot_df = df[df["position_full"].isin(pos_filter)]

  palette = {
      "Attack": "#10B981",
      "Midfield": "#38BDF8",
      "Defender": "#F59E0B",
      "Goalkeeper": "#A78BFA",
  }

  fig = px.scatter(
      plot_df,
      x="actual_m",
      y="predicted_m",
      hover_name="player_name",
      hover_data={
          "club": True,
          "age": ":.1f",
          "goals": True,
          "assists": True,
          "actual_m": ":.2f",
          "predicted_m": ":.2f",
          "position_full": False,
      },
      color="position_full",
      color_discrete_map=palette,
      labels={
          "actual_m": "Actual Market Value (€M)",
          "predicted_m": "Predicted Value (€M)",
          "position_full": "Position",
      },
  )
  max_val = max(plot_df["actual_m"].max(), plot_df["predicted_m"].max()) * 1.05
  fig.add_shape(
      type="line",
      x0=0,
      y0=0,
      x1=max_val,
      y1=max_val,
      line=dict(dash="dash", color="#475569", width=1.5),
  )
  fig.update_traces(marker=dict(size=8, opacity=0.85))
  fig.update_layout(
      template="plotly_dark",
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="#131926",
      height=500,
      margin=dict(l=10, r=10, t=20, b=20),
      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
  )
  st.plotly_chart(fig, use_container_width=True)

  table_cols = [
      "player_name",
      "club",
      "position_full",
      "age",
      "actual_m",
      "predicted_m",
      "diff_m",
  ]
  col_config = {
      "player_name": "Player",
      "club": "Club",
      "position_full": "Pos",
      "age": st.column_config.NumberColumn("Age", format="%.1f"),
      "actual_m": st.column_config.NumberColumn("Actual (€M)", format="€%.2fM"),
      "predicted_m": st.column_config.NumberColumn(
          "Predicted (€M)", format="€%.2fM"
      ),
      "diff_m": st.column_config.NumberColumn("Delta (€M)", format="%+.2fM"),
  }

  col1, col2 = st.columns(2)
  with col1:
    st.markdown("#### Most Undervalued (Model > Market)")
    st.dataframe(
        plot_df.sort_values("diff_m", ascending=False)[table_cols].head(10),
        column_config=col_config,
        use_container_width=True,
        hide_index=True,
    )
  with col2:
    st.markdown("#### Most Overvalued (Market > Model)")
    st.dataframe(
        plot_df.sort_values("diff_m", ascending=True)[table_cols].head(10),
        column_config=col_config,
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------
# TAB 3: VALUATION SIMULATOR
# ---------------------------------------------------------
with tab_sim:
  st.subheader("Custom Player Valuation Simulator")
  st.caption(
      "Adjust age, playing time, and attacking output to estimate market"
      " valuation."
  )

  c1, c2, c3 = st.columns(3)
  age = c1.slider("Age", 17, 38, 23)
  minutes = c2.slider("Minutes Played", 300, 3000, 2100, step=90)
  position = c3.selectbox(
      "Position", ["Attack", "Midfield", "Defender", "Goalkeeper"]
  )

  g_col, a_col = st.columns(2)
  goals = g_col.slider("Season Goals", 0, 35, 10)
  assists = a_col.slider("Season Assists", 0, 25, 6)

  g90 = (goals / minutes) * 90
  a90 = (assists / minutes) * 90
  input_row = pd.DataFrame([{
      "age": age,
      "age_squared": age**2,
      "minutesPlayed": minutes,
      "goals_per_90": g90,
      "assists_per_90": a90,
      "goal_contributions_per_90": g90 + a90,
      "pos_Attack": 1 if position == "Attack" else 0,
      "pos_Midfield": 1 if position == "Midfield" else 0,
      "pos_Defender": 1 if position == "Defender" else 0,
  }])

  pred_eur = np.expm1(model.predict(input_row)[0])

  st.markdown("---")
  r1, r2, r3 = st.columns(3)
  r1.metric("Estimated Market Value", f"€{pred_eur / 1e6:.2f}M")
  r2.metric("Goals / 90", f"{g90:.2f}")
  r3.metric("Goal Contributions / 90", f"{g90 + a90:.2f}")