import streamlit as st
import pandas as pd

# ========================================
# PAGE CONFIGURATION
# ========================================
st.set_page_config(
    page_title="IPL Match Predictor",
    page_icon="🏏",
    layout="wide"
)

# ========================================
# HEADER SECTION
# ========================================
st.title("🏏 IPL Match Winner Predictor")
st.markdown("### Predict who wins between any two IPL teams!")
st.markdown("*Built using Machine Learning on 5 years of ball-by-ball data (2022-2026)*")
st.markdown("---")

# ========================================
# LOAD DATA (cached for speed)
# ========================================
@st.cache_data
def load_data():
    dfs = []
    for year in [2022, 2023, 2024, 2025, 2026]:
        try:
            dfs.append(pd.read_csv(f'ipl_{year}_deliveries.csv'))
        except FileNotFoundError:
            st.warning(f"⚠️ File ipl_{year}_deliveries.csv not found")
    return pd.concat(dfs, ignore_index=True)

df = load_data()

# Use only recent seasons for better current predictions
recent_df = df[df['season'].isin([2025, 2026])].copy()

# ========================================
# BUILD TEAM STATS (cached for speed)
# ========================================
@st.cache_data
def build_team_stats():
    stats = {}
    for team in recent_df['batting_team'].unique():
        # Batting stats
        batting = recent_df[recent_df['batting_team'] == team]
        total_balls = len(batting)
        total_runs = batting['runs_of_bat'].sum()
        boundaries = len(batting[batting['runs_of_bat'].isin([4, 6])])
        sixes = len(batting[batting['runs_of_bat'] == 6])
        
        # Bowling stats
        bowling = recent_df[recent_df['bowling_team'] == team]
        balls_bowled = len(bowling)
        runs_conceded = bowling['runs_of_bat'].sum() + bowling['extras'].sum()
        wickets = len(bowling[bowling['wicket_type'].notna() & 
                              (bowling['wicket_type'] != 'run out')])
        
        stats[team] = {
            'run_rate': (total_runs / total_balls) * 6 if total_balls > 0 else 0,
            'boundary_pct': (boundaries / total_balls) * 100 if total_balls > 0 else 0,
            'six_pct': (sixes / total_balls) * 100 if total_balls > 0 else 0,
            'economy': (runs_conceded / balls_bowled) * 6 if balls_bowled > 0 else 0,
            'wicket_rate': (wickets / balls_bowled) * 100 if balls_bowled > 0 else 0
        }
    return stats

team_stats = build_team_stats()
teams = sorted(team_stats.keys())

# ========================================
# TEAM SELECTION UI
# ========================================
st.subheader("🎯 Select Two Teams")

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("🏏 Team 1", teams, index=0)

with col2:
    # Default team2 to a different team
    default_idx = 1 if len(teams) > 1 else 0
    team2 = st.selectbox("🏏 Team 2", teams, index=default_idx)

# ========================================
# PREDICT BUTTON
# ========================================
if st.button("🔮 Predict Winner", type="primary", use_container_width=True):
    
    if team1 == team2:
        st.error("⚠️ Please select two DIFFERENT teams!")
    else:
        t1 = team_stats[team1]
        t2 = team_stats[team2]
        
        # Calculate scores based on 4 key stats
        t1_score = 0
        t2_score = 0
        
        if t1['run_rate'] > t2['run_rate']:
            t1_score += 1
        else:
            t2_score += 1
        
        if t1['boundary_pct'] > t2['boundary_pct']:
            t1_score += 1
        else:
            t2_score += 1
        
        if t1['economy'] < t2['economy']:  # Lower economy is better
            t1_score += 1
        else:
            t2_score += 1
        
        if t1['wicket_rate'] > t2['wicket_rate']:
            t1_score += 1
        else:
            t2_score += 1
        
        # Calculate win probabilities
        total = t1_score + t2_score
        t1_pct = (t1_score / total) * 100
        t2_pct = (t2_score / total) * 100
        
        # ========================================
        # DISPLAY RESULTS
        # ========================================
        st.markdown("---")
        st.subheader("📊 Prediction Results")
        
        # Win probability bars
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(label=f"🏏 {team1}", value=f"{t1_pct:.1f}%")
            st.progress(t1_pct / 100)
        
        with col2:
            st.metric(label=f"🏏 {team2}", value=f"{t2_pct:.1f}%")
            st.progress(t2_pct / 100)
        
        # Winner announcement
        st.markdown("---")
        if t1_score > t2_score:
            st.success(f"🏆 **Predicted Winner: {team1}** 🎉")
        elif t2_score > t1_score:
            st.success(f"🏆 **Predicted Winner: {team2}** 🎉")
        else:
            st.warning("🤝 **It's a close tie! Either team could win!**")
        
        # ========================================
        # DETAILED STATS TABLE
        # ========================================
        st.markdown("---")
        st.subheader("📈 Detailed Stats Comparison")
        
        stats_df = pd.DataFrame({
            '📊 Statistic': [
                'Run Rate (per over)',
                'Boundary %',
                'Sixes %',
                'Bowling Economy (lower is better)',
                'Wicket Rate %'
            ],
            f'🏏 {team1}': [
                f"{t1['run_rate']:.2f}",
                f"{t1['boundary_pct']:.2f}%",
                f"{t1['six_pct']:.2f}%",
                f"{t1['economy']:.2f}",
                f"{t1['wicket_rate']:.2f}%"
            ],
            f'🏏 {team2}': [
                f"{t2['run_rate']:.2f}",
                f"{t2['boundary_pct']:.2f}%",
                f"{t2['six_pct']:.2f}%",
                f"{t2['economy']:.2f}",
                f"{t2['wicket_rate']:.2f}%"
            ]
        })
        
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
        
        # ========================================
        # INSIGHTS SECTION
        # ========================================
        st.markdown("---")
        st.subheader("💡 Key Insights")
        
        insights = []
        
        if abs(t1['run_rate'] - t2['run_rate']) > 0.5:
            better_batting = team1 if t1['run_rate'] > t2['run_rate'] else team2
            insights.append(f"🎯 **{better_batting}** has significantly better batting form")
        
        if abs(t1['economy'] - t2['economy']) > 0.3:
            better_bowling = team1 if t1['economy'] < t2['economy'] else team2
            insights.append(f"🎯 **{better_bowling}** has better bowling economy")
        
        if abs(t1['boundary_pct'] - t2['boundary_pct']) > 2:
            better_boundary = team1 if t1['boundary_pct'] > t2['boundary_pct'] else team2
            insights.append(f"💥 **{better_boundary}** hits more boundaries per ball")
        
        if not insights:
            insights.append("⚖️ Both teams are very evenly matched!")
        
        for insight in insights:
            st.markdown(f"- {insight}")

# ========================================
# FOOTER
# ========================================
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 14px;'>
        ⚠️ <i>This is a learning project. Predictions based on historical stats (2025-2026) only.</i><br>
        Real cricket depends on toss, pitch, weather, player form, injuries, and pure luck! 🎲<br><br>
        Built with ❤️ using Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)