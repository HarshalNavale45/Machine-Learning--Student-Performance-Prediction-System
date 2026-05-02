import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
import time
import os

# Set Page Config
st.set_page_config(page_title="Student Performance AI", page_icon="🎓", layout="wide")

# Custom CSS for Premium UI with Better Visibility and Colorful Background
st.markdown("""
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Colorful but readable background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #312e81 50%, #0f172a 100%);
        background-size: 200% 200%;
        animation: gradientAnimation 15s ease infinite;
    }

    @keyframes gradientAnimation {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Highly Visible Glassmorphism Container */
    .glass-card {
        background: rgba(15, 23, 42, 0.85); /* Darker for better text contrast */
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        animation: fadeIn 0.8s ease-out forwards;
    }
    
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 40px rgba(99, 102, 241, 0.4);
    }

    /* Typography */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px;
    }
    p, span, div {
        color: #e2e8f0;
    }
    
    .main-title {
        background: linear-gradient(90deg, #38bdf8, #a78bfa, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem !important;
        text-align: center;
        padding-bottom: 10px;
        animation: slideDown 0.8s ease-out;
    }

    /* Tabs Styling Overrides */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #e2e8f0;
    }
    .stTabs [aria-selected="true"] {
        color: #38bdf8 !important;
        border-bottom: 2px solid #38bdf8 !important;
    }

    /* Keyframe Animations */
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    @keyframes slideDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Hiding Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Helper function to load data
@st.cache_data
def load_dataset():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'student_data.csv')
    try:
        df = pd.read_csv(data_path)
        return df
    except:
        return None

# Helper function to load models
@st.cache_resource
def load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'models', 'xgboost_model.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'scaler.pkl')
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except FileNotFoundError:
        return None, None

df = load_dataset()
model, scaler = load_models()

# App Header
st.markdown("<h1 class='main-title'>Student Performance Prediction System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#cbd5e1; font-size:1.2rem; margin-bottom: 30px;'>AI-powered analytics predicting academic outcomes based on behavioral and engagement metrics.</p>", unsafe_allow_html=True)

# Tabs setup
tab1, tab2, tab3 = st.tabs(["🚀 Predictive Analytics", "📊 Dataset Explorer (EDA)", "📝 Automated Study Plan"])

with tab1:
    # Existing Layout
    col1, col2 = st.columns([1, 2.5])
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### 📊 Student Data Input")
        
        study_hours = st.slider("Study Hours (Weekly)", 0.0, 40.0, 15.0, help="Hours spent studying outside of class")
        attendance = st.slider("Attendance Rate (%)", 50.0, 100.0, 85.0)
        prev_grades = st.slider("Previous Grades (Avg)", 0.0, 100.0, 75.0)
        participation = st.slider("Class Participation (%)", 0.0, 100.0, 50.0)
        sleep_hours = st.slider("Sleep Hours (Nightly)", 4.0, 10.0, 7.0)
        
        extra_curr = st.selectbox("Extracurricular Activities", ["No", "Yes"])
        extra_curr_val = 1 if extra_curr == "Yes" else 0
        
        parent_inv = st.selectbox("Parental Involvement", ["Low", "Medium", "High"], index=1)
        parent_map = {"Low": 0, "Medium": 1, "High": 2}
        parent_inv_val = parent_map[parent_inv]
        
        predict_btn = st.button("Predict Performance 🚀", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        if predict_btn and model is not None:
            with st.spinner("Analyzing metrics and running predictive model..."):
                time.sleep(1) # Simulated network latency for effect
                
                # Prepare Input
                input_data = pd.DataFrame([[
                    study_hours, attendance, prev_grades, participation, 
                    extra_curr_val, sleep_hours, parent_inv_val
                ]], columns=[
                    'Study_Hours_Per_Week', 'Attendance_Rate', 'Previous_Grades',
                    'Participation_Score', 'Extracurricular_Activities',
                    'Sleep_Hours_Per_Night', 'Parent_Involvement'
                ])
                
                # Predict
                input_scaled = scaler.transform(input_data)
                pred_score = model.predict(input_scaled)[0]
                pred_score = np.clip(pred_score, 0, 100)
                
                # Determine Category
                if pred_score >= 85:
                    category = "🌟 High Achiever"
                    color = "#22c55e" # Green
                    insight = "Excellent trajectory! Student is highly engaged and likely to excel."
                elif pred_score >= 65:
                    category = "📘 Average/Stable"
                    color = "#f59e0b" # Yellow
                    insight = "Good performance, but potential for improvement with more focused study or participation."
                else:
                    category = "⚠️ At Risk"
                    color = "#ef4444" # Red
                    insight = "Warning: Student shows markers of falling behind. Early intervention recommended."

                # Main Results Display
                st.markdown(f"""
                <div class='glass-card' style='text-align:center; border-top: 4px solid {color};'>
                    <h2 style='margin-bottom: 5px; color: white;'>Predicted Score: <span style='color:{color}; text-shadow: 0 0 10px {color};'>{pred_score:.1f}/100</span></h2>
                    <h3 style='margin-top: 0; color:#cbd5e1;'>Status: {category}</h3>
                    <p style='color:#f8fafc; font-size: 1.1rem; margin-top: 15px;'>{insight}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Visualizations Row
                v_col1, v_col2 = st.columns(2)
                
                with v_col1:
                    # Gauge Chart
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = pred_score,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Academic Performance Gauge", 'font': {'color': 'white'}},
                        gauge = {
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': color},
                            'bgcolor': "rgba(0,0,0,0)",
                            'borderwidth': 2,
                            'bordercolor': "gray",
                            'steps': [
                                {'range': [0, 64], 'color': 'rgba(239, 68, 68, 0.2)'},
                                {'range': [65, 84], 'color': 'rgba(245, 158, 11, 0.2)'},
                                {'range': [85, 100], 'color': 'rgba(34, 197, 94, 0.2)'}],
                        }
                    ))
                    fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=300, margin=dict(l=20, r=20, t=50, b=20))
                    st.plotly_chart(fig_gauge, use_container_width=True)
                    
                with v_col2:
                    # Radar Chart vs Ideal
                    categories = ['Study Hours', 'Attendance', 'Prev Grades', 'Participation', 'Sleep']
                    # Normalizing for radar chart (0-100 scale equivalent)
                    student_vals = [
                        (study_hours/40)*100, 
                        attendance, 
                        prev_grades, 
                        participation, 
                        (sleep_hours/10)*100
                    ]
                    ideal_vals = [80, 95, 90, 85, 80] # "Ideal" student profile mapped to 100 scale
                    
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=student_vals,
                        theta=categories,
                        fill='toself',
                        name='This Student',
                        line_color='#38bdf8'
                    ))
                    fig_radar.add_trace(go.Scatterpolar(
                        r=ideal_vals,
                        theta=categories,
                        fill='toself',
                        name='Ideal Profile',
                        line_color='rgba(34, 197, 94, 0.5)'
                    ))
                    fig_radar.update_layout(
                        polar=dict(
                            radialaxis=dict(visible=True, range=[0, 100], color='white'),
                            angularaxis=dict(color='white')
                        ),
                        showlegend=True,
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="white"),
                        height=300,
                        margin=dict(l=40, r=40, t=50, b=20),
                        title=dict(text="Profile Analysis", font=dict(color='white'))
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

                # Advanced Analytics Section
                st.markdown("<hr style='border-color: rgba(255,255,255,0.1); margin: 30px 0;'>", unsafe_allow_html=True)
                st.markdown("<h2 style='text-align:center;'>Advanced Analytics & Insights</h2>", unsafe_allow_html=True)
                
                v_col3, v_col4 = st.columns(2)
                
                with v_col3:
                    # Feature Importance
                    importances = model.feature_importances_
                    feat_names = ['Study Hours', 'Attendance', 'Prev Grades', 'Participation', 'Extracurricular', 'Sleep', 'Parent Inv']
                    
                    fig_feat = go.Figure(go.Bar(
                        x=importances,
                        y=feat_names,
                        orientation='h',
                        marker_color='#a78bfa'
                    ))
                    fig_feat.update_layout(
                        title=dict(text="Model Feature Importance", font=dict(color='white')),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="white"),
                        height=350,
                        margin=dict(l=20, r=20, t=50, b=20),
                        yaxis=dict(autorange="reversed")
                    )
                    st.plotly_chart(fig_feat, use_container_width=True)

                with v_col4:
                    # Simulated Peer Distribution
                    np.random.seed(42)
                    peer_scores = np.random.normal(loc=75, scale=12, size=1000)
                    peer_scores = np.clip(peer_scores, 0, 100)
                    
                    fig_dist = go.Figure()
                    fig_dist.add_trace(go.Histogram(
                        x=peer_scores,
                        histnorm='probability',
                        name='Peer Distribution',
                        marker_color='rgba(148, 163, 184, 0.4)'
                    ))
                    fig_dist.add_vline(x=pred_score, line_width=3, line_dash="dash", line_color=color, annotation_text="This Student", annotation_font_color=color)
                    fig_dist.update_layout(
                        title=dict(text="Peer Comparison", font=dict(color='white')),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="white"),
                        height=350,
                        margin=dict(l=20, r=20, t=50, b=20),
                        showlegend=False
                    )
                    st.plotly_chart(fig_dist, use_container_width=True)

                # Trajectory Section
                st.markdown("<div class='glass-card' style='margin-top: 30px;'>", unsafe_allow_html=True)
                st.markdown("<h3 style='margin-top:0;'>Academic Trajectory (Last 4 Semesters)</h3>", unsafe_allow_html=True)
                
                semesters = ['Sem 1', 'Sem 2', 'Sem 3', 'Sem 4', 'Current (Predicted)']
                trend_start = prev_grades - np.random.uniform(5, 15)
                trend_scores = [
                    trend_start,
                    trend_start + (prev_grades - trend_start)*0.33 + np.random.normal(0,2),
                    trend_start + (prev_grades - trend_start)*0.66 + np.random.normal(0,2),
                    prev_grades,
                    pred_score
                ]
                
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(
                    x=semesters,
                    y=trend_scores,
                    mode='lines+markers',
                    line=dict(color='#f472b6', width=4),
                    marker=dict(size=12, color=['#f472b6']*4 + [color], symbol=['circle']*4 + ['star']),
                    name='Performance Trend'
                ))
                fig_trend.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="white"),
                    height=300,
                    margin=dict(l=20, r=20, t=20, b=20),
                    yaxis=dict(range=[0, 100], gridcolor='rgba(255,255,255,0.1)')
                )
                st.plotly_chart(fig_trend, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)
        else:
            if model is None:
                st.error("Model not found. Please make sure to run the training script.")
            else:
                st.markdown("""
                <div class='glass-card' style='text-align:center; padding: 60px 20px;'>
                    <h2 style='color:#cbd5e1;'>Adjust the metrics on the left and click Predict to see the AI analysis.</h2>
                    <p style='color:#94a3b8; margin-top: 20px;'>The model uses a trained XGBoost algorithm evaluated on thousands of synthetic student records to determine correlations between study habits, attendance, and final academic outcomes.</p>
                </div>
                """, unsafe_allow_html=True)

with tab2:
    st.markdown("<h2 style='text-align:center; margin-bottom: 20px;'>Dataset Explorer (EDA)</h2>", unsafe_allow_html=True)
    if df is not None:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("### Raw Synthetic Data Preview")
        st.dataframe(df.head(100), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        col_eda1, col_eda2 = st.columns(2)
        with col_eda1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("### Correlation Matrix Heatmap")
            
            # Map Performance Category to numeric for correlation mapping
            df_numeric = df.copy()
            mapping = {'At Risk': 0, 'Average': 1, 'High Achiever': 2}
            if 'Performance_Category' in df_numeric.columns:
                df_numeric['Performance_Category'] = df_numeric['Performance_Category'].map(mapping)
                
            corr = df_numeric.corr()
            fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale='Purples')
            fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig_corr, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_eda2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("### Study Hours vs Final Score")
            fig_scatter = px.scatter(df.sample(500), x="Study_Hours_Per_Week", y="Final_Score", color="Performance_Category", 
                                     color_discrete_map={'High Achiever':'#22c55e', 'Average':'#f59e0b', 'At Risk':'#ef4444'})
            fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="white"))
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.error("Dataset not found. Please run the data generator script.")

with tab3:
    st.markdown("<h2 style='text-align:center; margin-bottom: 20px;'>AI-Generated Action Plan</h2>", unsafe_allow_html=True)
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    if 'pred_score' in locals():
        st.markdown(f"### Target Student Profile: <span style='color:{color}'>{category}</span>", unsafe_allow_html=True)
        
        st.markdown("#### Recommended Actions:")
        if attendance < 75:
            st.warning("📉 **Immediate Action Required:** Attendance is critically low. Set a goal to reach at least 85% attendance to avoid missing core syllabus content.")
        if study_hours < 10:
            st.info("⏱️ **Study Habit Revision:** Current study hours are below the recommended threshold. Try implementing the Pomodoro technique to gradually increase weekly study hours to 15+.")
        if participation < 40:
            st.info("🙋 **Engagement Goal:** Class participation is lagging. Commit to asking at least one question or making one comment per class.")
        if sleep_hours < 6:
            st.warning("💤 **Sleep Deprivation Warning:** Getting less than 6 hours of sleep severely impacts cognitive retention. Adjust your schedule to get 7-8 hours consistently.")
        
        if attendance >= 75 and study_hours >= 10 and participation >= 40 and sleep_hours >= 6:
            st.success("🌟 **Keep it up!** The student is demonstrating strong foundational habits. Focus on advanced topics and maintaining this momentum.")
            
    else:
        st.markdown("<h3 style='color:#cbd5e1; text-align:center;'>Run a prediction on the first tab to generate a personalized study plan.</h3>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
