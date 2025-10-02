
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load the diabetes dataset
df = pd.read_csv('diabetes.csv')


# Prepare features and target
feature_cols = [col for col in df.columns if col != 'Outcome']
X = df[feature_cols]
y = df['Outcome']

# Train-test split and model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)





st.sidebar.markdown("<h2 style='text-align: center;'>CTC Academy</h2>", unsafe_allow_html=True)

st.markdown("**Question:** Is the lady diabetic or not based on the following parameters?")


col1, col2 = st.columns([2, 1])
with col1:
    with st.form("predict_form"):
        input_values = {}
        for col in feature_cols:
            if X[col].dtype == 'float64':
                input_values[col] = st.number_input(col, float(X[col].min()), float(X[col].max()), float(X[col].mean()))
            else:
                input_values[col] = st.number_input(col, int(X[col].min()), int(X[col].max()), int(X[col].mean()))
        submitted = st.form_submit_button("Check Answer")
        if submitted:
            input_df = pd.DataFrame([input_values])
            pred = model.predict(input_df)[0]
            st.markdown("**Answer:**")
            if pred == 1:
                st.error("⚠️ The lady is diabetic.")
            else:
                st.success("✅ The lady is not diabetic.")
with col2:
    st.image("pexels-n-voitkevich-8965135.jpg", caption="CTC Academy - Medical Excellence", use_container_width=True)
   

st.title("🩺 Diabetes Data Explorer")
st.markdown("""
Welcome to the interactive diabetes dataset explorer! 
Analyze, visualize, and gain insights from the data below.
""")

# Sidebar for user controls
st.sidebar.header("Filter Data")
columns = df.columns.tolist()

# Dynamic filters for numeric columns
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
for col in numeric_cols:
    min_val, max_val = float(df[col].min()), float(df[col].max())
    selected = st.sidebar.slider(f"{col}", min_val, max_val, (min_val, max_val))
    df = df[(df[col] >= selected[0]) & (df[col] <= selected[1])]

## ...existing code...

# Show filtered data
with st.expander("Show Filtered Data"):
    st.dataframe(df, use_container_width=True)

# Visualization section
st.header("📊 Visualizations")
chart_type = st.selectbox("Choose chart type", ["Histogram", "Scatter Plot", "Box Plot"])

x_axis = st.selectbox("X-axis", columns)
y_axis = st.selectbox("Y-axis", columns)

if chart_type == "Histogram":
    fig = px.histogram(df, x=x_axis)
    st.plotly_chart(fig, use_container_width=True)
elif chart_type == "Scatter Plot":
    fig = px.scatter(df, x=x_axis, y=y_axis, color=df.columns[0])
    st.plotly_chart(fig, use_container_width=True)
elif chart_type == "Box Plot":
    fig = px.box(df, x=x_axis, y=y_axis)
    st.plotly_chart(fig, use_container_width=True)


# Summary statistics
st.header("📈 Summary Statistics")
st.write(df.describe())




st.markdown("---")
st.markdown("<div style='text-align: center;'>"
            "<b>Connect with us:</b><br>"
            "<a href='https://www.linkedin.com/company/107932046/admin/dashboard/' target='_blank'>LinkedIn</a> | "
            "<a href='https://www.facebook.com/profile.php?id=61577683976838' target='_blank'>Facebook</a> | "
            "<a href='https://www.udemy.com/course/medical-pharmacology-diploma/' target='_blank'>Udemy</a>"
            "</div>", unsafe_allow_html=True)
st.markdown("<div style='text-align: center;'>Created with ❤️ by Mohamed Thabit for CTC Research Team</div>", unsafe_allow_html=True)


