import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import io

st.set_page_config(page_title="Student Marks Regression Explorer", layout="wide")

# --- Styling ---
st.markdown("""
<style>
body {
  background: linear-gradient(135deg, #0f172a 0%, #0b1220 100%);
  color: #e6eef8;
}
.sidebar .sidebar-content {
  background: rgba(255,255,255,0.03);
}
.stButton>button{
  background-color:#06b6d4;
  color: white;
}
h1, h2, h3, h4 { color: #e6eef8 }
.card {
  background: rgba(255,255,255,0.03);
  padding: 12px;
  border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 Student Marks — EDA & Regression Dashboard")
st.markdown("A Streamlit app that performs dataset cleaning, feature selection, model training (linear / polynomial / random forest) and bootstrapped MAE confidence intervals. Built to satisfy the Project I requirements.")

# --- Utilities for loading and cleaning the provided Excel file ---
@st.cache_data
def load_and_clean_excel(path: str):
    xls = pd.ExcelFile(path)
    cleaned_sheets = []
    for sheet in xls.sheet_names:
        raw = xls.parse(sheet_name=sheet, header=None)
        header_idx = None
        # find a row containing 'Sr' or 'Sr.#' as header indicator
        for i, row in raw.iterrows():
            if row.astype(str).str.contains(r"Sr\.?#|Sr#|Sr\.", regex=True, na=False).any():
                header_idx = i
                break
        if header_idx is None:
            header_idx = 2 if raw.shape[0] > 2 else 0
        df = pd.read_excel(path, sheet_name=sheet, header=header_idx)
        # drop rows where first column is NaN or non-numeric index rows (metadata)
        first_col = df.columns[0]
        df = df[df[first_col].apply(lambda x: (pd.notna(x) and str(x).strip() not in ['Sr.#','Sr#','Sr.','Sr']))]
        # convert numeric columns and drop empty columns
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(axis=1, how='all')
        df = df.reset_index(drop=True)
        cleaned_sheets.append(df)
    combined = pd.concat(cleaned_sheets, ignore_index=True, sort=False)
    # drop duplicate fully-empty rows
    combined = combined.dropna(how='all')
    # reset column names: strip spaces
    combined.columns = [str(c).strip() for c in combined.columns]
    return combined

# Allow user to upload alternative file or use the uploaded one
st.sidebar.header("Data source")
uploaded = st.sidebar.file_uploader("Upload marks_dataset.xlsx (optional)", type=["xlsx"]) 
use_default = True
if uploaded is None:
    default_path = "/mnt/data/marks_dataset.xlsx"
    if Path(default_path).exists():
        df = load_and_clean_excel(default_path)
    else:
        st.error("No dataset found at /mnt/data/marks_dataset.xlsx and no upload provided. Please upload the provided marks_dataset.xlsx file.")
        st.stop()
else:
    use_default = False
    with st.spinner("Reading uploaded file..."):
        # save to buffer and pass to function
        bytes_data = uploaded.read()
        tmp_path = "/tmp/marks_uploaded.xlsx"
        with open(tmp_path, "wb") as f:
            f.write(bytes_data)
        df = load_and_clean_excel(tmp_path)

st.sidebar.success("Dataset loaded — rows: {} | columns: {}".format(df.shape[0], df.shape[1]))

# Show a quick preview and simple EDA
with st.expander("🔎 Dataset preview and basic EDA", expanded=True):
    st.dataframe(df.head(10))
    st.markdown("**Column list (sample):** " + ", ".join(list(df.columns)[:30]))
    st.write("Rows:", df.shape[0], "| Columns:", df.shape[1])
    st.write("Missing values per column:")
    mv = df.isna().sum().sort_values(ascending=False).head(20)
    st.bar_chart(mv)

# Attempt to auto-detect likely target columns for Midterm I, Midterm II, Final
col_candidates = list(df.select_dtypes(include=[np.number]).columns)

def fuzzy_find(cols, patterns):
    found = []
    import re
    for p in patterns:
        rx = re.compile(p, re.IGNORECASE)
        for c in cols:
            if rx.search(c):
                found.append(c)
    return list(dict.fromkeys(found))

mid1_candidates = fuzzy_find(col_candidates, [r"mid.*1", r"m-?i" , r"s-?i", r"mid.?term.?1"]) or fuzzy_find(col_candidates, [r"s-i", r"s i"]) 
mid2_candidates = fuzzy_find(col_candidates, [r"mid.*2", r"m-?ii", r"s-?ii", r"mid.?term.?2"]) or fuzzy_find(col_candidates, [r"s-ii", r"s ii"]) 
final_candidates = fuzzy_find(col_candidates, [r"final", r"final:?"])

st.sidebar.header("Choose target (RQ)")
st.sidebar.write("Suggested matches — choose the correct column if multiple appear")
sel_mid1 = st.sidebar.selectbox("Midterm I candidate", options=[None] + mid1_candidates, index=0)
sel_mid2 = st.sidebar.selectbox("Midterm II candidate", options=[None] + mid2_candidates, index=0)
sel_final = st.sidebar.selectbox("Final exam candidate", options=[None] + final_candidates, index=0)

# Let user pick which RQ to work on
rq = st.radio("Which Research Question (target) do you want to analyze?", ("Midterm I","Midterm II","Final"))
if rq == "Midterm I":
    default_target = sel_mid1
elif rq == "Midterm II":
    default_target = sel_mid2
else:
    default_target = sel_final

target = st.selectbox("Select exact target column", options=[None] + col_candidates, index=0 if default_target is None else (col_candidates.index(default_target)+1))
if target is None:
    st.warning("Please select a numeric target column to continue.")
    st.stop()

# Feature selection
all_numeric = [c for c in col_candidates if c != target]
auto_features = st.checkbox("Auto-select features (all numeric except target)", value=True)
if auto_features:
    features = all_numeric
else:
    features = st.multiselect("Choose features to include", options=all_numeric, default=all_numeric[:6])

st.sidebar.header("Modeling options")
model_types = st.sidebar.multiselect("Which models to fit", options=["Linear","Polynomial","RandomForest","Dummy"], default=["Linear","RandomForest","Dummy"]) 
poly_degree = st.sidebar.slider("Polynomial degree (if Polynomial selected)", 2, 5, 2)

test_size = st.sidebar.slider("Test set proportion", 10, 50, 30)/100.0
random_state = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)
bootstrap_samples = st.sidebar.number_input("Bootstrap samples (for MAE CI)", min_value=50, max_value=2000, value=500, step=50)

# Preprocess: simple imputation (mean) and standardization
st.markdown("### Preprocessing")
proc_df = df[features + [target]].copy()
# Impute with mean for numeric
for c in proc_df.columns:
    if proc_df[c].dtype.kind in 'biufc':
        proc_df[c] = proc_df[c].fillna(proc_df[c].mean())

st.write("Preprocessed dataset shape:", proc_df.shape)
if st.button("Download preprocessed dataset as CSV"):
    csv = proc_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV", data=csv, file_name="preprocessed_marks.csv", mime='text/csv')

# Split data
X = proc_df[features].values
y = proc_df[target].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state))

# Train selected models and evaluate
results = []
models_fitted = {}

def eval_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_tr_pred = model.predict(X_train)
    y_te_pred = model.predict(X_test)
    res = {
        'model': name,
        'train_MAE': mean_absolute_error(y_train, y_tr_pred),
        'test_MAE': mean_absolute_error(y_test, y_te_pred),
        'train_RMSE': mean_squared_error(y_train, y_tr_pred, squared=False),
        'test_RMSE': mean_squared_error(y_test, y_te_pred, squared=False),
        'train_R2': r2_score(y_train, y_tr_pred),
        'test_R2': r2_score(y_test, y_te_pred),
        'y_test_pred': y_te_pred,
        'y_train_pred': y_tr_pred
    }
    return res

if st.button("Train models"):
    with st.spinner("Training models..."):
        if "Linear" in model_types:
            pipe = Pipeline([('scaler', StandardScaler()), ('lr', LinearRegression())])
            res = eval_model('Linear', pipe, X_train, y_train, X_test, y_test)
            results.append(res)
            models_fitted['Linear'] = pipe
        if "Polynomial" in model_types:
            pipe = Pipeline([('poly', PolynomialFeatures(degree=poly_degree, include_bias=False)), ('scaler', StandardScaler()), ('lr', LinearRegression())])
            res = eval_model(f'Polynomial (deg {poly_degree})', pipe, X_train, y_train, X_test, y_test)
            results.append(res)
            models_fitted[f'Polynomial (deg {poly_degree})'] = pipe
        if "RandomForest" in model_types:
            rf = RandomForestRegressor(n_estimators=200, random_state=int(random_state))
            res = eval_model('RandomForest', rf, X_train, y_train, X_test, y_test)
            results.append(res)
            models_fitted['RandomForest'] = rf
        if "Dummy" in model_types:
            dummy = DummyRegressor(strategy='mean')
            res = eval_model('Dummy (mean)', dummy, X_train, y_train, X_test, y_test)
            results.append(res)
            models_fitted['Dummy (mean)'] = dummy

    # Show comparison table
    comp_df = pd.DataFrame([{k:v for k,v in r.items() if k.endswith('MAE') or k.endswith('RMSE') or k.endswith('R2') or k=='model'} for r in results])
    st.markdown("### Model comparison")
    st.dataframe(comp_df.set_index('model'))

    # Show train/test accuracy of best model (by test MAE)
    best = min(results, key=lambda r: r['test_MAE'])
    st.success(f"Best model by test MAE: {best['model']}")
    st.write("Train MAE:", round(best['train_MAE'],3), "| Test MAE:", round(best['test_MAE'],3))

    # Bootstrap MAE CI for the best model
    if st.checkbox("Compute bootstrap 95% CI for MAE (train data only)"):
        b = int(bootstrap_samples)
        mae_samples = []
        model_obj = models_fitted[best['model']] if best['model'] in models_fitted else None
        if model_obj is None:
            st.warning("Best model object not available for bootstrapping (it might be Dummy or not kept). Skipping.")
        else:
            for i in range(b):
                idx = np.random.choice(len(X_train), size=len(X_train), replace=True)
                Xb = X_train[idx]
                yb = y_train[idx]
                model_obj.fit(Xb, yb)
                yb_pred = model_obj.predict(Xb)
                mae_samples.append(mean_absolute_error(yb, yb_pred))
            low, high = np.percentile(mae_samples, [2.5, 97.5])
            st.write(f"95% CI for MAE (train) based on {b} bootstrap samples: [{low:.3f}, {high:.3f}]")

    # Visualizations for the best model
    st.markdown("## Visualizations")
    fig1, ax1 = plt.subplots()
    ax1.scatter(y_test, best['y_test_pred'], alpha=0.6)
    ax1.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], linestyle='--')
    ax1.set_xlabel('Actual')
    ax1.set_ylabel('Predicted')
    ax1.set_title('Actual vs Predicted (test)')
    st.pyplot(fig1)

    # Residuals
    resids = y_test - best['y_test_pred']
    fig2, ax2 = plt.subplots()
    ax2.hist(resids, bins=25)
    ax2.set_title('Residuals distribution (test)')
    st.pyplot(fig2)

    # If RandomForest present show feature importances
    if 'RandomForest' in models_fitted:
        rf = models_fitted['RandomForest']
        importances = rf.feature_importances_
        feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)
        st.markdown("### RandomForest feature importances")
        st.bar_chart(feat_imp)

    # Allow download of results table
    res_df = comp_df.copy()
    csv = res_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download model comparison CSV", data=csv, file_name="model_comparison.csv", mime='text/csv')

# Pipeline diagram (simple)
with st.expander("📐 Pipeline / Workflow diagram", expanded=False):
    st.markdown("1. Load all sheets from Excel -> detect header row -> clean and concatenate.\n2. Impute missing values (mean) -> Optional standardization.\n3. Select features (domain knowledge) -> Split into train/test.\n4. Fit models: Linear / Polynomial / RandomForest / Dummy.\n5. Evaluate with MAE, RMSE, R2.\n6. Bootstrap on train (500 samples default) -> 95% CI for MAE.\n7. Report & download results.")

st.markdown("---")
st.caption("This app was generated to satisfy the CS4048 Project I deliverables (EDA, multiple regression models, bootstrapping, comparison to dummy regressor, and a Streamlit dashboard). Adjust the column mapping if the automatic suggestions don't match your data.")
