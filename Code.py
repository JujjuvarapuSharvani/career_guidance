# ================================ 
# SINGLE COLAB CELL — Full pipeline (10th/12th inputs, SHAP/LIME, Confusion Matrices)
# ================================

# 0) Install packages (uncomment in Colab)
# !pip install -q gradio xgboost shap lime sentence-transformers joblib scikit-learn matplotlib seaborn

import os, joblib, warnings, numpy as np, pandas as pd
from pathlib import Path
warnings.filterwarnings("ignore")
ART = Path("artifacts"); ART.mkdir(exist_ok=True)

# -----------------------------
# 1) File paths
# -----------------------------
FILE_10 = "/content/StudentsPerformance.csv"
FILE_12 = "/content/student-por12th.csv"
FILE_UG = "/content/Data_finalug.csv"

for f in (FILE_10, FILE_12, FILE_UG):
    if not os.path.exists(f): raise FileNotFoundError(f"Missing file: {f}")
print("Using files:", FILE_10, FILE_12, FILE_UG)

# -----------------------------
# 2) Load CSVs
# -----------------------------
df10 = pd.read_csv(FILE_10)
df12 = pd.read_csv(FILE_12)
dfug = pd.read_csv(FILE_UG)
print("Loaded shapes:", df10.shape, df12.shape, dfug.shape)

# -----------------------------
# 3) 12th marks processing
# -----------------------------
for col in ["G1","G2","G3"]:
    df12[col] = pd.to_numeric(df12.get(col,0), errors="coerce").fillna(0)
    df12[col+"_100"] = df12[col]*5

df12["DegreeLabel"] = df12["G3_100"].apply(lambda x: "High" if x>=75 else ("Medium" if x>=50 else "Low"))

def map_range(x):
    if x>=75: return "Excellent"
    if x>=50: return "Good"
    if x>=25: return "Average"
    return "Poor"

for col in ["G1_100","G2_100","G3_100"]:
    df12[col+"_range"] = df12[col].apply(map_range)

# -----------------------------
# 4) Prepare 10th dataset
# -----------------------------
from sklearn.preprocessing import LabelEncoder, StandardScaler

def find_col(df, keywords):
    for k in keywords:
        for c in df.columns:
            if k in c.lower(): return c
    return None

math_col = find_col(df10, ["math"])
read_col = find_col(df10, ["reading"])
write_col = find_col(df10, ["writing"])
if math_col is None or read_col is None or write_col is None:
    num_cols = df10.select_dtypes(include=[np.number]).columns.tolist()
    math_col, read_col, write_col = num_cols[:3]

df10["Math"] = pd.to_numeric(df10[math_col], errors="coerce").fillna(0)
df10["Science"] = pd.to_numeric(df10[read_col], errors="coerce").fillna(0)
df10["English"] = pd.to_numeric(df10[write_col], errors="coerce").fillna(0)
df10["Social"] = df10.get("Social",0.0)
df10["avg_score"] = df10[["Math","Science","English"]].mean(axis=1)
df10["StreamLabel"] = df10["avg_score"].apply(lambda x: "Science" if x>=75 else ("Commerce" if x>=60 else "Arts"))

# -----------------------------
# 5) UG career embeddings
# -----------------------------
from sentence_transformers import SentenceTransformer, util
career_col = next((c for c in dfug.columns if c.lower()=="career"), dfug.columns[0])
text_cols = [c for c in dfug.columns if dfug[c].dtype==object]
career_desc_col = next((c for c in text_cols if c!=career_col), career_col)
career_names = dfug[career_col].astype(str).tolist()
career_texts = dfug[career_desc_col].astype(str).tolist()
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
career_embeddings = embed_model.encode(career_texts, convert_to_numpy=True)
joblib.dump(career_embeddings, ART/"career_embeddings.npy")
joblib.dump(career_names, ART/"career_names.pkl")
joblib.dump(career_texts, ART/"career_descs.pkl")

# -----------------------------
# 6) Encoders & features
# -----------------------------
le_stream = LabelEncoder().fit(df10["StreamLabel"])
le_degree = LabelEncoder().fit(df12["DegreeLabel"])
joblib.dump(le_stream, ART/"le_stream.pkl")
joblib.dump(le_degree, ART/"le_degree.pkl")
features10 = ["Math","Science","English","Social"]
X10 = df10[features10].fillna(0).values
y10 = le_stream.transform(df10["StreamLabel"].values)
cols12 = ["G1_100","G2_100","G3_100"]
X12 = df12[cols12].fillna(0).values
y12 = le_degree.transform(df12["DegreeLabel"].values)

# -----------------------------
# 7) Split + Scale
# -----------------------------
from sklearn.model_selection import train_test_split
X10_train,X10_test,y10_train,y10_test = train_test_split(X10,y10,stratify=y10,test_size=0.2,random_state=42)
scaler10 = StandardScaler().fit(X10_train)
X10_train_s,X10_test_s = scaler10.transform(X10_train), scaler10.transform(X10_test)
joblib.dump(scaler10, ART/"scaler_10th.pkl")

X12_train,X12_test,y12_train,y12_test = train_test_split(X12,y12,stratify=y12,test_size=0.2,random_state=42)
scaler12 = StandardScaler().fit(X12_train)
X12_train_s,X12_test_s = scaler12.transform(X12_train), scaler12.transform(X12_test)
joblib.dump(scaler12, ART/"scaler_12th.pkl")

# -----------------------------
# 8) Train models
# -----------------------------
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

rf10 = RandomForestClassifier(n_estimators=200, random_state=42); rf10.fit(X10_train_s, y10_train)
xgb10 = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42); xgb10.fit(X10_train_s, y10_train)
rf12 = RandomForestClassifier(n_estimators=200, random_state=42); rf12.fit(X12_train_s, y12_train)
xgb12 = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42); xgb12.fit(X12_train_s, y12_train)
joblib.dump(rf10, ART/"model_10th_rf.pkl"); joblib.dump(xgb10, ART/"model_10th_xgb.pkl")
joblib.dump(rf12, ART/"model_12th_rf.pkl"); joblib.dump(xgb12, ART/"model_12th_xgb.pkl")
print("Training complete. Models saved to artifacts/")

# -----------------------------
# 9) SHAP (10th RF)
# -----------------------------
import shap, matplotlib.pyplot as plt
try:
    X_sample = X10_train_s[:min(300,X10_train_s.shape[0])]
    explainer = shap.TreeExplainer(rf10)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        for i, sv in enumerate(shap_values):
            shap.summary_plot(sv, X_sample, feature_names=features10, show=False)
            plt.tight_layout(); plt.savefig(ART/f"shap_summary_10th_class{i}.png", dpi=150); plt.close()
    else:
        shap.summary_plot(shap_values, X_sample, feature_names=features10, show=False)
        plt.tight_layout(); plt.savefig(ART/"shap_summary_10th.png", dpi=150); plt.close()
    print("SHAP plots saved.")
except Exception as e:
    print("SHAP generation failed:", e)

# -----------------------------
# 10) LIME (10th RF)
# -----------------------------
try:
    from lime import lime_tabular
    lime_expl = lime_tabular.LimeTabularExplainer(X10_train_s, feature_names=features10,
                                                  class_names=list(le_stream.classes_), mode='classification')
    exp = lime_expl.explain_instance(X10_test_s[0], rf10.predict_proba, num_features=len(features10))
    (ART/"lime_10th_example.html").write_text(exp.as_html(), encoding='utf-8')
    print("LIME HTML saved.")
except Exception as e:
    print("LIME generation failed:", e)

# -----------------------------
# 11) Confusion Matrices
# -----------------------------
from sklearn.metrics import confusion_matrix
import seaborn as sns
def plot_cm(cm, labels, title, file_name):
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title); plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout(); plt.savefig(ART/file_name, dpi=150); plt.close()

pred10_rf = rf10.predict(X10_test_s); pred10_xgb = xgb10.predict(X10_test_s)
cm10_rf = confusion_matrix(y10_test, pred10_rf); cm10_xgb = confusion_matrix(y10_test, pred10_xgb)
plot_cm(cm10_rf, le_stream.classes_, "10th Stream (RF)", "cm_10th_rf.png")
plot_cm(cm10_xgb, le_stream.classes_, "10th Stream (XGB)", "cm_10th_xgb.png")

pred12_rf = rf12.predict(X12_test_s); pred12_xgb = xgb12.predict(X12_test_s)
cm12_rf = confusion_matrix(y12_test, pred12_rf); cm12_xgb = confusion_matrix(y12_test, pred12_xgb)
plot_cm(cm12_rf, le_degree.classes_, "12th Degree (RF)", "cm_12th_rf.png")
plot_cm(cm12_xgb, le_degree.classes_, "12th Degree (XGB)", "cm_12th_xgb.png")
print("Confusion matrices saved.")

# -----------------------------
# 12) Safe marks function
# -----------------------------
def safe_marks(m): 
    try: m=float(m)
    except: return 0.0
    return max(0.0,min(100.0,m))

# -----------------------------
# 13) 10th prediction
# -----------------------------
def predict_10th_final(math,science,english,social):
    math,science,english,social = map(safe_marks,[math,science,english,social])
    X = scaler10.transform([[math,science,english,social]])
    rf_pred = rf10.predict(X)[0]; xgb_pred = xgb10.predict(X)[0]
    final_stream = rf_pred if rf_pred==xgb_pred else rf_pred
    stream_name = le_stream.inverse_transform([final_stream])[0]
    return (f"Based on your 10th grade marks:\n"
            f"Math: {math}, Science: {science}, English: {english}, Social Studies: {social}\n"
            f"→ Recommended Stream: {stream_name}\n"
            "This recommendation is based on your performance relative to peers.")

# -----------------------------
# 14) 12th recommendation (fixed decoding)
# -----------------------------
def predict_12th(g1,g2,g3):
    X = scaler12.transform([[g1,g2,g3]])
    rf_pred = rf12.predict(X)[0]; xgb_pred = xgb12.predict(X)[0]
    return rf_pred, xgb_pred

degree_map = {"High":"B.Tech / MBBS / Professional","Medium":"BBA/BCA/B.Sc","Low":"Diploma/Vocational"}
def final_recommendation_12th(g1,g2):
    g1,g2 = map(safe_marks,[g1,g2]); g3=(g1+g2)/2
    rf,xg = predict_12th(g1,g2,g3)
    rf_label = le_degree.inverse_transform([rf])[0]
    xg_label = le_degree.inverse_transform([xg])[0]
    if rf_label == xg_label:
        return f"Overall: {g3:.2f}\nBoth RF & XGB agree → {rf_label} ({degree_map.get(rf_label)})"
    else:
        return f"Overall: {g3:.2f}\nRF → {rf_label} | XGB → {xg_label} | Recommended: {rf_label}"

# -----------------------------
# 15) UG/PG career recommender
# -----------------------------
def rec_skills(user_text,k):
    names, descs, embs = career_names, career_texts, career_embeddings
    u_emb = embed_model.encode(str(user_text).lower(), convert_to_numpy=True)
    sims = util.cos_sim(u_emb, embs).numpy().flatten()
    idx = sims.argsort()[-k:][::-1]
    return [[names[i],descs[i],float(sims[i])] for i in idx]

# -----------------------------
# 16) Gradio UI
# -----------------------------
import gradio as gr
def read_html_safe(p): 
    try: return p.read_text()
    except: return "<p style='color:red;'>No explanation available.</p>"

with gr.Blocks() as demo:
    gr.Markdown("## 🎓 AI Career Guidance System")
    
    with gr.Tab("After 10th"):
        m = gr.Number(label="Math Marks (0–100)")
        s = gr.Number(label="Science Marks (0–100)")
        e = gr.Number(label="English Marks (0–100)")
        soc = gr.Number(label="Social Studies Marks (0–100)")
        btn = gr.Button("Get Recommended Stream")
        out = gr.Textbox()
        btn.click(predict_10th_final,[m,s,e,soc],out)
        
    with gr.Tab("After 12th"):
        g1 = gr.Number(label="1st Year Percentage (0–100)")
        g2 = gr.Number(label="2nd Year Percentage (0–100)")
        btn12 = gr.Button("Get Degree Recommendation")
        out12 = gr.Textbox()
        btn12.click(final_recommendation_12th,[g1,g2],out12)
        
    with gr.Tab("UG/PG Career Recommender"):
        skills = gr.Textbox(lines=5,placeholder="Enter your skills, interests, or bio",label="Skills / Interests")
        k = gr.Slider(1,10,5,"Top K Careers")
        btnrec = gr.Button("Recommend Careers")
        tbl = gr.Dataframe(headers=["Career","Description","Score"])
        btnrec.click(rec_skills,[skills,k],tbl)
    
    with gr.Tab("Explainability"):
        for f in ["shap_summary_10th.png","shap_decision_10th.png"]:
            if (ART/f).exists(): gr.Image(str(ART/f))
        if (ART/"lime_10th_example.html").exists(): gr.HTML(read_html_safe(ART/"lime_10th_example.html"))
        
    with gr.Tab("Diagnostics"):
        for f in ["cm_10th_rf.png","cm_10th_xgb.png","cm_12th_rf.png","cm_12th_xgb.png"]:
            if (ART/f).exists(): gr.Image(str(ART/f))

print("Launching Gradio...")
demo.launch(share=True)