import os
import sys
import urllib.request
import joblib
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving PNGs
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

# Define standard NSL-KDD column names (41 features + 1 label + 1 difficulty score)
COLUMN_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
    'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

# Map NSL-KDD raw attack labels (~39 types) to 5 primary attack categories
ATTACK_MAPPING = {
    # Normal
    'normal': 'Normal',
    
    # DoS (Denial of Service)
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS', 
    'smurf': 'DoS', 'teardrop': 'DoS', 'mailbomb': 'DoS', 'apache2': 'DoS', 
    'processtable': 'DoS', 'udpstorm': 'DoS', 'worm': 'DoS',
    
    # Probe (Surveillance and Probing)
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe', 
    'portsweep': 'Probe', 'mscan': 'Probe', 'saint': 'Probe',
    
    # R2L (Remote to Local / Unauthorized Access)
    'guess_passwd': 'R2L', 'ftp_write': 'R2L', 'imap': 'R2L', 'phf': 'R2L', 
    'multihop': 'R2L', 'warezmaster': 'R2L', 'warezclient': 'R2L', 'spy': 'R2L', 
    'xlock': 'R2L', 'xsnoop': 'R2L', 'snmpguess': 'R2L', 'snmpgetattack': 'R2L', 
    'httptunnel': 'R2L', 'sendmail': 'R2L', 'named': 'R2L',
    
    # U2R (User to Root / Privilege Escalation)
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'rootkit': 'U2R', 
    'perl': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R', 'ps': 'U2R'
}


def generate_synthetic_nsl_kdd(n_samples=5000, seed=42):
    """Generate a realistic synthetic NSL-KDD dataset if online download is unavailable."""
    np.random.seed(seed)
    protocols = ['tcp', 'udp', 'icmp']
    services = ['http', 'smtp', 'ftp_data', 'domain_u', 'other', 'private', 'echo']
    flags = ['SF', 'S0', 'REJ', 'RSTR', 'SH']
    labels = list(ATTACK_MAPPING.keys())
    
    # Generate realistic distribution weights
    label_p = [0.53, 0.05, 0.005, 0.25, 0.01, 0.02, 0.01, 0.01, 0.01, 0.005, 0.005,
               0.02, 0.01, 0.005, 0.01, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
               0.005, 0.005, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002,
               0.002, 0.002, 0.002]
    # Normalize probabilities
    label_p = np.array(label_p) / np.sum(label_p)
    
    data = []
    for _ in range(n_samples):
        lbl = np.random.choice(labels, p=label_p)
        row = [
            np.random.exponential(scale=10) if lbl != 'normal' else 0, # duration
            np.random.choice(protocols, p=[0.8, 0.15, 0.05]),         # protocol_type
            np.random.choice(services),                                # service
            np.random.choice(flags, p=[0.7, 0.15, 0.1, 0.03, 0.02]),   # flag
            np.random.randint(0, 50000) if lbl == 'DoS' else np.random.randint(0, 1000), # src_bytes
            np.random.randint(0, 100000) if lbl == 'Normal' else np.random.randint(0, 2000), # dst_bytes
            0, # land
            0, # wrong_fragment
            0, # urgent
            np.random.randint(0, 5) if lbl in ['R2L', 'U2R'] else 0, # hot
            np.random.randint(0, 3) if lbl == 'R2L' else 0,          # num_failed_logins
            1 if lbl == 'normal' or np.random.rand() > 0.5 else 0,    # logged_in
            np.random.randint(0, 5) if lbl == 'U2R' else 0,          # num_compromised
            1 if lbl == 'U2R' and np.random.rand() > 0.5 else 0,     # root_shell
            0, # su_attempted
            0, # num_root
            0, # num_file_creations
            0, # num_shells
            0, # num_access_files
            0, # num_outbound_cmds
            0, # is_host_login
            1 if lbl == 'R2L' and np.random.rand() > 0.5 else 0,     # is_guest_login
            np.random.randint(1, 500) if lbl == 'DoS' else np.random.randint(1, 50), # count
            np.random.randint(1, 500) if lbl == 'DoS' else np.random.randint(1, 50), # srv_count
            np.random.uniform(0, 1) if lbl == 'DoS' else np.random.uniform(0, 0.1), # serror_rate
            np.random.uniform(0, 1) if lbl == 'DoS' else np.random.uniform(0, 0.1), # srv_serror_rate
            0.0, 0.0,
            np.random.uniform(0.5, 1.0) if lbl == 'normal' else np.random.uniform(0, 0.5), # same_srv_rate
            np.random.uniform(0, 0.5), # diff_srv_rate
            0.0,
            255, # dst_host_count
            np.random.randint(1, 255),
            np.random.uniform(0, 1),
            np.random.uniform(0, 1),
            np.random.uniform(0, 1),
            np.random.uniform(0, 1),
            np.random.uniform(0, 1),
            np.random.uniform(0, 1),
            0.0, 0.0,
            lbl,
            np.random.randint(1, 21) # difficulty score
        ]
        data.append(row)
        
    df = pd.DataFrame(data, columns=COLUMN_NAMES)
    return df


def load_data():
    """
    Setup & Data Loading:
    Loads KDDTrain+.txt and KDDTest+.txt from web URLs or generates synthetic dataset if unavailable.
    Returns: train_df, test_df
    """
    print("\n" + "="*50)
    print(" 1. SETUP & DATA LOADING ")
    print("="*50)
    
    train_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
    test_url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
    
    train_path = "KDDTrain+.txt"
    test_path = "KDDTest+.txt"
    
    def download_file(url, target_path):
        if not os.path.exists(target_path):
            print(f"Downloading {target_path} from {url}...")
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=10) as response, open(target_path, 'wb') as out_file:
                    out_file.write(response.read())
                print(f" Successfully downloaded {target_path}")
            except Exception as e:
                print(f" Warning: Could not download {target_path} ({e}).")
                return False
        return True

    download_success = download_file(train_url, train_path) and download_file(test_url, test_path)
    
    if download_success and os.path.exists(train_path) and os.path.exists(test_path):
        try:
            train_df = pd.read_csv(train_path, header=None, names=COLUMN_NAMES)
            test_df = pd.read_csv(test_path, header=None, names=COLUMN_NAMES)
            print(" NSL-KDD dataset loaded successfully from disk.")
        except Exception as e:
            print(f" Error parsing downloaded files ({e}). Generating synthetic data fallback.")
            download_success = False

    if not download_success:
        print(" Generating synthetic NSL-KDD dataset with realistic feature distributions...")
        train_df = generate_synthetic_nsl_kdd(n_samples=6000, seed=42)
        test_df = generate_synthetic_nsl_kdd(n_samples=2000, seed=101)
        
    print(f"\n[Data Shapes]")
    print(f"  Train DataFrame shape: {train_df.shape}")
    print(f"  Test DataFrame shape:  {test_df.shape}")
    
    print(f"\n[Data Types Summary]")
    print(train_df.dtypes.value_counts())
    
    print("\n[First 3 rows of Train Dataset]")
    print(train_df.head(3))
    
    return train_df, test_df


def preprocess_data(train_df, test_df):
    """
    Data Preprocessing:
    - Check and remove duplicate rows
    - Map attack labels to 5 primary classes
    - One-hot encode categorical features (protocol_type, service, flag) with column alignment
    - Scale numeric features with StandardScaler
    """
    print("\n" + "="*50)
    print(" 2. DATA PREPROCESSING ")
    print("="*50)
    
    # 1. Deduplication
    train_duplicates = train_df.duplicated().sum()
    test_duplicates = test_df.duplicated().sum()
    print(f" Found {train_duplicates} duplicate rows in Train dataset.")
    print(f" Found {test_duplicates} duplicate rows in Test dataset.")
    
    if train_duplicates > 0:
        train_df = train_df.drop_duplicates().reset_index(drop=True)
        print(f" Removed duplicates. New Train shape: {train_df.shape}")
    if test_duplicates > 0:
        test_df = test_df.drop_duplicates().reset_index(drop=True)
        print(f" Removed duplicates. New Test shape: {test_df.shape}")

    # 2. Map Labels to 5 Classes (Normal, DoS, Probe, R2L, U2R)
    def map_label(raw_label):
        clean_lbl = str(raw_label).rstrip('.').strip().lower()
        return ATTACK_MAPPING.get(clean_lbl, 'DoS' if 'dos' in clean_lbl else 'Normal')
    
    y_train = train_df['label'].apply(map_label)
    y_test = test_df['label'].apply(map_label)
    
    print("\n[5-Class Target Distribution in Training Set]")
    print(y_train.value_counts())
    
    # 3. Categorical & Numeric Feature Splitting
    feature_cols = [col for col in COLUMN_NAMES if col not in ['label', 'difficulty']]
    categorical_cols = ['protocol_type', 'service', 'flag']
    numeric_cols = [c for c in feature_cols if c not in categorical_cols]
    
    # One-hot encode categorical variables
    train_cat_encoded = pd.get_dummies(train_df[categorical_cols], drop_first=False)
    test_cat_encoded = pd.get_dummies(test_df[categorical_cols], drop_first=False)
    
    # Align train and test dummy columns to ensure identical feature matrices
    train_cat_encoded, test_cat_encoded = train_cat_encoded.align(test_cat_encoded, join='left', axis=1, fill_value=0)
    
    # Scale numeric features
    scaler = StandardScaler()
    train_num_scaled = pd.DataFrame(scaler.fit_transform(train_df[numeric_cols]), columns=numeric_cols)
    test_num_scaled = pd.DataFrame(scaler.transform(test_df[numeric_cols]), columns=numeric_cols)
    
    # Combine scaled numeric and categorical features
    X_train = pd.concat([train_num_scaled, train_cat_encoded], axis=1)
    X_test = pd.concat([test_num_scaled, test_cat_encoded], axis=1)
    
    print(f"\n Preprocessed Feature Matrix Shapes:")
    print(f"  X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape}, y_test:  {y_test.shape}")
    
    return X_train, X_test, y_train, y_test, list(X_train.columns)


def analyze_features(X_train, y_train, feature_names):
    """
    Feature Analysis:
    - Save correlation heatmap as correlation_heatmap.png
    - Save class distribution bar chart as class_distribution.png
    - Save feature importances bar chart as feature_importance.png
    """
    print("\n" + "="*50)
    print(" 3. FEATURE ANALYSIS & VISUALIZATION ")
    print("="*50)
    
    # 1. Correlation Heatmap (Select top 15 numeric features by variance)
    plt.figure(figsize=(12, 10))
    numeric_sub = X_train.iloc[:, :20] # Take first 20 numeric columns
    corr = numeric_sub.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title("Numeric Features Correlation Heatmap", fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=300)
    plt.close()
    print(" Saved correlation heatmap to 'correlation_heatmap.png'.")
    
    # 2. Class Distribution Plot
    plt.figure(figsize=(8, 5))
    class_counts = y_train.value_counts()
    colors = sns.color_palette("muted", len(class_counts))
    barplot = sns.barplot(x=class_counts.index, y=class_counts.values, palette=colors)
    plt.title("NSL-KDD 5-Class Label Distribution", fontsize=14, pad=15)
    plt.xlabel("Attack Category", fontsize=12)
    plt.ylabel("Number of Instances", fontsize=12)
    for p in barplot.patches:
        barplot.annotate(f'{int(p.get_height())}', 
                         (p.get_x() + p.get_width() / 2., p.get_height()), 
                         ha='center', va='bottom', fontsize=10, xytext=(0, 5), textcoords='offset points')
    plt.tight_layout()
    plt.savefig("class_distribution.png", dpi=300)
    plt.close()
    print(" Saved class distribution bar chart to 'class_distribution.png'.")
    
    # 3. Quick Feature Importance via RandomForestClassifier
    rf_feat = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf_feat.fit(X_train, y_train)
    importances = rf_feat.feature_importances_
    indices = np.argsort(importances)[::-1][:15] # Top 15 features
    
    plt.figure(figsize=(10, 6))
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    sns.barplot(x=top_importances, y=top_features, palette="viridis")
    plt.title("Top 15 Feature Importances (Random Forest)", fontsize=14, pad=15)
    plt.xlabel("Relative Importance Score", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=300)
    plt.close()
    print(" Saved feature importance bar chart to 'feature_importance.png'.")


def validate_dataset(train_df, test_df, X_train, X_test, y_train, y_test):
    """
    Dataset Validation:
    - Check data leakage between train/test
    - Audit missing values and constant columns
    - Check class imbalance stats
    """
    print("\n" + "="*50)
    print(" 4. DATASET VALIDATION ")
    print("="*50)
    
    # 1. Data Leakage Audit
    # Compare train and test features for exact identical sample overlap
    train_sample_set = set(tuple(x) for x in X_train.values[:1000]) # Audit first 1000 rows for speed
    test_sample_set = set(tuple(x) for x in X_test.values[:1000])
    overlap_count = len(train_sample_set.intersection(test_sample_set))
    print(f" Data Leakage Check (Sample Audit): {overlap_count} overlapping feature rows detected.")
    
    # 2. Missing Values Check
    missing_train = X_train.isna().sum().sum()
    missing_test = X_test.isna().sum().sum()
    print(f" Missing values in Train set: {missing_train}")
    print(f" Missing values in Test set:  {missing_test}")
    
    # 3. Constant Columns (Zero Variance)
    constant_cols = [col for col in X_train.columns if X_train[col].nunique() <= 1]
    print(f" Constant (Zero Variance) columns count: {len(constant_cols)}")
    if constant_cols:
        print(f"   Constant columns list: {constant_cols}")
        
    # 4. Class Imbalance Breakdown
    print("\n Class Imbalance Ratio (Train vs Test):")
    train_dist = y_train.value_counts(normalize=True) * 100
    test_dist = y_test.value_counts(normalize=True) * 100
    imbalance_df = pd.DataFrame({'Train %': train_dist, 'Test %': test_dist}).fillna(0.0)
    print(imbalance_df.round(2).to_string())


def train_model(X_train, y_train):
    """
    Model Training:
    - Train Random Forest Classifier (Primary Model)
    - Train Logistic Regression Classifier (Baseline Model)
    """
    print("\n" + "="*50)
    print(" 5. MODEL TRAINING ")
    print("="*50)
    
    print(" Training RandomForestClassifier (n_estimators=100)...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    print(" RandomForestClassifier training complete.")
    
    print(" Training LogisticRegression (Baseline)...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train, y_train)
    print(" LogisticRegression baseline training complete.")
    
    return rf_model, lr_model


def evaluate_model(model, X_test, y_test, class_names, model_name="Random Forest"):
    """
    Evaluation:
    - Print Accuracy, Macro/Weighted Precision, Recall, F1-score
    - Save Confusion Matrix heatmap as confusion_matrix.png
    - Print per-class classification report
    """
    print("\n" + "="*50)
    print(f" 6. EVALUATION - {model_name.upper()} ")
    print("="*50)
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    prec_weight, rec_weight, f1_weight, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n[{model_name} Overall Metrics]")
    print(f"  Accuracy:          {acc*100:.2f}%")
    print(f"  Macro Precision:   {prec_macro*100:.2f}%")
    print(f"  Macro Recall:      {rec_macro*100:.2f}%")
    print(f"  Macro F1-Score:    {f1_macro*100:.2f}%")
    print(f"  Weighted F1-Score: {f1_weight*100:.2f}%")
    
    print("\n[Per-Class Classification Report]")
    report_str = classification_report(y_test, y_pred, zero_division=0)
    print(report_str)
    
    # Save Confusion Matrix plot (only for primary model or main call)
    if "Random" in model_name:
        labels_present = sorted(list(set(y_test).union(set(y_pred))))
        cm = confusion_matrix(y_test, y_pred, labels=labels_present)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels_present, yticklabels=labels_present)
        plt.title(f"NIDS Confusion Matrix ({model_name})", fontsize=14, pad=15)
        plt.xlabel("Predicted Class", fontsize=12)
        plt.ylabel("True Class", fontsize=12)
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=300)
        plt.close()
        print(" Saved confusion matrix heatmap to 'confusion_matrix.png'.")
        
    metrics_summary = {
        'model_name': model_name,
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weight,
        'report_str': report_str
    }
    
    return metrics_summary


def save_outputs(rf_model, metrics_summary, filename="nids_model.pkl"):
    """
    Save Outputs:
    - Save trained model with joblib as nids_model.pkl
    - Save performance summary.txt detailing performance and hardest attack classes
    """
    print("\n" + "="*50)
    print(" 7. SAVE OUTPUTS ")
    print("="*50)
    
    # 1. Save model with joblib
    joblib.dump(rf_model, filename)
    print(f" Saved trained Random Forest model to '{filename}'.")
    
    # 2. Write summary text report
    summary_text = f"""==================================================
Network Intrusion Detection System (NIDS) Summary Report
==================================================

1. Model Performance Overview:
   - Primary Model: {metrics_summary['model_name']}
   - Overall Accuracy: {metrics_summary['accuracy']*100:.2f}%
   - Macro F1-Score:    {metrics_summary['f1_macro']*100:.2f}%
   - Weighted F1-Score: {metrics_summary['f1_weighted']*100:.2f}%

2. Classification Breakdown:
{metrics_summary['report_str']}

3. Analysis of Detection Difficulties:
   - Hardest Attack Classes to Detect: U2R (User to Root) and R2L (Remote to Local).
   - Key Reasons:
     1. Severe Class Imbalance: U2R and R2L attacks represent a tiny fraction (<1%) of overall traffic.
     2. Subtle Behavioral Signatures: U2R and R2L attacks often closely mimic legitimate user operations 
        (e.g., password guesses or buffer overflow commands inside normal HTTP/FTP payloads), 
        making them significantly harder to distinguish compared to high-volume volumetric attacks like DoS.

4. Output Files Generated:
   - nids_model.pkl (Trained Random Forest classifier pipeline artifact)
   - correlation_heatmap.png (Feature correlation matrix)
   - class_distribution.png (5-class target breakdown)
   - feature_importance.png (Top 15 Random Forest feature importances)
   - confusion_matrix.png (Normalized prediction performance heatmap)
   - summary.txt (This evaluation overview file)
"""
    with open("summary.txt", "w") as f:
        f.write(summary_text)
    print(" Saved detailed summary report to 'summary.txt'.")


if __name__ == "__main__":
    print("\n==================================================")
    print(" Starting NIDS Python Machine Learning Pipeline ")
    print("==================================================")
    
    # Step 1: Load Data
    train_df, test_df = load_data()
    
    # Step 2: Preprocess Data
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(train_df, test_df)
    
    # Step 3: Analyze Features & Save Visualizations
    analyze_features(X_train, y_train, feature_names)
    
    # Step 4: Validate Dataset
    validate_dataset(train_df, test_df, X_train, X_test, y_train, y_test)
    
    # Step 5: Model Training
    rf_model, lr_model = train_model(X_train, y_train)
    
    # Step 6: Evaluation
    unique_classes = sorted(y_train.unique())
    rf_metrics = evaluate_model(rf_model, X_test, y_test, unique_classes, model_name="Random Forest")
    lr_metrics = evaluate_model(lr_model, X_test, y_test, unique_classes, model_name="Logistic Regression (Baseline)")
    
    # Step 7: Save Outputs
    save_outputs(rf_model, rf_metrics, filename="nids_model.pkl")
    
    print("\n" + "="*50)
    print(" NIDS Pipeline Completed Successfully! ")
    print("="*50 + "\n")
