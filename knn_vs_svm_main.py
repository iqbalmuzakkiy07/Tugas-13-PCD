"""
============================================================
  KOMPARASI KLASIFIKASI KNN vs SVM UNTUK PENGENALAN OBJEK CITRA
  Dataset: 5 kelas bentuk geometri (circle, square, triangle, star, hexagon)
  Fitur  : HOG + Hu Moments
============================================================
"""

import os, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches

from PIL import Image
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV,
    cross_val_score, learning_curve
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from skimage.feature import hog
import cv2

# ─────────────────────────────────────────────
# 0. KONFIGURASI
# ─────────────────────────────────────────────
DATASET_DIR = 'dataset'
CLASSES     = ['circle', 'square', 'triangle', 'star', 'hexagon']
IMG_SIZE    = 64
OUTPUT_DIR  = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = ['#E63946','#457B9D','#2A9D8F','#E9C46A','#F4A261']
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': '#F8F9FA',
    'axes.facecolor': '#F8F9FA',
    'savefig.facecolor': '#F8F9FA',
    'axes.grid': True,
    'grid.alpha': 0.35,
})

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
print("=" * 60)
print("  KOMPARASI KNN vs SVM – PENGENALAN OBJEK CITRA")
print("=" * 60)
print("\n[1] Memuat dataset ...")

images, labels = [], []
for idx, cls in enumerate(CLASSES):
    cls_dir = os.path.join(DATASET_DIR, cls)
    for fname in sorted(os.listdir(cls_dir)):
        if fname.endswith('.png'):
            img = Image.open(os.path.join(cls_dir, fname)).convert('RGB')
            img = img.resize((IMG_SIZE, IMG_SIZE))
            images.append(np.array(img))
            labels.append(idx)

images = np.array(images)
labels = np.array(labels)
print(f"  Total gambar: {len(images)} | Kelas: {CLASSES}")

# ─────────────────────────────────────────────
# 2. EKSTRAKSI FITUR: HOG + Hu Moments
# ─────────────────────────────────────────────
print("\n[2] Ekstraksi fitur (HOG + Hu Moments) ...")

def extract_hog(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat, _ = hog(gray, orientations=8, pixels_per_cell=(8,8),
                  cells_per_block=(2,2), visualize=True,
                  feature_vector=True)
    return feat

def extract_hu(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    m = cv2.moments(gray)
    hu = cv2.HuMoments(m).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)
    return hu

features_list = []
for img in images:
    hog_feat = extract_hog(img)
    hu_feat  = extract_hu(img)
    combined = np.concatenate([hog_feat, hu_feat])
    features_list.append(combined)

X = np.array(features_list)
y = labels
print(f"  Dimensi fitur gabungan: {X.shape[1]} "
      f"(HOG={extract_hog(images[0]).shape[0]}, Hu={7})")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)
print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────
# 3. SIMPAN PREVIEW DATASET
# ─────────────────────────────────────────────
print("\n[3] Menyimpan preview dataset ...")
fig, axes = plt.subplots(5, 8, figsize=(14, 9))
fig.suptitle("Preview Dataset – 5 Kelas Bentuk Geometri", fontsize=14, fontweight='bold', y=1.01)
for row, cls in enumerate(CLASSES):
    cls_dir = os.path.join(DATASET_DIR, cls)
    fnames  = sorted(os.listdir(cls_dir))[:8]
    for col, fname in enumerate(fnames):
        ax = axes[row, col]
        img = Image.open(os.path.join(cls_dir, fname)).convert('RGB')
        ax.imshow(img)
        ax.axis('off')
        if col == 0:
            ax.set_ylabel(cls.capitalize(), fontsize=9, fontweight='bold',
                          rotation=0, labelpad=55, va='center')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/01_dataset_preview.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 01_dataset_preview.png")

# ─────────────────────────────────────────────
# 4. KNN – VARIASI k & METRIK JARAK
# ─────────────────────────────────────────────
print("\n[4] Eksperimen KNN ...")

K_VALUES  = [1, 3, 5, 7, 9, 11]
METRICS   = ['euclidean', 'manhattan', 'minkowski']
knn_results = {}   # (k, metric) -> dict

for metric in METRICS:
    for k in K_VALUES:
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric,
                                   p=3 if metric=='minkowski' else 2)
        t0  = time.time()
        knn.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = knn.predict(X_test)
        inf_time = time.time() - t0

        acc = accuracy_score(y_test, y_pred)
        pre = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1  = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        cv_scores = cross_val_score(knn, X_scaled, y, cv=StratifiedKFold(5),
                                    scoring='accuracy')
        knn_results[(k, metric)] = {
            'acc': acc, 'pre': pre, 'rec': rec, 'f1': f1,
            'train_time': train_time, 'inf_time': inf_time,
            'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
            'y_pred': y_pred,
        }
        print(f"  KNN k={k:2d} [{metric:10s}] → Acc={acc:.4f} | CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

# ── Plot: k vs Accuracy per metrik ──
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
fig.suptitle("KNN – Pengaruh k terhadap Akurasi (per Metrik Jarak)", fontsize=13, fontweight='bold')
colors = ['#E63946','#2A9D8F','#457B9D']
for ax, (metric, color) in zip(axes, zip(METRICS, colors)):
    cv_means = [knn_results[(k, metric)]['cv_mean'] for k in K_VALUES]
    cv_stds  = [knn_results[(k, metric)]['cv_std']  for k in K_VALUES]
    test_acc = [knn_results[(k, metric)]['acc']      for k in K_VALUES]
    ax.errorbar(K_VALUES, cv_means, yerr=cv_stds, marker='o', color=color,
                capsize=4, label='CV Mean ± Std', linewidth=2)
    ax.plot(K_VALUES, test_acc, '--s', color=color, alpha=0.65, label='Test Acc')
    ax.axvline(K_VALUES[np.argmax(cv_means)], color='gray', linestyle=':', alpha=0.7)
    ax.set_title(metric.capitalize(), fontweight='bold')
    ax.set_xlabel('Nilai k'); ax.set_ylabel('Accuracy'); ax.set_xticks(K_VALUES)
    ax.legend(fontsize=8); ax.set_ylim(0.5, 1.05)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/02_knn_k_vs_accuracy.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 02_knn_k_vs_accuracy.png")

# ─────────────────────────────────────────────
# 5. SVM – VARIASI KERNEL, C, GAMMA
# ─────────────────────────────────────────────
print("\n[5] Eksperimen SVM ...")

svm_configs = [
    {'kernel': 'linear',  'C': 0.1}, {'kernel': 'linear',  'C': 1},
    {'kernel': 'linear',  'C': 10},  {'kernel': 'linear',  'C': 100},
    {'kernel': 'poly',    'C': 1,   'degree': 3, 'gamma': 'scale'},
    {'kernel': 'poly',    'C': 10,  'degree': 3, 'gamma': 'scale'},
    {'kernel': 'rbf',     'C': 1,   'gamma': 0.001},
    {'kernel': 'rbf',     'C': 1,   'gamma': 0.01},
    {'kernel': 'rbf',     'C': 10,  'gamma': 0.01},
    {'kernel': 'rbf',     'C': 10,  'gamma': 0.1},
    {'kernel': 'rbf',     'C': 100, 'gamma': 0.01},
    {'kernel': 'rbf',     'C': 100, 'gamma': 0.1},
    {'kernel': 'rbf', 'C': 1, 'gamma': 1},
    {'kernel': 'rbf', 'C': 10, 'gamma': 1},
    {'kernel': 'rbf', 'C': 100, 'gamma': 1},
]

svm_results = {}
for cfg in svm_configs:
    key = str(cfg)
    svm = SVC(**cfg, probability=True, random_state=42)
    t0  = time.time()
    svm.fit(X_train, y_train)
    train_time = time.time() - t0
    t0 = time.time()
    y_pred = svm.predict(X_test)
    inf_time = time.time() - t0

    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1  = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cv_scores = cross_val_score(svm, X_scaled, y, cv=StratifiedKFold(5), scoring='accuracy')

    svm_results[key] = {
        'cfg': cfg, 'acc': acc, 'pre': pre, 'rec': rec, 'f1': f1,
        'train_time': train_time, 'inf_time': inf_time,
        'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        'y_pred': y_pred, 'model': svm,
    }
    lbl = f"{cfg['kernel']} C={cfg.get('C')} γ={cfg.get('gamma','–')}"
    print(f"  SVM [{lbl:35s}] → Acc={acc:.4f} | CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")

# ── Plot: SVM kernel comparison heatmap (RBF C vs gamma) ──
C_vals     = [0.1, 1, 10, 100]
gamma_vals = [0.001, 0.01, 0.1, 1]

rbf_matrix = np.zeros((len(C_vals), len(gamma_vals)))
for ci, C in enumerate(C_vals):
    for gi, g in enumerate(gamma_vals):
        svm_tmp = SVC(kernel='rbf', C=C, gamma=g, probability=False, random_state=42)
        sc = cross_val_score(svm_tmp, X_scaled, y, cv=StratifiedKFold(5), scoring='accuracy')
        rbf_matrix[ci, gi] = sc.mean()

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(rbf_matrix, cmap='YlOrRd', aspect='auto', vmin=0.5, vmax=1.0)
ax.set_xticks(range(len(gamma_vals))); ax.set_xticklabels(gamma_vals)
ax.set_yticks(range(len(C_vals)));     ax.set_yticklabels(C_vals)
ax.set_xlabel('Gamma', fontweight='bold')
ax.set_ylabel('C', fontweight='bold')
ax.set_title('SVM RBF – CV Accuracy (C vs Gamma)', fontweight='bold')
plt.colorbar(im, ax=ax, label='CV Accuracy')
for ci in range(len(C_vals)):
    for gi in range(len(gamma_vals)):
        ax.text(gi, ci, f"{rbf_matrix[ci,gi]:.3f}", ha='center', va='center',
                fontsize=9, color='black' if rbf_matrix[ci,gi] < 0.85 else 'white')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/03_svm_rbf_heatmap.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 03_svm_rbf_heatmap.png")

# ─────────────────────────────────────────────
# 6. PILIH MODEL TERBAIK
# ─────────────────────────────────────────────
best_knn_key = max(knn_results, key=lambda k: knn_results[k]['cv_mean'])
best_svm_key = max(svm_results, key=lambda k: svm_results[k]['cv_mean'])
bk = knn_results[best_knn_key]
bs = svm_results[best_svm_key]

print(f"\n[6] Model Terbaik:")
print(f"  KNN: k={best_knn_key[0]}, metric={best_knn_key[1]} → CV={bk['cv_mean']:.4f}")
print(f"  SVM: {best_svm_key[:60]} → CV={bs['cv_mean']:.4f}")

best_knn = KNeighborsClassifier(n_neighbors=best_knn_key[0],
                                 metric=best_knn_key[1])
best_knn.fit(X_train, y_train)
best_svm = bs['model']

# ─────────────────────────────────────────────
# 7. CONFUSION MATRIX
# ─────────────────────────────────────────────
print("\n[7] Confusion matrix ...")

def plot_cm(y_true, y_pred, title, ax, cmap='Blues'):
    cm = confusion_matrix(y_true, y_pred)
    im = ax.imshow(cm, cmap=cmap, aspect='auto')
    ax.set_xticks(range(5)); ax.set_xticklabels([c[:3].upper() for c in CLASSES], fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels([c[:3].upper() for c in CLASSES], fontsize=8)
    ax.set_xlabel('Predicted', fontsize=9); ax.set_ylabel('Actual', fontsize=9)
    ax.set_title(title, fontweight='bold', fontsize=10)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    color='white' if cm[i,j] > cm.max()/2 else 'black', fontsize=9)
    return im

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
fig.suptitle("Confusion Matrix – KNN vs SVM (Terbaik)", fontsize=13, fontweight='bold')
y_pred_knn = best_knn.predict(X_test)
y_pred_svm = best_svm.predict(X_test)
plot_cm(y_test, y_pred_knn, f"KNN (k={best_knn_key[0]}, {best_knn_key[1]})", axes[0], 'Blues')
plot_cm(y_test, y_pred_svm, f"SVM ({bs['cfg']['kernel'].upper()} C={bs['cfg'].get('C')})", axes[1], 'Oranges')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/04_confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 04_confusion_matrix.png")

# ─────────────────────────────────────────────
# 8. ROC CURVE (One-vs-Rest)
# ─────────────────────────────────────────────
print("\n[8] ROC Curve ...")

y_bin = label_binarize(y_test, classes=list(range(5)))

def get_roc(model, X_t):
    y_score = model.predict_proba(X_t)
    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(5):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    return fpr, tpr, roc_auc

knn_proba_model = KNeighborsClassifier(n_neighbors=best_knn_key[0], metric=best_knn_key[1])
knn_proba_model.fit(X_train, y_train)
fpr_k, tpr_k, auc_k = get_roc(knn_proba_model, X_test)
fpr_s, tpr_s, auc_s = get_roc(best_svm, X_test)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("ROC Curve – One-vs-Rest (KNN vs SVM)", fontsize=13, fontweight='bold')
for ax, (fpr_d, tpr_d, auc_d, title) in zip(axes, [
    (fpr_k, tpr_k, auc_k, f"KNN k={best_knn_key[0]}"),
    (fpr_s, tpr_s, auc_s, f"SVM {bs['cfg']['kernel'].upper()}")
]):
    for i, (cls, col) in enumerate(zip(CLASSES, PALETTE)):
        ax.plot(fpr_d[i], tpr_d[i], color=col, lw=2,
                label=f"{cls} (AUC={auc_d[i]:.3f})")
    ax.plot([0,1],[0,1],'--', color='gray', alpha=0.6, label='Random')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title(title, fontweight='bold')
    ax.legend(fontsize=7.5, loc='lower right')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/05_roc_curve.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 05_roc_curve.png")

# ─────────────────────────────────────────────
# 9. LEARNING CURVE
# ─────────────────────────────────────────────
print("\n[9] Learning curve ...")

def plot_lc(estimator, title, ax, color):
    train_sizes, train_scores, val_scores = learning_curve(
        estimator, X_scaled, y, cv=StratifiedKFold(5),
        train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy', n_jobs=-1
    )
    tm, ts = train_scores.mean(1), train_scores.std(1)
    vm, vs = val_scores.mean(1),   val_scores.std(1)
    ax.fill_between(train_sizes, tm-ts, tm+ts, alpha=0.15, color=color)
    ax.fill_between(train_sizes, vm-vs, vm+vs, alpha=0.15, color='gray')
    ax.plot(train_sizes, tm, 'o-', color=color,  label='Train', lw=2)
    ax.plot(train_sizes, vm, 's--', color='gray', label='Validation', lw=2)
    ax.set_xlabel('Jumlah Sampel Training'); ax.set_ylabel('Accuracy')
    ax.set_title(title, fontweight='bold'); ax.legend(fontsize=8)
    ax.set_ylim(0.4, 1.05)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Learning Curve – KNN vs SVM", fontsize=13, fontweight='bold')
plot_lc(KNeighborsClassifier(n_neighbors=best_knn_key[0], metric=best_knn_key[1]),
        f"KNN (k={best_knn_key[0]}, {best_knn_key[1]})", axes[0], '#457B9D')
plot_lc(SVC(**bs['cfg'], probability=False, random_state=42),
        f"SVM ({bs['cfg']['kernel'].upper()} C={bs['cfg'].get('C')})", axes[1], '#E63946')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/06_learning_curve.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 06_learning_curve.png")

# ─────────────────────────────────────────────
# 10. DECISION BOUNDARY (PCA 2D)
# ─────────────────────────────────────────────
print("\n[10] Decision boundary (PCA 2D) ...")

pca = PCA(n_components=2, random_state=42)
X2d = pca.fit_transform(X_scaled)
X2d_tr, X2d_te, y2d_tr, y2d_te = train_test_split(
    X2d, y, test_size=0.25, random_state=42, stratify=y
)

def plot_boundary(clf, X_tr, y_tr, X_te, y_te, title, ax):
    clf.fit(X_tr, y_tr)
    h = 0.25
    x_min, x_max = X_tr[:,0].min()-1, X_tr[:,0].max()+1
    y_min, y_max = X_tr[:,1].min()-1, X_tr[:,1].max()+1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                          np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    cmap_bg = ListedColormap(['#FFDAD6','#D6E8F4','#C8EDE9','#FDF4D8','#FDE8D2'])
    cmap_pt = ListedColormap(PALETTE)
    ax.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_bg, levels=[-0.5,0.5,1.5,2.5,3.5,4.5])
    sc = ax.scatter(X_te[:,0], X_te[:,1], c=y_te, cmap=cmap_pt,
                    edgecolors='black', s=45, lw=0.5, zorder=3)
    acc = accuracy_score(y_te, clf.predict(X_te))
    ax.set_title(f"{title}\nTest Acc={acc:.3f}", fontweight='bold', fontsize=9)
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    patches = [mpatches.Patch(color=PALETTE[i], label=CLASSES[i]) for i in range(5)]
    ax.legend(handles=patches, fontsize=7, loc='upper right')

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Decision Boundary pada Ruang PCA 2D", fontsize=13, fontweight='bold')
plot_boundary(KNeighborsClassifier(n_neighbors=best_knn_key[0], metric=best_knn_key[1]),
              X2d_tr, y2d_tr, X2d_te, y2d_te, f"KNN (k={best_knn_key[0]})", axes[0])
plot_boundary(SVC(**{k:v for k,v in bs['cfg'].items()}, probability=False, random_state=42),
              X2d_tr, y2d_tr, X2d_te, y2d_te,
              f"SVM ({bs['cfg']['kernel'].upper()} C={bs['cfg'].get('C')})", axes[1])
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/07_decision_boundary.png', dpi=120, bbox_inches='tight')
plt.close()
print("  Tersimpan: 07_decision_boundary.png")

# ─────────────────────────────────────────────
# 11. HYPERPARAMETER TUNING GridSearchCV
# ─────────────────────────────────────────────
print("\n[11] GridSearchCV Hyperparameter Tuning ...")

cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_knn = {'n_neighbors': K_VALUES, 'metric': METRICS}
gs_knn = GridSearchCV(KNeighborsClassifier(), param_knn,
                      cv=cv_strat, scoring='accuracy', n_jobs=-1)
gs_knn.fit(X_scaled, y)

param_svm = {'C': [0.1, 1, 10, 100],
             'kernel': ['linear', 'rbf'],
             'gamma': ['scale', 0.001, 0.01, 0.1]}
gs_svm = GridSearchCV(SVC(probability=False, random_state=42), param_svm,
                      cv=cv_strat, scoring='accuracy', n_jobs=-1)
gs_svm.fit(X_scaled, y)

print(f"  GridSearch KNN terbaik: {gs_knn.best_params_} → {gs_knn.best_score_:.4f}")
print(f"  GridSearch SVM terbaik: {gs_svm.best_params_} → {gs_svm.best_score_:.4f}")

# ─────────────────────────────────────────────
# 12. EVALUASI KOMPREHENSIF & LAPORAN
# ─────────────────────────────────────────────
print("\n[12] Evaluasi komprehensif ...")

final_knn = gs_knn.best_estimator_
final_svm = gs_svm.best_estimator_
final_knn.fit(X_train, y_train)
final_svm.fit(X_train, y_train)

def timed_predict(model, X):
    t0 = time.time(); p = model.predict(X); return p, time.time()-t0

def timed_fit(model, X, y):
    t0 = time.time(); model.fit(X, y); return time.time()-t0

tt_knn = timed_fit(final_knn, X_train, y_train)
tt_svm = timed_fit(final_svm, X_train, y_train)
yp_knn, it_knn = timed_predict(final_knn, X_test)
yp_svm, it_svm = timed_predict(final_svm, X_test)

def metrics(yt, yp):
    return {
        'acc': accuracy_score(yt, yp),
        'pre': precision_score(yt, yp, average='weighted', zero_division=0),
        'rec': recall_score(yt, yp, average='weighted', zero_division=0),
        'f1' : f1_score(yt, yp, average='weighted', zero_division=0),
    }

mk = metrics(y_test, yp_knn)
ms = metrics(y_test, yp_svm)

print(f"\n  ──── Hasil Akhir ────")
print(f"  {'Metric':<12}  {'KNN':>8}  {'SVM':>8}")
for key in ['acc','pre','rec','f1']:
    print(f"  {key.upper():<12}  {mk[key]:>8.4f}  {ms[key]:>8.4f}")
print(f"  {'Train Time':<12}  {tt_knn:>7.3f}s  {tt_svm:>7.3f}s")
print(f"  {'Infer Time':<12}  {it_knn*1000:>6.2f}ms  {it_svm*1000:>6.2f}ms")

# ─────────────────────────────────────────────
# 13. RINGKASAN VISUAL AKHIR
# ─────────────────────────────────────────────
print("\n[13] Membuat ringkasan visual ...")

fig = plt.figure(figsize=(16, 11))
fig.patch.set_facecolor('#F0F2F5')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

ax1 = fig.add_subplot(gs[0, :2])
ax2 = fig.add_subplot(gs[0, 2])
ax3 = fig.add_subplot(gs[1, 0])
ax4 = fig.add_subplot(gs[1, 1])
ax5 = fig.add_subplot(gs[1, 2])
for ax in [ax1,ax2,ax3,ax4,ax5]: ax.set_facecolor('#F0F2F5')

# ── 13a. Bar chart semua metrik KNN vs SVM ──
metric_names = ['Accuracy','Precision','Recall','F1-Score']
knn_vals = [mk['acc'], mk['pre'], mk['rec'], mk['f1']]
svm_vals = [ms['acc'], ms['pre'], ms['rec'], ms['f1']]
x = np.arange(len(metric_names))
w = 0.35
bars1 = ax1.bar(x-w/2, knn_vals, w, label='KNN', color='#457B9D', alpha=0.88)
bars2 = ax1.bar(x+w/2, svm_vals, w, label='SVM', color='#E63946', alpha=0.88)
ax1.set_xticks(x); ax1.set_xticklabels(metric_names)
ax1.set_ylim(0, 1.15); ax1.set_ylabel('Score'); ax1.legend()
ax1.set_title('Perbandingan Metrik Evaluasi: KNN vs SVM', fontweight='bold')
for bar in bars1:
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
             f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=8)
for bar in bars2:
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02,
             f"{bar.get_height():.3f}", ha='center', va='bottom', fontsize=8)

# ── 13b. Waktu training vs inference ──
cats = ['Train Time (s)', 'Inference (ms)']
knn_t = [tt_knn, it_knn*1000]
svm_t = [tt_svm, it_svm*1000]
x2 = np.arange(2)
ax2.bar(x2-0.2, knn_t, 0.38, label='KNN', color='#457B9D', alpha=0.88)
ax2.bar(x2+0.2, svm_t, 0.38, label='SVM', color='#E63946', alpha=0.88)
ax2.set_xticks(x2); ax2.set_xticklabels(cats, fontsize=8)
ax2.set_title('Waktu Training & Inference', fontweight='bold'); ax2.legend()

# ── 13c. K vs CV accuracy (best metric) ──
best_met = best_knn_key[1]
cv_vals  = [knn_results[(k, best_met)]['cv_mean'] for k in K_VALUES]
ax3.plot(K_VALUES, cv_vals, 'o-', color='#457B9D', lw=2.5, markersize=7)
ax3.axvline(best_knn_key[0], color='gray', ls=':', alpha=0.7)
ax3.set_xticks(K_VALUES); ax3.set_xlabel('k'); ax3.set_ylabel('CV Accuracy')
ax3.set_title(f'KNN: k vs Accuracy ({best_met})', fontweight='bold')
ax3.set_ylim(0.5, 1.05)

# ── 13d. Per-kelas F1 comparison ──
f1_knn = f1_score(y_test, yp_knn, average=None, zero_division=0)
f1_svm = f1_score(y_test, yp_svm, average=None, zero_division=0)
x3 = np.arange(5)
ax4.bar(x3-0.2, f1_knn, 0.38, label='KNN', color='#457B9D', alpha=0.88)
ax4.bar(x3+0.2, f1_svm, 0.38, label='SVM', color='#E63946', alpha=0.88)
ax4.set_xticks(x3); ax4.set_xticklabels([c[:3].upper() for c in CLASSES])
ax4.set_ylim(0, 1.15); ax4.set_ylabel('F1-Score')
ax4.set_title('F1-Score per Kelas', fontweight='bold'); ax4.legend()

# ── 13e. Radar / spider chart ──
categories = ['Accuracy','Precision','Recall','F1','Speed\n(inv)']
N = len(categories)
vals_knn = [mk['acc'], mk['pre'], mk['rec'], mk['f1'],
            1 - min(it_knn/(it_knn+it_svm+1e-9), 0.99)]
vals_svm = [ms['acc'], ms['pre'], ms['rec'], ms['f1'],
            1 - min(it_svm/(it_knn+it_svm+1e-9), 0.99)]

angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]
vals_knn_plot = vals_knn + vals_knn[:1]
vals_svm_plot = vals_svm + vals_svm[:1]

ax5.remove()
ax5 = fig.add_subplot(gs[1, 2], polar=True)
ax5.set_facecolor('#F0F2F5')
ax5.plot(angles, vals_knn_plot, 'o-', color='#457B9D', lw=2, label='KNN')
ax5.fill(angles, vals_knn_plot, alpha=0.18, color='#457B9D')
ax5.plot(angles, vals_svm_plot, 's-', color='#E63946', lw=2, label='SVM')
ax5.fill(angles, vals_svm_plot, alpha=0.18, color='#E63946')
ax5.set_xticks(angles[:-1]); ax5.set_xticklabels(categories, fontsize=8)
ax5.set_ylim(0, 1); ax5.set_title('Radar Perbandingan', fontweight='bold', pad=15)
ax5.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8)

fig.suptitle("LAPORAN KOMPARASI KNN vs SVM – PENGENALAN OBJEK CITRA",
             fontsize=14, fontweight='bold', y=1.01)
plt.savefig(f'{OUTPUT_DIR}/08_ringkasan_evaluasi.png', dpi=130, bbox_inches='tight')
plt.close()
print("  Tersimpan: 08_ringkasan_evaluasi.png")

# ─────────────────────────────────────────────
# 14. CETAK LAPORAN TEKS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  LAPORAN AKHIR")
print("="*60)
print(f"\n  Dataset    : 5 kelas geometri ({', '.join(CLASSES)})")
print(f"               300 gambar (60 per kelas), 64×64 px")
print(f"  Fitur      : HOG (8 orientasi, 8×8 piksel) + Hu Moments")
print(f"               Dimensi total = {X.shape[1]}")
print(f"  Split      : 75% train ({len(X_train)}) / 25% test ({len(X_test)})")
print(f"  CV         : Stratified 5-Fold\n")

print(f"  ┌─────────────────────────────────────────────┐")
print(f"  │  KNN Terbaik (GridSearchCV)                  │")
print(f"  │  Params   : {gs_knn.best_params_}")
print(f"  │  CV Score : {gs_knn.best_score_:.4f}")
print(f"  │  Test Acc : {mk['acc']:.4f} | F1: {mk['f1']:.4f}")
print(f"  │  Train    : {tt_knn:.3f}s | Infer: {it_knn*1000:.2f}ms")
print(f"  └─────────────────────────────────────────────┘")
print(f"  ┌─────────────────────────────────────────────┐")
print(f"  │  SVM Terbaik (GridSearchCV)                  │")
print(f"  │  Params   : {gs_svm.best_params_}")
print(f"  │  CV Score : {gs_svm.best_score_:.4f}")
print(f"  │  Test Acc : {ms['acc']:.4f} | F1: {ms['f1']:.4f}")
print(f"  │  Train    : {tt_svm:.3f}s | Infer: {it_svm*1000:.2f}ms")
print(f"  └─────────────────────────────────────────────┘")

winner = "SVM" if ms['f1'] > mk['f1'] else "KNN"
print(f"\n  ✅ REKOMENDASI: {winner} lebih unggul untuk dataset ini")
print(f"     Trade-off:")
print(f"     • KNN lebih cepat training & mudah diinterpretasi")
print(f"     • SVM lebih robust terhadap dimensi tinggi & overfitting")
print(f"     • Untuk produksi dengan data besar → SVM dengan kernel RBF")
print(f"     • Untuk prototyping cepat → KNN dengan k=5 (Euclidean)")

print("\n" + "="*60)
print("  Semua output tersimpan di:", OUTPUT_DIR)
print("  File: 01_dataset_preview.png")
print("        02_knn_k_vs_accuracy.png")
print("        03_svm_rbf_heatmap.png")
print("        04_confusion_matrix.png")
print("        05_roc_curve.png")
print("        06_learning_curve.png")
print("        07_decision_boundary.png")
print("        08_ringkasan_evaluasi.png")
print("="*60)
