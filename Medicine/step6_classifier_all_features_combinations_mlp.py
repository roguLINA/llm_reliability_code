# %%
# =============================================================================
# PREPARE LABELLED DATA 
# =============================================================================

import pandas as pd
import json

import argparse

parser = argparse.ArgumentParser(description="Classifier training on all feature combinations (XGBoost)")
parser.add_argument("--model_name", type=str, required=True, help="HuggingFace model name, e.g. Qwen/Qwen3-8B")
args = parser.parse_args()

MODEL_NAME = args.model_name

path_to_data = f"./results/eval/{MODEL_NAME.split('/')[-1]}/"


with open(path_to_data + "evaluation_results.json", 'r') as f:
    data = json.load(f)

df = pd.json_normalize(data)
df_unlabelled = pd.read_pickle(path_to_data + "expert_student_ans.pkl")

df_merged = df.merge(df_unlabelled, left_on="task_num", right_on="taskNum", how="inner")
print(
    df_merged.shape[0] == df.shape[0] == df_unlabelled.shape[0], 
    df_merged.shape[1] == df.shape[1] + df_unlabelled.shape[1],
)
df_success = df_merged[(df_merged["success"] == True) & (~df_merged["evaluation.is_correct"].isna())]

# =============================================================================
# CONFIGURATION
# =============================================================================

DEVICE_IDX = 3

import os
import torch
import random

import numpy as np

def fix_seeds(seed_value: int = 42, device: str = "cpu") -> None:
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != "cpu":
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

device = f"cuda:{DEVICE_IDX}"
fix_seeds(123, device)

import pickle

from copy import deepcopy
from scipy import stats as scipy_stats
from tqdm import tqdm, trange

from torch.utils.data import Dataset, DataLoader

import sys

parent_dir = "../s-conf-main" # os.path.join(os.path.dirname(os.getcwd()), 's-conf-main')
sys.path.append(parent_dir)

from util import generate, extraction, switch, utils, visualisation

# !pip install seaborn

import seaborn as sns
import matplotlib.pyplot as plt

plt.rc('font', size=22)          # controls default text sizes
plt.rc('axes', titlesize=16)     # fontsize of the axes title
plt.rc('axes', labelsize=16)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=16)    # fontsize of the tick labels
plt.rc('ytick', labelsize=16)    # fontsize of the tick labels
plt.rc('legend', fontsize=16)    # legend fontsize
plt.rc('figure', titlesize=22)   # fontsize of the figure title

path_to_clf_exp = f"./results/classifier_all_features_combinations_mlp_1_blocks/{MODEL_NAME.split('/')[-1]}"

if not os.path.exists(path_to_clf_exp):
    os.makedirs(path_to_clf_exp)

if not os.path.exists(os.path.join(path_to_clf_exp, "models")):
    os.makedirs(os.path.join(path_to_clf_exp, "models"))

if not os.path.exists(os.path.join(path_to_clf_exp, "ckpts")):
    os.makedirs(os.path.join(path_to_clf_exp, "ckpts"))
    
if not os.path.exists(os.path.join(path_to_clf_exp, "logs")):
    os.makedirs(os.path.join(path_to_clf_exp, "logs"))


DTYPE = torch.bfloat16 if any(
    k in MODEL_NAME.lower() for k in ("medgemma", "qwen3", "qwen/qwen3")
) else torch.float16

from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login

login(token="YOUR TOKEN")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token
    tok.pad_token_id = tok.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=DTYPE,
    device_map=device,
)
model = model.to(device)
model.eval()

RES_PATH   = f"./results/calibrator/{MODEL_NAME.split('/')[-1]}/"
tokens_path = sorted(os.listdir(RES_PATH))

# nrows, ncols = 2, 4

token_thresholds = {}
token_bounds = {}
token_directions = {}

# fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(24, 12))

for i, file in tqdm(enumerate(tokens_path)): #[:nrows*ncols])):
    token = int(file.split('.pkl')[0].split('_')[-1])

    calibrator_contents = utils.loadpickle(os.path.join(RES_PATH, file))

    token_directions[token] = calibrator_contents['direction']
    token_thresholds[token] = calibrator_contents['alg2']['rejection_ths']
    token_bounds[token] = calibrator_contents['alg2']['adj_low_bound_accepts']
    
    # ax[i // ncols, i % ncols].set_title(f"Token = {token}")
    # ax[i // ncols, i % ncols].plot(token_thresholds[token], token_bounds[token])
    # ax[i // ncols, i % ncols].set_xlabel("Token thresholds")
    # ax[i // ncols, i % ncols].set_ylabel("Token bounds")

def get_measures(token_sequence, token_bounds, token_thresholds, token_directions, el_features):
    measured_confidence = []
    measured_scores = []

    for j, token in enumerate(token_sequence):
        if token in token_bounds:
            score = torch.matmul(
                el_features[j].half(),
                token_directions[token].half().cpu(),
            ).item()

            conf = switch.scores_to_bound(
                token_thresholds[token], 
                token_bounds[token], 
                [score]
            )[0]

            measured_confidence.append(conf)
            measured_scores.append(score)
        else:
            measured_confidence.append(np.nan)
            measured_scores.append(np.nan)

    return np.array(measured_confidence), np.array(measured_scores)

def process_one_example(row, model, tok=None, **calibrator_kwargs):
    if "features" not in row.index:
        assert tok is not None, "!!! Provide tokenizer via `tok` param, not it is None !!!"
        locations = [
            ('lm_head', 'in'),
        ]
        layer_indices = []
        extraction_params = {
            'model': model,
            'tok': tok,
            'layer_indices': layer_indices,
            'locations': locations,
            'extra_pad': 0,
            'batch_size': 1,
            'final_only': False,
            'return_logits': False,
            'verbose': False,
            'device': model.device,
        }
        row["token_sequences"] = tok.encode(row["student_text"])
        row["features"] = extraction.cache_tok_features(
                tok_sequences=[row["token_sequences"]],
                **extraction_params,
            )['lm_head-in'][0] # torch.Tensor
        
    with torch.no_grad():
        row["logits"] = model.lm_head(row["features"].to(device)) # torch.Tensor

    row["softmaxes"] = generate.find_topk(
        model=None, feats=None, logits=row["logits"], top_k=20,
    )[1][:, 0] # torch.Tensor
    
    raw_entropy = generate.calculate_entropy(row["logits"]).detach().float().cpu().numpy().tolist()
    row["entropies"] = np.array([np.nan] + raw_entropy[:-1]) # numpy.ndarray
    
    conf, _ = get_measures(
        token_sequence=row["token_sequences"], 
        token_bounds=calibrator_kwargs["token_bounds"], 
        token_thresholds=calibrator_kwargs["token_thresholds"], 
        token_directions=calibrator_kwargs["token_directions"], 
        el_features=row["features"],
    ) # numpy.ndarray
    valid_conf = conf[~np.isnan(conf)]
    valid_conf_tensor = torch.tensor(valid_conf)
    row["measured_confidence"] = conf # numpy.ndarray
    entropy_soft = generate.calculate_entropy(
        row["softmaxes"]
    ).detach().float().cpu().numpy() # numpy.ndarray
    entropy_prob = generate.calculate_entropy(
        valid_conf_tensor
    ).detach().float().cpu().numpy() # numpy.ndarray

    geomean = lambda x: np.exp(np.nanmean(np.log(np.clip(x, 1e-10, None)))) 

    ans = {
        "mean(entr)": np.nanmean(row["entropies"]).item(),
        "mean(soft)": np.nanmean(row["softmaxes"].detach().float().cpu().numpy()).item(),
        "mean(prob)": np.nanmean(row["measured_confidence"]).item(),
        "std(entr)": np.nanstd(row["entropies"]).item(),
        "std(soft)": np.nanstd(row["softmaxes"].detach().float().cpu().numpy()).item(),
        "std(prob)": np.nanstd(row["measured_confidence"]).item(),
        "PCC": scipy_stats.pearsonr(
            row["entropies"][1:len(valid_conf) + 1], 
            valid_conf,
        )[0].item(),
        "SCC": scipy_stats.spearmanr(
            row["entropies"][1:len(valid_conf) + 1], 
            valid_conf,
        )[0].item(),
        "entropy(soft)": entropy_soft.item(),
        "entropy(prob)": entropy_prob.item(),
        "PP(soft)": np.exp(entropy_soft).item(),
        "PP(prob)": np.exp(entropy_prob).item(),
        ##########################################################
        "geomean(soft)": geomean(row["softmaxes"].detach().float().cpu().numpy()).item(),
        "geomean(prob)": geomean(row["measured_confidence"]).item(),
        "geomean(entr)": geomean(row["entropies"]).item(),
        ##########################################################
        "Y": int(row["evaluation.is_correct"]),
    }
    return ans

df_for_classifier = []
for i, row in tqdm(df_success.iterrows()):
    row_ans = process_one_example(
        row, 
        model, 
        tok=tok, 
        token_bounds=token_bounds, 
        token_thresholds=token_thresholds, 
        token_directions=token_directions,
    )
    df_for_classifier.append(row_ans)

df_for_classifier = pd.DataFrame(df_for_classifier)


df_for_classifier.to_pickle(
    os.path.join(path_to_clf_exp, "df_for_classifier.pkl")
)
df_for_classifier = pd.read_pickle(
    os.path.join(path_to_clf_exp, "df_for_classifier.pkl")
)

# =============================================================================
# TRAIN AND TEST CLASSIFIER 
# =============================================================================

# !pip install xgboost openpyxl

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedKFold, 
    train_test_split,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    roc_auc_score, 
    average_precision_score,
)
import xgboost

import torch.nn as nn

N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS)

class ClfTensorDS(Dataset):
    """Wrapper for list[(src,tgt)] coming from load_conditional()."""
    def __init__(self, X, y): 
        self.X = X
        self.y = y
        
    def __len__(self): return len(self.y)
    def __getitem__(self, i): 
        return (
            self.X[i],
            self.y[i],
        )

def collate_clf(batch):
    s, t = zip(*batch)
    return s, t

class MLPBlock(nn.Module):
    """One residual block: Linear → LeakyReLU → Dropout → Linear → LeakyReLU + skip."""
    def __init__(self, dims: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dims, dims),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
            nn.Linear(dims, dims),
            nn.LeakyReLU(0.1),
        )
        self.dropout = nn.Dropout(dropout)
 
    def forward(self, x):
        return self.dropout(x + self.block(x))


class MLP(nn.Module):
    """
    Binary classifier with residual blocks.
 
    Parameters
    ----------
    num_features : int   — number of input features
    hidden_dim   : int   — width of all hidden layers (default 128)
    n_blocks     : int   — number of residual blocks (sweep 1–6 to find sweet spot)
    dropout      : float — dropout rate inside each block
 
    Output: scalar logit (use BCEWithLogitsLoss during training,
            torch.sigmoid() to get probabilities at inference).
    """
    def __init__(self, num_features: int, hidden_dim: int = 128,
                 n_blocks: int = 3, dropout: float = 0.2):
        super().__init__()
        self.n_blocks = n_blocks
 
        self.input_proj = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            *[MLPBlock(hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_dim // 2, 1),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.input_proj(x))).squeeze(1)

def get_scaled_data(X_train, X_test, X_val=None, exp_info=""):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train) 
    
    scaler_path = os.path.join(path_to_clf_exp, "models", f"scaler{exp_info}.pkl")
    if not os.path.exists(scaler_path):
        with open(scaler_path,'wb') as f:
            pickle.dump(scaler, f)
    
    X_test_scaled = scaler.transform(X_test) 
    returns = {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
    }
    if X_val is not None:
        X_val_scaled = scaler.transform(X_val) 
        returns["X_val"] = X_val_scaled
        
    return returns

def prepare_dataloaders(train, test, collate_clf, val=None):
    X_train, y_train = train
    X_test, y_test = test
    train_ds, test_ds = ClfTensorDS(X_train, y_train.reshape(-1, 1)), ClfTensorDS(X_test, y_test.reshape(-1, 1))
    train_dl = DataLoader(
        train_ds,
        batch_size=64,
        shuffle=True,
        collate_fn=collate_clf,
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=64,
        shuffle=False,
        collate_fn=collate_clf,
    )
    returns = {
        "train_dl": train_dl,
        "test_dl": test_dl,
    }
    if val is not None:
        X_val, y_val = val
        val_ds = ClfTensorDS(X_val, y_val.reshape(-1, 1))
        val_dl = DataLoader(
            val_ds,
            batch_size=64,
            shuffle=False,
            collate_fn=collate_clf,
        )
        returns["val_dl"] = val_dl
            
    return returns

def _batch_to_tensors(data, device):
    inputs, labels = data
    inputs = torch.tensor(np.vstack(inputs)).float().to(device)
    labels = torch.tensor(np.vstack(labels)).float().to(device)
    if inputs.ndim == 1:
        inputs = inputs.unsqueeze(-1)
    return inputs, labels

def train_one_epoch(clf, loss_function, opt, train_dl): 
    clf.train(True)
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    for i, data in enumerate(train_dl, 1):
        inputs, labels = _batch_to_tensors(data, device)
        
        opt.zero_grad()
        outputs = clf(inputs)
        loss = loss_function(outputs, labels.flatten())
        loss.backward()
        opt.step()

        running_loss += loss.item()
        
        preds = (outputs.detach() > 0).long().cpu().numpy()
        all_preds.extend(preds.flatten())
        all_labels.extend(labels.flatten().cpu().numpy())
    
    running_loss /= i
    running_acc = (np.array(all_preds) == np.array(all_labels)).mean()
    train_f1 = f1_score(all_labels, all_preds)
    
    return clf, opt, running_loss, running_acc, train_f1

@torch.no_grad()
def eval_classifier(clf, loss_function, test_dl):
    clf.eval()
    test_running_loss = 0.0
    all_preds, all_labels = [], []
    
    # with torch.no_grad():
    for i_test, test_data in enumerate(test_dl, 1):
        test_inputs, test_labels = _batch_to_tensors(test_data, device)
        
        test_outputs = clf(test_inputs)  # shape: [batch]
        test_loss = loss_function(test_outputs, test_labels.flatten())
        test_running_loss += test_loss.item()
        
        preds = (test_outputs > 0).long().cpu().numpy()  # sigmoid > 0.5 equals logit > 0
        all_preds.extend(preds.flatten())
        all_labels.extend(test_labels.flatten().cpu().numpy())
    
    test_running_loss /= i_test
    test_running_acc = (np.array(all_preds) == np.array(all_labels)).mean()
    test_f1 = f1_score(all_labels, all_preds)
    
    return clf, test_running_loss, test_running_acc, test_f1

@torch.no_grad()
def predict_proba_dl(clf, dl) -> np.ndarray:
    """Return sigmoid probabilities for the positive class."""
    clf.eval()
    probs = []
    for data in dl:
        inputs, _ = _batch_to_tensors(data, device)
        probs.append(torch.sigmoid(clf(inputs)).cpu().numpy())
    return np.concatenate(probs)

def plot_losses_accuracies(losses, accs, path_to_save, f1s=None):
    n_cols = 2 if f1s is None else 3
    fig, ax = plt.subplots(1, n_cols, figsize=(12*n_cols, 8))

    for data_type in losses.keys():
        ax[0].plot(losses[data_type], label=data_type)
        ax[1].plot(accs[data_type], label=data_type)
        if n_cols == 3:
            ax[2].plot(f1s[data_type], label=data_type)
        
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("BCE loss")
    ax[0].legend();
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Accuracy")
    ax[1].legend();
    if n_cols == 3:
        ax[2].set_xlabel("Epoch")
        ax[2].set_ylabel("F1-score")
        ax[2].legend();

    plt.savefig(
        path_to_save, dpi=300, bbox_inches="tight",
    )
    plt.close();

class EarlyStopping:
    """
    Monitors a *higher-is-better* metric (e.g. val F1).
    Saves the best checkpoint and sets early_stop=True after `patience` epochs
    without improvement.
    """
    def __init__(self, patience=10, delta=1e-4, path="checkpoint.pt", verbose=False):
        self.patience   = patience
        self.delta      = delta
        self.path       = path
        self.verbose    = verbose
        self.counter    = 0
        self.best_score = None
        self.early_stop = False
 
    def __call__(self, score: float, model: nn.Module):
        if np.isnan(score):
            return
        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score
            torch.save(model.state_dict(), self.path)
            if self.verbose:
                print(f"  ↑ val F1 improved to {score:.4f} – checkpoint saved")
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
 
    def load_best(self, model: nn.Module):
        model.load_state_dict(torch.load(self.path, map_location="cpu"))
        return model

def _compute_metrics_dict(y_true, proba, suffix: str) -> dict:
    """Helper: compute the four scalar metrics for a given split."""
    # print(f"Probas range = ({proba.min()}, {proba.max()})")
    pred = (proba > 0.5).astype(int)
    return {
        f"Accuracy{suffix}": accuracy_score(y_true, pred),
        f"F1{suffix}":       f1_score(y_true, pred, zero_division=0),
        f"ROC_AUC{suffix}":  roc_auc_score(y_true, proba),
        f"PR_AUC{suffix}":   average_precision_score(y_true, proba),
    }

def train_test_clf(X, y, skf, clf_template, return_classifier=False, clf_type="classic", exp_name=None, verbose=False, epochs=100):
    metrics = []

    if return_classifier:
        clfs = []

    for fold_i, (train_index, test_index) in enumerate(skf.split(X, y)):
        X_train_fold, y_train_fold = X[train_index], y[train_index] # will be divided into train and validation
        X_test_fold, y_test_fold = X[test_index], y[test_index]

        clf = deepcopy(clf_template)
        
        if clf_type == "classic":
            if "logistic" in str(clf).lower():
                scaled_data = get_scaled_data(X_train=X_train_fold, X_test=X_test_fold, X_val=None, exp_info=f"_{exp_name}_fold_{fold_i}")
                X_train, X_test = scaled_data["X_train"], scaled_data["X_test"]

            else:
                X_train = deepcopy(X_train_fold)
                X_test = deepcopy(X_test_fold)
            
            n_ones  = int(y_train_fold.sum())
            n_zeros = int((y_train_fold == 0).sum())
            
            if "xgb" in str(clf).lower():
                clf.set_params(scale_pos_weight=n_zeros / n_ones)
            else:
                clf.set_params(class_weight={0: n_ones / n_zeros, 1: 1}) 

            clf.fit(X_train, y_train_fold)
            proba_train = clf.predict_proba(X_train)[:, 1]
            proba_test = clf.predict_proba(X_test)[:, 1]

            with open(os.path.join(path_to_clf_exp, "models", f"{str(clf).split('(')[0]}_{exp_name}_fold_{fold_i}.pkl"), 'wb') as file:
                pickle.dump(clf, file)

        else:
            X_train, X_val, y_train, y_val = train_test_split(X_train_fold, y_train_fold, test_size=0.2, random_state=123, stratify=y_train_fold)
            scaled_data = get_scaled_data(X_train=X_train, X_test=X_test_fold, X_val=X_val, exp_info=f"_{exp_name}_fold_{fold_i}")
            X_train, X_val, X_test = scaled_data["X_train"], scaled_data["X_val"], scaled_data["X_test"]

            with open(os.path.join(path_to_clf_exp, "models", f"scaler_{exp_name}_fold_{fold_i}.pkl"), 'rb') as file:
                scaler = pickle.load(file)

            X_train_fold_scaled = scaler.transform(X_train_fold)

            # DataLoader with faster settings
            dataloaders = prepare_dataloaders(train=[X_train, y_train], val=[X_val, y_val], test=[X_test, y_test_fold], collate_clf=collate_clf)
            train_dl, val_dl, test_dl = dataloaders["train_dl"], dataloaders["val_dl"], dataloaders["test_dl"]
            train_fold_dl = DataLoader(
                ClfTensorDS(X_train_fold_scaled, y_train_fold.reshape(-1, 1)),
                batch_size=64,
                shuffle=False,
                collate_fn=collate_clf,
            )
            n_ones  = int(y_train.sum())
            n_zeros = int((y_train == 0).sum())
            loss_function = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([n_zeros / n_ones], dtype=torch.float32).to(device)
            ) 
            opt = torch.optim.AdamW(
                clf.parameters(),
                lr=1e-3,
                weight_decay=1e-4,  # mild L2 regularization, replaces heavy dropout
            ) 
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode='max',      # maximizing F1, not minimizing loss
                patience=5,
                factor=0.5,
            )
            early_stopping = EarlyStopping(
                patience=7, 
                verbose=False, 
                delta=1e-4, 
                path=os.path.join(path_to_clf_exp, "ckpts", f"{str(clf).split('(')[0]}_n_blockss_{clf.n_blocks}_epochs_{epochs}_{exp_name}_fold_{fold_i}.pt"), 
                # trace_func=print,
            )
            train_losses, val_losses = [], []
            train_acc, val_acc = [], []
            train_f1, val_f1 = [], []
            for epoch in range(epochs):  
                clf, opt, running_loss, running_acc, running_f1 = train_one_epoch(clf, loss_function, opt, train_dl)
                train_losses.append(running_loss)
                train_acc.append(running_acc)
                train_f1.append(running_f1)
                if verbose:
                    print(f'[Epoch {epoch + 1}] train loss: {running_loss:.3f} train acc: {running_acc:.3f}')

                clf, val_running_loss, val_running_acc, val_running_f1 = eval_classifier(clf, loss_function, val_dl)
                val_losses.append(val_running_loss)
                val_acc.append(val_running_acc)
                val_f1.append(val_running_f1)
                if verbose:
                    print(' ' * len(f'[Epoch {epoch + 1}]'), f'test loss : {val_running_loss:.3f} test acc : {val_running_acc:.3f} test f1 : {val_running_f1:.3f}')
                
                scheduler.step(val_running_f1)
                early_stopping(val_running_f1, clf)
        
                if early_stopping.early_stop:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break
        
            plot_losses_accuracies(
                losses={
                    "Train": train_losses,
                    "Val": val_losses,
                },
                accs={
                    "Train": train_acc,
                    "Val": val_acc,
                },
                f1s={
                    "Train": train_f1,
                    "Val": val_f1,
                },
                path_to_save=os.path.join(path_to_clf_exp, "logs", f"{str(clf).split('(')[0]}_n_linear_layers_{clf.n_blocks}_epochs_{epochs}_{exp_name}_fold_{fold_i}.png")
            )
            clf = early_stopping.load_best(clf).to(device)
            clf.eval()
            proba_train = predict_proba_dl(clf, train_fold_dl)
            proba_test = predict_proba_dl(clf, test_dl)

        if return_classifier:
            clfs.append(clf)

        row = {"fold": fold_i} 
        row.update(_compute_metrics_dict(y_train_fold, proba_train, "_train"))
        row.update(_compute_metrics_dict(y_test_fold,  proba_test, "_test"))
        metrics.append(row)
    
    metrics = pd.DataFrame(metrics)
    if return_classifier:
        return metrics, clfs
    return metrics

def whole_training_testing(data, features_to_consider, target_col, n_iters, clf_dict, stratification, exp_name, verbose, epochs):
    X, y = data[features_to_consider].values, data[target_col].values

    ans_df = pd.DataFrame()
    for iter in trange(n_iters):
        for clf_name, (clf_template, clf_type) in clf_dict.items():
            metrics = train_test_clf(
                X=X, y=y, 
                skf=stratification, 
                clf_template=clf_template, 
                return_classifier=False, 
                clf_type=clf_type,
                exp_name=exp_name+f"_iter_{iter}",
                verbose=verbose,
                epochs=epochs,
            )
            metrics["classifier"] = clf_name
            metrics["exp_name"] = exp_name+f"_iter_{iter}"
            metrics["fold"] = np.arange(N_SPLITS).tolist() * (metrics.shape[0] // N_SPLITS)
            ans_df = pd.concat([ans_df, metrics])
    
    return ans_df

N_ITERS = 1
EPOCHS = 300
CLF_DICT = {
    # "XGBoost": (xgboost.XGBClassifier(random_state=123), "classic"), 
}
import itertools

ALL_FEATURES = [
    "mean(entr)", "mean(soft)", "mean(prob)",
    "std(entr)", "std(soft)", "std(prob)", 
    "PCC", "SCC", 
    "entropy(soft)", "entropy(prob)", 
    "PP(soft)", "PP(prob)",
    ##############################################################
    "geomean(soft)", "geomean(prob)", "geomean(entr)",
    ##############################################################
]
def all_subsets(features):
    """Yields every non-empty combination, from size 1 to len(features)."""
    for r in range(1, len(features) + 1):
        yield from itertools.combinations(features, r)
EXP_SETTINGS = {
    "+".join(combo): list(combo)
    for combo in all_subsets(ALL_FEATURES)
}
n_blocks = 1
from datetime import datetime

CHECKPOINT_PATH = os.path.join(path_to_clf_exp, "ckpts", "checkpoint.pkl")

# Resume from checkpoint if it exists
if os.path.exists(CHECKPOINT_PATH):
    with open(CHECKPOINT_PATH, "rb") as f:
        classifiers_results = pickle.load(f)
    print(f"Resumed from checkpoint: {len(classifiers_results)}/{len(EXP_SETTINGS)} experiments already done.")
else:
    classifiers_results = dict()
for exp_name, considered_features in tqdm(EXP_SETTINGS.items(), desc="Experiments"):
    if exp_name in classifiers_results:
        continue  # skip already completed experiments
    print(exp_name)
    # for n_blocks in np.arange(1, 4):
    CLF_DICT[f"MLP_{n_blocks}_blocks"] = (
        MLP(num_features=len(considered_features), n_blocks=n_blocks).to(device), 
        "NN",
    )
    safe_exp = exp_name.replace("(", "_").replace(")", "").replace("+", "-")
    classifiers_results[exp_name] = whole_training_testing(
        data=df_for_classifier, 
        features_to_consider=considered_features, 
        target_col="Y", 
        n_iters=N_ITERS, 
        clf_dict=CLF_DICT, 
        stratification=skf,
        exp_name=safe_exp,
        verbose=False, 
        epochs=EPOCHS,
    )
    # Save checkpoint after every experiment
    with open(CHECKPOINT_PATH, "wb") as f:
        pickle.dump(classifiers_results, f)

GENERAL_FILES_NAME = (
    f"{MODEL_NAME.split('/')[-1]}__{datetime.now()}"
    .replace(" ", "_")
    .replace(":", "-")  # colons are problematic in filenames
)
# Save as a single combined DataFrame (much faster than 28672 sheets)
combined = []
for exp_name, df in classifiers_results.items():
    df = df.copy()
    df["experiment"] = exp_name
    combined.append(df)

combined_df = pd.concat(combined, ignore_index=True)

xlsx_path = os.path.join(path_to_clf_exp, f"{GENERAL_FILES_NAME}.xlsx")
combined_df.to_excel(xlsx_path, index=False)
print(f"Saved Excel to: {xlsx_path}")

# Also save as parquet for fast reloading
parquet_path = os.path.join(path_to_clf_exp, f"{GENERAL_FILES_NAME}.parquet")
combined_df.to_parquet(parquet_path, index=False)
print(f"Saved parquet to: {parquet_path}")

print("Done!!!")




