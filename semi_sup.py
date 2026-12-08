"""
Semi-supervised Twi Toxicity Detection via Pseudo-labeling and Consistency Training with AfroXLMR
"""

import os, re, sys, math, time, copy, json, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve,
    f1_score, accuracy_score, roc_auc_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

warnings.filterwarnings("ignore")

try:
    from umap import UMAP;   HAS_UMAP   = True
except ImportError:           HAS_UMAP   = False

try:
    from openai import OpenAI; HAS_OPENAI = True
except ImportError:             HAS_OPENAI = False

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
CFG = dict(
    data_path        = "/content/drive/MyDrive/Mabel/toxicity.csv",
    unlabelled_csv   = None,
    save_dir         = "/content/drive/MyDrive/Mabel/twi_outputs",
    best_model_dir   = "/content/drive/MyDrive/Mabel/twi_outputs/best_model",

    text_col         = "Twi",
    label_col        = "LABEL",
    pos_label        = "toxic",
    label_names      = ["Non-Toxic", "Toxic"],
    num_classes      = 2,

    models = {
        "mBERT":     "google-bert/bert-base-multilingual-cased",
        "AfroXLMR":  "Davlan/afro-xlmr-base",
        "AfriBERTa": "castorini/afriberta_base",
    },
    primary_model    = "AfroXLMR",

    model_lr = {
        "mBERT":     2e-5,
        "AfroXLMR":  2e-5,
        "AfriBERTa": 2e-5,
    },

    max_len          = 128,
    batch_size       = 16,
    epochs_sup       = 10,
    epochs_ssl       = 5,
    lr               = 2e-5,
    warmup_ratio     = 0.15,
    weight_decay     = 0.01,
    grad_accum_steps = 2,
    seed             = 42,

    pseudo_threshold = 0.92,
    consistency_alpha= 0.5,

    al_initial_size  = 200,
    al_query_size    = 100,
    al_rounds        = 5,

    efficiency_sizes = [50, 100, 200, 400, 800, 1200],

    val_frac         = 0.10,
    test_frac        = 0.15,

    openai_api_key   = os.environ.get("OPENAI_API_KEY", ""),
    gpt_model        = "gpt-4o-mini",
    gpt_few_shot_n   = 5,
    gpt_max_eval     = 200,

    device           = "cuda" if torch.cuda.is_available() else "cpu",
)

random.seed(CFG["seed"]); np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
if CFG["device"] == "cuda":
    torch.cuda.manual_seed_all(CFG["seed"])

os.makedirs(CFG["save_dir"],       exist_ok=True)
os.makedirs(CFG["best_model_dir"], exist_ok=True)

print(f"[TWI-TOX] Device : {CFG['device']}")
if CFG["device"] == "cuda":
    print(f"          GPU    : {torch.cuda.get_device_name(0)}")
if not CFG["openai_api_key"]:
    print("[TWI-TOX] NOTE: OPENAI_API_KEY not set — GPT-4 section will be skipped.")
else:
    print("[TWI-TOX] OpenAI API key detected")
print(f"[TWI-TOX] Per-model LRs: { {k:v for k,v in CFG['model_lr'].items()} }")

LABEL_NAMES = CFG["label_names"]
N_CLS       = CFG["num_classes"]

# ── SSL result key names include backbone so legend is self-documenting ────────
_PRIMARY = CFG["primary_model"]   # "AfroXLMR"
_PL_KEY  = f"PseudoLabel ({_PRIMARY})"     # "PseudoLabel (AfroXLMR)"
_CT_KEY  = f"Consistency ({_PRIMARY})"     # "Consistency (AfroXLMR)"

# ══════════════════════════════════════════════════════════════════════════════
#  VISUAL THEME
# ══════════════════════════════════════════════════════════════════════════════
PAL = dict(
    bg      = "#07090f",
    surface = "#0f1623",
    border  = "#1e2d45",
    text    = "#e4eaf4",
    muted   = "#7a90b0",
    green   = "#22d3a5",
    red     = "#f5455c",
    blue    = "#3b82f6",
    amber   = "#f59e0b",
    purple  = "#a855f7",
    pink    = "#ec4899",
    teal    = "#06b6d4",
)

CLASS_COLORS = [PAL["green"], PAL["red"]]

# ── Six maximally-distinct colors on dark (#07090f) background ────────────────
#
#   Method                  Hue family    Hex        Why distinct
#   ──────────────────────  ───────────   ─────────  ───────────────────────
#   mBERT                   Blue          #3b82f6    cool mid-blue
#   AfroXLMR                Amber/gold    #f59e0b    warm yellow-orange
#   AfriBERTa               Teal-green    #22d3a5    cool green
#   PseudoLabel (AfroXLMR)  Crimson-red   #e11d48    warm red — far from amber
#   Consistency (AfroXLMR)  Soft violet   #c084fc    purple — not in any above
#   GPT-4                   Yellow        #facc15    bright lime-yellow — not blue
#
MODEL_COLORS = {
    #  Method                  Hex        Hue family        Notes
    #  ──────────────────────  ─────────  ────────────────  ──────────────────────────────
    "mBERT":                  "#3b82f6",  # vivid blue      cool primary
    "AfroXLMR":               "#f59e0b",  # amber / gold    warm yellow-orange
    "AfriBERTa":              "#22d3a5",  # teal-green      cool green
    _PL_KEY:                  "#e11d48",  # crimson-red     warm red  — far from amber
    _CT_KEY:                  "#c084fc",  # soft violet     purple    — not in any above
    "GPT-4":                  "#ec4899",  # hot pink        pink      — restored, clearly different from amber
    # legacy / fallback keys
    "PseudoLabel":            "#e11d48",
    "Consistency":            "#c084fc",
    "Supervised":             "#64748b",
    "Combined SSL":           "#fb923c",
}

TWI_CMAP = LinearSegmentedColormap.from_list(
    "twi", ["#07090f","#0c2240","#1d4ed8","#0ea5e9","#22d3a5","#f59e0b"], N=256)

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.facecolor":   PAL["surface"],
    "figure.facecolor": PAL["bg"],
    "axes.edgecolor":   PAL["border"],
    "axes.labelcolor":  PAL["muted"],
    "xtick.color":      PAL["muted"],
    "ytick.color":      PAL["muted"],
    "text.color":       PAL["text"],
    "grid.color":       PAL["border"],
    "grid.alpha":       0.6,
    "axes.grid":        True,
    "axes.axisbelow":   True,
})

def _fig(w=12, h=6):
    fig = plt.figure(figsize=(w, h))
    fig.patch.set_facecolor(PAL["bg"])
    return fig

def _ax_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PAL["surface"])
    for sp in ax.spines.values(): sp.set_edgecolor(PAL["border"])
    if title:  ax.set_title(title,  color=PAL["text"], fontweight="bold", fontsize=11, pad=10)
    if xlabel: ax.set_xlabel(xlabel, color=PAL["muted"])
    if ylabel: ax.set_ylabel(ylabel, color=PAL["muted"])

def _save(fname):
    path = os.path.join(CFG["save_dir"], fname)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PAL["bg"])
    plt.close()
    print(f"  [VIZ] saved -> {fname}")

# ══════════════════════════════════════════════════════════════════════════════
#  BEST MODEL SAVING
# ══════════════════════════════════════════════════════════════════════════════

def save_best_model_for_deployment(model, tokenizer, model_name, hf_id,
                                    metrics, method, cfg):
    save_dir = cfg["best_model_dir"]
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    info = {
        "model_name":  model_name,
        "hf_id":       hf_id,
        "method":      method,
        "label_names": cfg["label_names"],
        "max_len":     cfg["max_len"],
        "accuracy":    float(metrics.get("accuracy",   0)),
        "macro_f1":    float(metrics.get("macro_f1",   0)),
        "auc":         float(metrics.get("auc",        0)),
        "toxic_f1":    float(metrics.get("toxic_f1",   0)),
        "toxic_prec":  float(metrics.get("toxic_prec", 0)),
        "toxic_rec":   float(metrics.get("toxic_rec",  0)),
        "saved_at":    time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(save_dir, "deployment_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"\n[DEPLOY] Best model saved : {save_dir}")
    print(f"[DEPLOY] Model            : {model_name} via {method}")
    print(f"[DEPLOY] Macro-F1={metrics.get('macro_f1',0):.4f}  "
          f"AUC={metrics.get('auc',0):.4f}")
    return save_dir

# ══════════════════════════════════════════════════════════════════════════════
#  DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset(cfg):
    df = pd.read_csv(cfg["data_path"])
    df["label_int"] = (df[cfg["label_col"]].str.strip() == cfg["pos_label"]).astype(int)
    df = df.rename(columns={cfg["text_col"]: "text"})
    df["text"] = df["text"].fillna("").str.strip()
    df = df[df["text"] != ""].reset_index(drop=True)
    print(f"\n[DATA] Loaded {len(df):,} | "
          f"Non-toxic:{(df['label_int']==0).sum():,}  "
          f"Toxic:{(df['label_int']==1).sum():,}")
    return df[["text","label_int"]].rename(columns={"label_int":"label"})

def make_splits(df, cfg):
    df_tv, df_test = train_test_split(df, test_size=cfg["test_frac"],
                                       stratify=df["label"], random_state=cfg["seed"])
    df_train, df_val = train_test_split(
        df_tv, test_size=cfg["val_frac"]/(1-cfg["test_frac"]),
        stratify=df_tv["label"], random_state=cfg["seed"])
    print(f"[DATA] Train={len(df_train):,}  Val={len(df_val):,}  Test={len(df_test):,}")
    return (df_train.reset_index(drop=True),
            df_val.reset_index(drop=True),
            df_test.reset_index(drop=True))

def make_unlabelled(df, extra_csv=None, n_synth=3000, seed=99):
    if extra_csv and Path(extra_csv).exists():
        raw = pd.read_csv(extra_csv); col = raw.columns[0]
        texts = raw[col].dropna().str.strip().tolist()
        print(f"[DATA] Unlabelled: {len(texts):,} from {extra_csv}"); return texts
    rng = random.Random(seed); base = df["text"].tolist()
    synth = [twi_augment(rng.choice(base), rng) for _ in range(n_synth)]
    print(f"[DATA] Unlabelled: {len(synth):,} synthesised"); return synth

# ══════════════════════════════════════════════════════════════════════════════
#  AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

_TWI_DIACRITICS = set("\u025b\u0254")

def _is_twi_word(w):
    return any(c in _TWI_DIACRITICS for c in w.lower())

def twi_augment(text, rng=None):
    if rng is None: rng = random
    words = text.split()
    if len(words) <= 2: return text
    op = rng.choice(["delete","swap","identity","identity"])
    if op == "delete":
        deletable = [i for i,w in enumerate(words) if not _is_twi_word(w)]
        if deletable:
            idx = rng.choice(deletable); words = words[:idx]+words[idx+1:]
    elif op == "swap" and len(words) >= 4:
        ordinary = [i for i,w in enumerate(words) if not _is_twi_word(w)]
        if len(ordinary) >= 2:
            i,j = rng.sample(ordinary,2); words[i],words[j] = words[j],words[i]
    return " ".join(words)

# ══════════════════════════════════════════════════════════════════════════════
#  DATASETS
# ══════════════════════════════════════════════════════════════════════════════

class TwiDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts=list(texts); self.labels=list(labels) if labels is not None else None
        self.tok=tokenizer; self.max_len=max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc=self.tok(self.texts[idx], max_length=self.max_len,
                     padding="max_length", truncation=True, return_tensors="pt")
        item={k:v.squeeze(0) for k,v in enc.items()}
        if self.labels is not None:
            item["labels"]=torch.tensor(self.labels[idx], dtype=torch.long)
        return item

class TwiConsistencyDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len):
        self.texts=list(texts); self.tok=tokenizer; self.max_len=max_len
    def __len__(self): return len(self.texts)
    def _enc(self, text):
        enc=self.tok(text, max_length=self.max_len, padding="max_length",
                     truncation=True, return_tensors="pt")
        return {k:v.squeeze(0) for k,v in enc.items()}
    def __getitem__(self, idx):
        t=self.texts[idx]; return self._enc(t), self._enc(twi_augment(t))

def make_loader(df_or_texts, labels, tokenizer, cfg, shuffle=False):
    ds=TwiDataset(
        df_or_texts["text"].tolist() if isinstance(df_or_texts,pd.DataFrame)
        else df_or_texts, labels, tokenizer, cfg["max_len"])
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=shuffle,
                      pin_memory=(cfg["device"]=="cuda"), num_workers=0)

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def load_model(hf_id, num_classes, device):
    tok=AutoTokenizer.from_pretrained(hf_id)
    model=AutoModelForSequenceClassification.from_pretrained(
        hf_id, num_labels=num_classes, ignore_mismatched_sizes=True).to(device)
    return tok, model

def load_tokenizer_only(hf_id):
    return AutoTokenizer.from_pretrained(hf_id)

def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def get_opt_sched(model, steps_per_epoch, epochs, cfg):
    total=steps_per_epoch*epochs; warmup=int(total*cfg["warmup_ratio"])
    opt=torch.optim.AdamW(
        [{"params":[p for n,p in model.named_parameters()
                    if "bias" not in n and "LayerNorm" not in n],
          "weight_decay":cfg["weight_decay"]},
         {"params":[p for n,p in model.named_parameters()
                    if "bias" in n or "LayerNorm" in n],
          "weight_decay":0.0}], lr=cfg["lr"])
    return opt, get_cosine_schedule_with_warmup(opt, warmup, total)

# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def _train_epoch(model, loader, criterion, opt, sched, device, grad_accum=1):
    model.train(); tot_loss,preds_l,labs_l=0.,[],[]
    opt.zero_grad()
    for step,batch in enumerate(loader):
        batch={k:v.to(device) for k,v in batch.items()}; labels=batch.pop("labels")
        out=model(**batch); loss=criterion(out.logits,labels)/grad_accum
        loss.backward()
        if (step+1)%grad_accum==0 or (step+1)==len(loader):
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step(); sched.step(); opt.zero_grad()
        tot_loss+=loss.item()*grad_accum
        preds_l.extend(out.logits.argmax(-1).cpu().numpy())
        labs_l.extend(labels.cpu().numpy())
    return tot_loss/len(loader), preds_l, labs_l

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); criterion=nn.CrossEntropyLoss()
    tot,preds_l,labs_l,probs_l=0.,[],[],[]
    for batch in loader:
        batch={k:v.to(device) for k,v in batch.items()}; labels=batch.pop("labels")
        out=model(**batch); tot+=criterion(out.logits,labels).item()
        probs_l.extend(F.softmax(out.logits,-1).cpu().numpy())
        preds_l.extend(out.logits.argmax(-1).cpu().numpy())
        labs_l.extend(labels.cpu().numpy())
    return tot/len(loader), np.array(preds_l), np.array(labs_l), np.array(probs_l)

def train_supervised(model, tr_loader, vl_loader, epochs, cfg,
                     lr_scale=1.0, tag=""):
    device=cfg["device"]; criterion=nn.CrossEntropyLoss()
    ga=cfg.get("grad_accum_steps",1); eff_steps=math.ceil(len(tr_loader)/ga)
    opt,sched=get_opt_sched(model,eff_steps,epochs,{**cfg,"lr":cfg["lr"]*lr_scale})
    history=dict(tr_loss=[],vl_loss=[],tr_f1=[],vl_f1=[],lr=[])
    best_f1=0.0; best_state=copy.deepcopy(model.state_dict()); t0=time.time()
    for ep in range(1,epochs+1):
        tr_loss,tr_pred,tr_lab=_train_epoch(
            model,tr_loader,criterion,opt,sched,device,grad_accum=ga)
        vl_loss,vl_pred,vl_lab,_=evaluate(model,vl_loader,device)
        tr_f1=f1_score(tr_lab,tr_pred,average="macro",zero_division=0)
        vl_f1=f1_score(vl_lab,vl_pred,average="macro",zero_division=0)
        history["tr_loss"].append(tr_loss); history["vl_loss"].append(vl_loss)
        history["tr_f1"].append(tr_f1);    history["vl_f1"].append(vl_f1)
        history["lr"].append(sched.get_last_lr()[0])
        bar="X"*int(20*ep/epochs)
        print(f"\r  {tag:28s} [{bar:<20s}] Ep{ep:2d}/{epochs} "
              f"Tr-F1={tr_f1:.3f} Vl-F1={vl_f1:.3f} ({time.time()-t0:.0f}s)",
              end="", flush=True)
        if vl_f1>best_f1: best_f1=vl_f1; best_state=copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    print(f"  best val Macro-F1 = {best_f1:.4f}")
    return model, history

# ══════════════════════════════════════════════════════════════════════════════
#  SEMI-SUPERVISED
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def pseudo_label_pool(model, texts, tokenizer, cfg):
    model.eval()
    ds=TwiDataset(texts,None,tokenizer,cfg["max_len"])
    ld=DataLoader(ds,batch_size=cfg["batch_size"]*2,shuffle=False,num_workers=0)
    all_probs=[]
    for batch in ld:
        batch={k:v.to(cfg["device"]) for k,v in batch.items()}
        all_probs.extend(F.softmax(model(**batch).logits,-1).cpu().numpy())
    probs=np.array(all_probs); confs=probs.max(1); preds=probs.argmax(1)
    mask=confs>=cfg["pseudo_threshold"]; n_kept=mask.sum()
    print(f"\n  [PseudoLabel] kept {n_kept}/{len(texts)} "
          f"avg_conf={confs[mask].mean():.3f}")
    return np.array(texts)[mask].tolist(), preds[mask].tolist(), confs[mask].tolist(), n_kept

def train_pseudo_label(hf_id, df_train, df_val, unlabelled_texts, cfg):
    model_lr=cfg["model_lr"].get(cfg["primary_model"],cfg["lr"])
    local_cfg={**cfg,"lr":model_lr}
    tok,model=load_model(hf_id,cfg["num_classes"],cfg["device"])
    tr_ld=make_loader(df_train,df_train["label"].tolist(),tok,cfg,True)
    vl_ld=make_loader(df_val,df_val["label"].tolist(),tok,cfg)
    model,hist=train_supervised(model,tr_ld,vl_ld,cfg["epochs_sup"],
                                local_cfg,tag="PseudoLabel-WarmUp")
    p_texts,p_labs,p_confs,n_kept=pseudo_label_pool(model,unlabelled_texts,tok,cfg)
    all_texts=df_train["text"].tolist()+p_texts
    all_labels=df_train["label"].tolist()+p_labs
    comb_df=pd.DataFrame({"text":all_texts,"label":all_labels})
    ctr_ld=make_loader(comb_df,all_labels,tok,cfg,True)
    model,hist2=train_supervised(model,ctr_ld,vl_ld,cfg["epochs_ssl"],
                                 local_cfg,lr_scale=0.5,tag="PseudoLabel-SSL")
    for k in hist: hist[k]=hist[k]+hist2[k]
    return model,tok,hist,{"n_pseudo":int(n_kept),"confs":p_confs}

def train_consistency(hf_id, df_train, df_val, unlabelled_texts, cfg):
    model_lr=cfg["model_lr"].get(cfg["primary_model"],cfg["lr"])
    local_cfg={**cfg,"lr":model_lr}
    tok,model=load_model(hf_id,cfg["num_classes"],cfg["device"])
    device=cfg["device"]; alpha=cfg["consistency_alpha"]; ga=cfg.get("grad_accum_steps",1)
    lab_ds=TwiDataset(df_train["text"].tolist(),df_train["label"].tolist(),tok,cfg["max_len"])
    unlab_ds=TwiConsistencyDataset(unlabelled_texts,tok,cfg["max_len"])
    vl_ds=TwiDataset(df_val["text"].tolist(),df_val["label"].tolist(),tok,cfg["max_len"])
    lab_ld=DataLoader(lab_ds,batch_size=cfg["batch_size"],shuffle=True,drop_last=True,num_workers=0)
    unlab_ld=DataLoader(unlab_ds,batch_size=cfg["batch_size"],shuffle=True,drop_last=True,num_workers=0)
    vl_ld=DataLoader(vl_ds,batch_size=cfg["batch_size"],num_workers=0)
    total_ep=cfg["epochs_sup"]+cfg["epochs_ssl"]
    eff_steps=math.ceil(len(lab_ld)/ga)
    opt,sched=get_opt_sched(model,eff_steps,total_ep,local_cfg)
    sup_crit=nn.CrossEntropyLoss(); kld_crit=nn.KLDivLoss(reduction="batchmean")
    history=dict(tr_loss=[],vl_loss=[],tr_f1=[],vl_f1=[],lr=[])
    best_f1=0.0; best_state=copy.deepcopy(model.state_dict())
    for ep in range(1,total_ep+1):
        model.train(); tot_loss,preds_l,labs_l=0.,[],[]; ul_iter=iter(unlab_ld); opt.zero_grad()
        for step,batch in enumerate(lab_ld):
            batch={k:v.to(device) for k,v in batch.items()}; labels=batch.pop("labels")
            out_s=model(**batch); l_sup=sup_crit(out_s.logits,labels)
            try: orig_b,aug_b=next(ul_iter)
            except StopIteration: ul_iter=iter(unlab_ld); orig_b,aug_b=next(ul_iter)
            orig_b={k:v.to(device) for k,v in orig_b.items()}
            aug_b={k:v.to(device) for k,v in aug_b.items()}
            with torch.no_grad(): p_orig=F.softmax(model(**orig_b).logits,-1)
            p_aug=F.log_softmax(model(**aug_b).logits,-1)
            loss=(l_sup+alpha*kld_crit(p_aug,p_orig))/ga; loss.backward()
            if (step+1)%ga==0 or (step+1)==len(lab_ld):
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step(); sched.step(); opt.zero_grad()
            tot_loss+=loss.item()*ga
            preds_l.extend(out_s.logits.argmax(-1).cpu().numpy())
            labs_l.extend(labels.cpu().numpy())
        vl_loss,vl_pred,vl_lab,_=evaluate(model,vl_ld,device)
        tr_f1=f1_score(labs_l,preds_l,average="macro",zero_division=0)
        vl_f1=f1_score(vl_lab,vl_pred,average="macro",zero_division=0)
        history["tr_loss"].append(tot_loss/len(lab_ld)); history["vl_loss"].append(vl_loss)
        history["tr_f1"].append(tr_f1);   history["vl_f1"].append(vl_f1)
        history["lr"].append(sched.get_last_lr()[0])
        print(f"\r  Consistency ({_PRIMARY})       Ep{ep:2d}/{total_ep} "
              f"Tr-F1={tr_f1:.3f} Vl-F1={vl_f1:.3f}", end="", flush=True)
        if vl_f1>best_f1: best_f1,best_state=vl_f1,copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state); print(f"  best val Macro-F1={best_f1:.4f}")
    return model,tok,history

# ══════════════════════════════════════════════════════════════════════════════
#  ACTIVE LEARNING
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def uncertainty_scores(model, texts, tokenizer, cfg, strategy="margin"):
    model.eval()
    ds=TwiDataset(texts,None,tokenizer,cfg["max_len"])
    ld=DataLoader(ds,batch_size=cfg["batch_size"]*2,num_workers=0)
    all_probs=[]
    for batch in ld:
        batch={k:v.to(cfg["device"]) for k,v in batch.items()}
        all_probs.extend(F.softmax(model(**batch).logits,-1).cpu().numpy())
    probs=np.array(all_probs)
    if strategy=="least_confidence": return 1-probs.max(1)
    elif strategy=="margin":
        s=np.sort(probs,1)[:,::-1]; return 1-(s[:,0]-s[:,1])
    else: return -np.sum(probs*np.log(probs+1e-10),1)

def run_active_learning(hf_id, df_labelled, df_test_loader, tokenizer, cfg):
    all_idx=list(range(len(df_labelled))); random.shuffle(all_idx)
    lab_idx=all_idx[:cfg["al_initial_size"]]; pool_idx=all_idx[cfg["al_initial_size"]:]
    model_lr=cfg["model_lr"].get(cfg["primary_model"],cfg["lr"])
    al_cfg={**cfg,"lr":model_lr}; al_hist={"n_labelled":[],"macro_f1":[],"auc":[]}
    for rnd in range(cfg["al_rounds"]+1):
        _,model_al=load_model(hf_id,cfg["num_classes"],cfg["device"])
        sub=df_labelled.iloc[lab_idx]; val_size=max(20,len(lab_idx)//5)
        val_sub=sub.iloc[-val_size:]; train_sub=sub.iloc[:-val_size]
        tr_ld=make_loader(train_sub,train_sub["label"].tolist(),tokenizer,cfg,shuffle=True)
        vl_ld=make_loader(val_sub,val_sub["label"].tolist(),tokenizer,cfg)
        model_al,_=train_supervised(model_al,tr_ld,vl_ld,epochs=5,cfg=al_cfg,tag=f"AL-Rnd{rnd}")
        _,preds,labs,probs=evaluate(model_al,df_test_loader,cfg["device"])
        mf1=f1_score(labs,preds,average="macro",zero_division=0)
        auc_=_safe_auc(labs,probs[:,1])
        al_hist["n_labelled"].append(len(lab_idx)); al_hist["macro_f1"].append(mf1); al_hist["auc"].append(auc_)
        print(f"\n  [AL] Round {rnd} | n={len(lab_idx):4d} | Macro-F1={mf1:.4f} | AUC={auc_:.4f}")
        if rnd<cfg["al_rounds"] and len(pool_idx)>0:
            pool_texts=df_labelled.iloc[pool_idx]["text"].tolist()
            scores=uncertainty_scores(model_al,pool_texts,tokenizer,cfg)
            q=min(cfg["al_query_size"],len(pool_idx))
            top_pos=np.argsort(scores)[-q:]
            query_idx=[pool_idx[i] for i in top_pos]
            lab_idx+=query_idx; pool_idx=[i for i in pool_idx if i not in set(query_idx)]
        del model_al
    return al_hist

# ══════════════════════════════════════════════════════════════════════════════
#  GPT-4
# ══════════════════════════════════════════════════════════════════════════════

FEW_SHOT_PAIRS = [
    ("Medaase paa oo, Nyame nhyira wo","Non-Toxic"),
    ("Wo y\u025b onipa k\u025bk\u025b, w'adwene nni mu","Toxic"),
    ("Gyimii saa na wode k\u0254 wuo mu","Toxic"),
    ("Ghana y\u025b \u0254man pa, y\u025bn nyinaa b\u025by\u025b yie","Non-Toxic"),
    ("Hwan koraa na \u025bwoo saa aboa wei?","Toxic"),
]
SYS_PROMPT=(
    "You are an expert in Twi (spoken in Ghana) and content moderation. "
    "Classify the following Twi text as exactly one of: Non-Toxic or Toxic. "
    "Non-Toxic = everyday or positive language. "
    "Toxic = insults, slurs, dehumanising or hateful language. "
    "Reply with ONLY the label: Non-Toxic or Toxic."
)

def gpt4_predict(texts, cfg, label_names):
    if not cfg["openai_api_key"]: print("  [GPT-4] Skipped."); return None
    if not HAS_OPENAI: print("  [GPT-4] Skipped — openai not installed."); return None
    client=OpenAI(api_key=cfg["openai_api_key"])
    ex_str="\n".join([f"Text: {t}\nLabel: {l}" for t,l in FEW_SHOT_PAIRS])
    l2i={l.lower():i for i,l in enumerate(label_names)}; preds=[]
    cap=min(len(texts),cfg["gpt_max_eval"])
    print(f"  [GPT-4] Evaluating {cap} samples ...")
    for i,txt in enumerate(texts[:cap]):
        if i%50==0: print(f"  [GPT-4] {i}/{cap}...",end=" ",flush=True)
        try:
            r=client.chat.completions.create(
                model=cfg["gpt_model"],
                messages=[{"role":"system","content":SYS_PROMPT},
                          {"role":"user","content":f"Examples:\n{ex_str}\n\nNow classify:\nText: {txt}"}],
                temperature=0,max_tokens=6)
            raw=r.choices[0].message.content.strip().lower()
            if "toxic" in raw and "non" not in raw: preds.append(1)
            elif "non" in raw: preds.append(0)
            else: preds.append(l2i.get(raw,0))
        except Exception as e:
            print(f"\n  [GPT-4] Error sample {i}: {e}"); preds.append(0)
        time.sleep(0.12)
    print(f"\n  [GPT-4] Done — {len(preds)} predictions.")
    return np.array(preds)

# ══════════════════════════════════════════════════════════════════════════════
#  EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_cls(model, loader, device, max_n=800):
    model.eval(); embs,labs=[],[]
    for batch in loader:
        if len(embs)*loader.batch_size>=max_n: break
        b={k:v.to(device) for k,v in batch.items()}; y=b.pop("labels")
        out=model(**b,output_hidden_states=True)
        cls_v=out.hidden_states[-1][:,0,:].cpu().float().numpy()
        embs.extend(cls_v); labs.extend(y.cpu().numpy())
    return np.array(embs[:max_n]), np.array(labs[:max_n])

# ══════════════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════════════

def _safe_auc(y_true, probs_pos):
    if np.isnan(probs_pos).any() or np.isinf(probs_pos).any():
        print("  [WARN] AUC skipped — NaN/Inf"); return 0.0
    if len(np.unique(y_true))<2:
        print("  [WARN] AUC skipped — one class"); return 0.0
    return float(roc_auc_score(y_true,probs_pos))

def compute_metrics(y_true, y_pred, y_probs=None):
    report=classification_report(y_true,y_pred,target_names=LABEL_NAMES[:N_CLS],
                                  output_dict=True,zero_division=0)
    m={
        "accuracy":     accuracy_score(y_true,y_pred),
        "macro_f1":     f1_score(y_true,y_pred,average="macro",   zero_division=0),
        "weighted_f1":  f1_score(y_true,y_pred,average="weighted",zero_division=0),
        "toxic_f1":     report.get("Toxic",    {}).get("f1-score", 0),
        "nontoxic_f1":  report.get("Non-Toxic",{}).get("f1-score", 0),
        "toxic_prec":   report.get("Toxic",    {}).get("precision",0),
        "toxic_rec":    report.get("Toxic",    {}).get("recall",   0),
        "per_class_f1": [report.get(c,{}).get("f1-score",0) for c in LABEL_NAMES[:N_CLS]],
        "preds":y_pred,"labels":y_true,"probs":y_probs,"auc":0.0,
    }
    if y_probs is not None: m["auc"]=_safe_auc(y_true,y_probs[:,1])
    return m

# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════

def viz_01_class_distribution(df, save_dir):
    counts=df["label"].value_counts().sort_index()
    fig=_fig(9,5); ax=fig.add_subplot(111)
    _ax_style(ax,"Twi Toxicity Dataset - Class Distribution","","Count")
    bars=ax.bar(LABEL_NAMES[:N_CLS],counts.values,color=CLASS_COLORS,edgecolor=PAL["bg"],width=0.45)
    for bar,cnt in zip(bars,counts.values):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+12,
                f"{cnt:,}\n({cnt/len(df)*100:.1f}%)",ha="center",va="bottom",
                color=PAL["text"],fontsize=11,fontweight="bold")
    ax.set_ylim(0,counts.max()*1.25)
    ax.text(0.97,0.95,f"Total:{len(df):,}",transform=ax.transAxes,
            ha="right",va="top",color=PAL["muted"],fontsize=10)
    plt.tight_layout(); _save("01_class_distribution.png")

def viz_02_text_lengths(df, save_dir):
    df=df.copy(); df["wc"]=df["text"].str.split().str.len(); df["cc"]=df["text"].str.len()
    fig=_fig(14,5)
    fig.suptitle("Text Length Distribution by Class",color=PAL["text"],fontsize=13,fontweight="bold")
    ax1=fig.add_subplot(1,2,1); ax2=fig.add_subplot(1,2,2)
    for ax,col,xlabel in [(ax1,"wc","Word Count"),(ax2,"cc","Character Count")]:
        _ax_style(ax,xlabel=xlabel,ylabel="Frequency")
        for i,(lbl,col_c) in enumerate(zip(LABEL_NAMES[:N_CLS],CLASS_COLORS)):
            subset=df[df["label"]==i][col]
            ax.hist(subset,bins=25,color=col_c,alpha=0.70,edgecolor=PAL["bg"],label=lbl)
            ax.axvline(subset.mean(),color=col_c,lw=1.5,linestyle="--",alpha=0.9)
        ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"],fontsize=9)
    plt.tight_layout(); _save("02_text_lengths.png")

def viz_03_training_curves(histories):
    methods=list(histories.keys()); fig=_fig(16,6)
    fig.suptitle("Training Dynamics - All Methods",color=PAL["text"],fontsize=13,fontweight="bold")
    ax_l=fig.add_subplot(1,2,1); ax_f=fig.add_subplot(1,2,2)
    _ax_style(ax_l,"Validation Loss","Epoch","Loss")
    _ax_style(ax_f,"Validation Macro-F1","Epoch","Macro F1")
    for mth in methods:
        h=histories[mth]; ep=range(1,len(h["vl_loss"])+1)
        col=MODEL_COLORS.get(mth,"#aaa")
        ax_l.plot(ep,h["vl_loss"],color=col,lw=2,marker="o",markersize=3,label=mth)
        ax_f.plot(ep,h["vl_f1"], color=col,lw=2,marker="o",markersize=3,label=mth)
    for ax in [ax_l,ax_f]:
        ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"],fontsize=9)
    plt.tight_layout(); _save("03_training_curves.png")

def viz_04_confusion_matrix(y_true, y_pred, title, fname):
    cm=confusion_matrix(y_true,y_pred); cm_norm=cm.astype(float)/cm.sum(1,keepdims=True)
    fig,axes=plt.subplots(1,2,figsize=(14,5)); fig.patch.set_facecolor(PAL["bg"])
    fig.suptitle(f"Confusion Matrix - {title}",color=PAL["text"],fontsize=12,fontweight="bold")
    for ax,data,fmt,t in zip(axes,[cm,cm_norm],["d",".2f"],["Raw Counts","Normalised"]):
        ax.set_facecolor(PAL["surface"])
        sns.heatmap(data,annot=True,fmt=fmt,cmap=TWI_CMAP,
                    xticklabels=LABEL_NAMES[:N_CLS],yticklabels=LABEL_NAMES[:N_CLS],
                    linewidths=0.5,linecolor=PAL["border"],ax=ax,cbar_kws={"shrink":0.8})
        ax.set_title(t,color=PAL["text"],fontsize=10)
        ax.set_xlabel("Predicted",color=PAL["muted"]); ax.set_ylabel("True",color=PAL["muted"])
        ax.tick_params(colors=PAL["muted"])
    plt.tight_layout(); _save(fname)

def viz_05_roc_pr(y_true, y_probs, title, fname_prefix):
    if y_probs is None or np.isnan(y_probs).any():
        print(f"  [VIZ] Skipping ROC/PR - NaN"); return
    fpr,tpr,_=roc_curve(y_true,y_probs[:,1]); roc_auc=auc(fpr,tpr)
    prec,rec,_=precision_recall_curve(y_true,y_probs[:,1]); pr_auc=auc(rec,prec)
    fig,axes=plt.subplots(1,2,figsize=(13,5)); fig.patch.set_facecolor(PAL["bg"])
    fig.suptitle(f"ROC & PR - {title}",color=PAL["text"],fontsize=12,fontweight="bold")
    ax=axes[0]; _ax_style(ax,"ROC Curve","FPR","TPR")
    ax.plot(fpr,tpr,color=PAL["amber"],lw=2.2,label=f"AUC={roc_auc:.4f}")
    ax.fill_between(fpr,tpr,alpha=0.10,color=PAL["amber"])
    ax.plot([0,1],[0,1],color=PAL["muted"],lw=1,linestyle="--")
    ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"])
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    ax=axes[1]; _ax_style(ax,"Precision-Recall","Recall","Precision")
    ax.plot(rec,prec,color=PAL["pink"],lw=2.2,label=f"AUC-PR={pr_auc:.4f}")
    ax.fill_between(rec,prec,alpha=0.10,color=PAL["pink"])
    ax.axhline(y_true.mean(),color=PAL["muted"],lw=1,linestyle="--")
    ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"])
    ax.set_xlim([0,1]); ax.set_ylim([0,1.02])
    plt.tight_layout(); _save(f"{fname_prefix}.png")

def viz_06_per_class_f1(all_results):
    methods=list(all_results.keys()); x=np.arange(N_CLS); w=0.8/len(methods)
    fig=_fig(12,5); ax=fig.add_subplot(111)
    _ax_style(ax,"Per-Class F1 by Method","Class","F1 Score")
    for i,mth in enumerate(methods):
        pcf=all_results[mth].get("per_class_f1",[0]*N_CLS)
        bars=ax.bar(x+i*w,pcf,w,label=mth,color=MODEL_COLORS.get(mth,"#aaa"),
                    alpha=0.85,edgecolor=PAL["bg"])
        for bar,v in zip(bars,pcf):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.006,
                    f"{v:.3f}",ha="center",va="bottom",color=PAL["muted"],fontsize=7.5)
    ax.set_xticks(x+w*len(methods)/2)
    ax.set_xticklabels(LABEL_NAMES[:N_CLS],color=PAL["text"],fontsize=11)
    ax.set_ylim(0,1.12)
    ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"],fontsize=8)
    plt.tight_layout(); _save("06_per_class_f1.png")

def viz_07_model_comparison(all_results):
    methods=list(all_results.keys()); metrics=["accuracy","macro_f1","weighted_f1","auc"]
    m_lbls=["Accuracy","Macro F1","Weighted F1","ROC-AUC"]
    x=np.arange(len(methods)); w=0.20
    mc=[PAL["blue"],PAL["amber"],PAL["green"],PAL["pink"]]
    fig=_fig(16,6); ax=fig.add_subplot(111)
    _ax_style(ax,"Model Comparison - Test Set","Method","Score")
    for i,(m,col,lbl) in enumerate(zip(metrics,mc,m_lbls)):
        vals=[all_results[mth].get(m,0) for mth in methods]
        bars=ax.bar(x+i*w,vals,w,label=lbl,color=col,alpha=0.85,edgecolor=PAL["bg"])
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.005,
                    f"{v:.3f}",ha="center",va="bottom",color=PAL["text"],fontsize=7)
    ax.set_xticks(x+w*1.5)
    ax.set_xticklabels(methods,rotation=20,ha="right",color=PAL["text"],fontsize=9)
    ax.set_ylim(0,1.13)
    ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"])
    plt.tight_layout(); _save("07_model_comparison.png")

def viz_08_pseudo_label_conf(stats):
    confs=stats.get("confs",[]);
    if not confs: return
    fig=_fig(10,5); ax=fig.add_subplot(111)
    _ax_style(ax,"Pseudo-Label Confidence","Confidence Score","Count")
    ax.hist(confs,bins=30,color=MODEL_COLORS[_PL_KEY],edgecolor=PAL["bg"],alpha=0.85)
    ax.axvline(CFG["pseudo_threshold"],color=PAL["red"],lw=2,linestyle="--",
               label=f"Threshold={CFG['pseudo_threshold']}")
    ax.text(0.03,0.93,f"Accepted:{stats['n_pseudo']:,}",transform=ax.transAxes,
            color=PAL["text"],fontsize=11,fontweight="bold",va="top")
    ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"])
    plt.tight_layout(); _save("08_pseudo_label_confidence.png")

def viz_09_active_learning(al_hist):
    fig,axes=plt.subplots(1,2,figsize=(14,5)); fig.patch.set_facecolor(PAL["bg"])
    fig.suptitle("Active Learning - Performance vs Budget",color=PAL["text"],fontsize=13,fontweight="bold")
    for ax,key,ylabel,color in [(axes[0],"macro_f1","Macro F1",PAL["blue"]),
                                 (axes[1],"auc","ROC-AUC",PAL["amber"])]:
        _ax_style(ax,ylabel=ylabel,xlabel="Labelled Samples")
        n=al_hist["n_labelled"]; v=al_hist[key]
        ax.plot(n,v,color=color,lw=2.5,marker="D",markersize=8,
                markerfacecolor=PAL["red"],markeredgecolor=PAL["bg"])
        ax.fill_between(n,v,alpha=0.10,color=color)
        for ni,vi in zip(n,v): ax.text(ni,vi+0.008,f"{vi:.3f}",ha="center",color=PAL["muted"],fontsize=9)
        ax.set_ylim(0,1.05)
    plt.tight_layout(); _save("09_active_learning_curve.png")

def viz_10_label_efficiency(results_by_size):
    sizes=sorted(results_by_size.keys())
    f1s=[results_by_size[s]["macro_f1"] for s in sizes]
    aucs=[results_by_size[s].get("auc",0) for s in sizes]
    fig,axes=plt.subplots(1,2,figsize=(14,5)); fig.patch.set_facecolor(PAL["bg"])
    fig.suptitle("Label Efficiency - AfroXLMR Supervised",color=PAL["text"],fontsize=13,fontweight="bold")
    for ax,vals,col,lbl in [(axes[0],f1s,PAL["amber"],"Macro F1"),(axes[1],aucs,PAL["teal"],"ROC-AUC")]:
        _ax_style(ax,ylabel=lbl,xlabel="Training Samples")
        ax.plot(sizes,vals,color=col,lw=2.5,marker="o",markersize=8,
                markerfacecolor=PAL["bg"],markeredgewidth=2)
        ax.fill_between(sizes,vals,alpha=0.10,color=col)
        for s,v in zip(sizes,vals): ax.text(s,v+0.008,f"{v:.3f}",ha="center",color=PAL["muted"],fontsize=9)
        ax.set_ylim(0,1.05)
    plt.tight_layout(); _save("10_label_efficiency.png")

def viz_11_tsne(embs, labs, title, fname):
    print(f"  [VIZ] t-SNE {fname}...",end=" ",flush=True)
    from sklearn.manifold import TSNE
    reduced=TSNE(n_components=2,random_state=CFG["seed"],perplexity=30,n_iter=1000).fit_transform(embs)
    print("done"); fig=_fig(8,7); ax=fig.add_subplot(111)
    _ax_style(ax,f"t-SNE - {title}","Dim 1","Dim 2")
    for i,(lbl,col) in enumerate(zip(LABEL_NAMES[:N_CLS],CLASS_COLORS)):
        mask=labs==i
        ax.scatter(reduced[mask,0],reduced[mask,1],c=col,s=20,alpha=0.70,label=lbl,edgecolors="none")
    ax.legend(facecolor=PAL["surface"],edgecolor=PAL["border"],labelcolor=PAL["text"])
    plt.tight_layout(); _save(fname)

def viz_12_ssl_gain(supervised_res, ssl_results):
    base=supervised_res["macro_f1"]; names=list(ssl_results.keys())
    gains=[ssl_results[n]["macro_f1"]-base for n in names]
    colors=[MODEL_COLORS.get(n, PAL["green"]) if g>=0 else PAL["red"] for n,g in zip(names,gains)]
    fig=_fig(10,5); ax=fig.add_subplot(111)
    _ax_style(ax,"SSL Gain in Macro-F1 over Supervised Baseline","Method","Delta Macro-F1")
    bars=ax.bar(names,gains,color=colors,edgecolor=PAL["bg"],alpha=0.85,width=0.45)
    ax.axhline(0,color=PAL["muted"],lw=1.5)
    for bar,g in zip(bars,gains):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+(0.003 if g>=0 else -0.006),
                f"{g:+.4f}",ha="center",va="bottom" if g>=0 else "top",
                color=PAL["text"],fontsize=11,fontweight="bold")
    plt.tight_layout(); _save("12_ssl_gain.png")

def viz_13_radar(all_results):
    """
    Radar chart.
    - Each method is assigned a perceptually distinct color from MODEL_COLORS.
    - SSL methods include backbone name in label: "PseudoLabel (AfroXLMR)".
    - Line width 2.5 + marker dots make overlapping lines distinguishable.
    - Dashed-ring grid added for readability.
    - Legend positioned outside the chart area with matching text colors.
    """
    from math import pi
    metrics    = ["Accuracy","Macro F1","Weighted F1","AUC","Toxic F1"]
    metric_keys= ["accuracy","macro_f1","weighted_f1","auc","toxic_f1"]
    N = len(metrics)
    angles = [n/N*2*pi for n in range(N)] + [0]

    fig = _fig(10, 8)
    ax  = fig.add_subplot(111, polar=True)
    ax.set_facecolor(PAL["surface"])
    fig.patch.set_facecolor(PAL["bg"])
    ax.spines["polar"].set_color(PAL["border"])
    plt.xticks(angles[:-1], metrics, color=PAL["text"], size=10)
    ax.set_yticks([.2, .4, .6, .8, 1.0])
    ax.set_yticklabels(["0.2","0.4","0.6","0.8","1.0"], color=PAL["muted"], size=8)
    ax.set_ylim(0, 1)
    ax.set_title("Radar — All Methods", color=PAL["text"],
                 fontsize=13, fontweight="bold", y=1.10)

    # Subtle dashed rings
    for ring in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ax.plot(angles, [ring]*(N+1), color=PAL["border"],
                lw=0.5, linestyle="--", zorder=0)

    # Plot each method with its own unique color + marker
    markers = ["o", "s", "^", "D", "P", "*"]
    for idx, (mth, res) in enumerate(all_results.items()):
        vals = [res.get(k,0) for k in metric_keys] + [res.get(metric_keys[0],0)]
        col  = MODEL_COLORS.get(mth, "#aaaaaa")
        mk   = markers[idx % len(markers)]
        ax.plot(angles, vals, color=col, lw=2.5, label=mth,
                marker=mk, markersize=6, markerfacecolor=col,
                markeredgecolor=PAL["bg"], markeredgewidth=0.8, zorder=4)
        ax.fill(angles, vals, color=col, alpha=0.05)

    # Legend outside with colored text matching each line
    leg = ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.55, 1.25),
        facecolor=PAL["surface"],
        edgecolor=PAL["border"],
        fontsize=9.5,
        framealpha=0.95,
    )
    for handle, text in zip(leg.legend_handles, leg.get_texts()):
        text.set_color(handle.get_color())

    plt.tight_layout()
    _save("13_radar_comparison.png")

def viz_14_error_analysis(df_test, y_pred, y_true, fname="14_error_analysis"):
    df=df_test.copy().reset_index(drop=True); df["pred"]=y_pred; df["true"]=y_true
    fp=df[(df["pred"]==1)&(df["true"]==0)]["text"].head(5).tolist()
    fn=df[(df["pred"]==0)&(df["true"]==1)]["text"].head(5).tolist()
    fig=_fig(14,6)
    fig.suptitle("Error Analysis - FP & FN",color=PAL["text"],fontsize=13,fontweight="bold")
    ax1=fig.add_subplot(1,2,1); ax2=fig.add_subplot(1,2,2)
    for ax,samples,title,col in [(ax1,fp,"False Positives",PAL["red"]),
                                   (ax2,fn,"False Negatives",PAL["amber"])]:
        ax.set_facecolor(PAL["surface"]); ax.set_title(title,color=col,fontsize=10,fontweight="bold")
        ax.axis("off")
        for j,s in enumerate(samples):
            wrapped=s[:80]+"..." if len(s)>80 else s
            ax.text(0.02,0.90-j*0.18,f"* {wrapped}",transform=ax.transAxes,color=PAL["text"],
                    fontsize=8.5,va="top",bbox=dict(boxstyle="round,pad=0.3",facecolor=PAL["border"],alpha=0.5))
    plt.tight_layout(); _save(f"{fname}.png")

def viz_15_calibration(all_results):
    from sklearn.calibration import calibration_curve
    models_with_probs={k:v for k,v in all_results.items()
                       if v.get("probs") is not None and not np.isnan(v["probs"]).any()}
    if not models_with_probs: return
    n=len(models_with_probs); fig,axes=plt.subplots(1,n,figsize=(5*n,5))
    if n==1: axes=[axes]; fig.patch.set_facecolor(PAL["bg"])
    fig.suptitle("Calibration Plots",color=PAL["text"],fontsize=13,fontweight="bold")
    for ax,(mth,res) in zip(axes,models_with_probs.items()):
        _ax_style(ax,mth,"Mean Predicted Probability","Fraction Positives")
        prob_pos=res["probs"][:,1]
        prob_true,prob_pred=calibration_curve(res["labels"],prob_pos,n_bins=10)
        ax.plot(prob_pred,prob_true,color=MODEL_COLORS.get(mth,PAL["amber"]),lw=2,marker="o",markersize=5)
        ax.plot([0,1],[0,1],color=PAL["muted"],lw=1,linestyle="--")
        ax.set_xlim([0,1]); ax.set_ylim([0,1])
    plt.tight_layout(); _save("15_calibration_plots.png")

def viz_16_summary_table(all_results):
    cols=["Method","Accuracy","Macro F1","Weighted F1","AUC","Toxic F1","Toxic Prec","Toxic Rec"]
    rows=[[mth,f"{res.get('accuracy',0):.4f}",f"{res.get('macro_f1',0):.4f}",
           f"{res.get('weighted_f1',0):.4f}",f"{res.get('auc',0):.4f}",
           f"{res.get('toxic_f1',0):.4f}",f"{res.get('toxic_prec',0):.4f}",
           f"{res.get('toxic_rec',0):.4f}"] for mth,res in all_results.items()]
    fig=_fig(18,0.7*len(rows)+1.5); ax=fig.add_subplot(111); ax.axis("off")
    fig.suptitle("Results Summary Table",color=PAL["text"],fontsize=13,fontweight="bold",y=1.0)
    tbl=ax.table(cellText=rows,colLabels=cols,loc="center",cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c),cell in tbl.get_celld().items():
        if r==0: cell.set_facecolor(PAL["border"]); cell.set_text_props(color=PAL["text"],fontweight="bold")
        else: cell.set_facecolor(PAL["surface"] if r%2==0 else PAL["bg"]); cell.set_text_props(color=PAL["text"])
        cell.set_edgecolor(PAL["border"])
    tbl.scale(1,2); plt.tight_layout(); _save("16_summary_table.png")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    cfg=CFG; sdir=cfg["save_dir"]; dev=cfg["device"]

    df=load_dataset(cfg)
    df_train,df_val,df_test=make_splits(df,cfg)
    unlabelled_texts=make_unlabelled(df_train,cfg["unlabelled_csv"])

    viz_01_class_distribution(df,sdir)
    viz_02_text_lengths(df,sdir)

    all_results={}; all_histories={}

    # Track overall best model across ALL methods
    overall_best={"macro_f1":0.0,"model":None,"tok":None,
                  "name":None,"hf_id":None,"metrics":None,"method":None}

    # ── A. SUPERVISED BASELINES ───────────────────────────────────────────────
    for mkey,mpath in cfg["models"].items():
        print(f"\n{'='*60}\n  SUPERVISED  >  {mkey}\n{'='*60}")
        tok,model=load_model(mpath,cfg["num_classes"],dev)
        print(f"  Parameters : {n_params(model):,}")
        model_lr=cfg["model_lr"].get(mkey,cfg["lr"])
        train_cfg={**cfg,"lr":model_lr}
        print(f"  LR         : {model_lr}")
        tr_ld=make_loader(df_train,df_train["label"].tolist(),tok,cfg,True)
        vl_ld=make_loader(df_val,df_val["label"].tolist(),tok,cfg)
        te_ld=make_loader(df_test,df_test["label"].tolist(),tok,cfg)
        model,hist=train_supervised(model,tr_ld,vl_ld,cfg["epochs_sup"],train_cfg,tag=f"Sup-{mkey}")
        _,preds,labs,probs=evaluate(model,te_ld,dev)
        res=compute_metrics(labs,preds,probs)
        all_results[mkey]=res; all_histories[mkey]=hist
        print(f"\n  [{mkey}] Accuracy={res['accuracy']:.4f}  "
              f"Macro-F1={res['macro_f1']:.4f}  AUC={res['auc']:.4f}")
        print(classification_report(labs,preds,target_names=LABEL_NAMES[:N_CLS],zero_division=0))
        viz_04_confusion_matrix(labs,preds,mkey,f"04_cm_{mkey.lower()}.png")
        viz_05_roc_pr(labs,probs,mkey,f"05_roc_pr_{mkey.lower()}")
        if mkey==cfg["primary_model"]:
            embs,emb_labs=extract_cls(model,te_ld,dev)
            viz_11_tsne(embs,emb_labs,f"{mkey} Supervised","11a_tsne_supervised.png")
        if res["macro_f1"]>overall_best["macro_f1"]:
            overall_best.update({"macro_f1":res["macro_f1"],"model":copy.deepcopy(model),
                                  "tok":tok,"name":mkey,"hf_id":mpath,
                                  "metrics":res,"method":f"Supervised-{mkey}"})
            print(f"  *** New overall best: {mkey} Macro-F1={res['macro_f1']:.4f} ***")
        torch.save(model.state_dict(),f"{sdir}/{mkey.lower()}_supervised.pth")
        del model
        if dev=="cuda": torch.cuda.empty_cache()

    # ── B. PSEUDO-LABELLING SSL ───────────────────────────────────────────────
    print(f"\n{'='*60}\n  SSL  >  Pseudo-Labelling ({_PRIMARY})\n{'='*60}")
    model_pl,tok_pl,hist_pl,pl_stats=train_pseudo_label(
        cfg["models"][cfg["primary_model"]],df_train,df_val,unlabelled_texts,cfg)
    te_ld=make_loader(df_test,df_test["label"].tolist(),tok_pl,cfg)
    _,preds_pl,labs_pl,probs_pl=evaluate(model_pl,te_ld,dev)
    res_pl=compute_metrics(labs_pl,preds_pl,probs_pl)
    # Store with backbone name in key
    all_results[_PL_KEY]=res_pl; all_histories[_PL_KEY]=hist_pl
    print(f"\n  [{_PL_KEY}] Macro-F1={res_pl['macro_f1']:.4f}  AUC={res_pl['auc']:.4f}")
    viz_04_confusion_matrix(labs_pl,preds_pl,_PL_KEY,"04_cm_pseudolabel.png")
    viz_08_pseudo_label_conf(pl_stats)
    torch.save(model_pl.state_dict(),f"{sdir}/pseudolabel_ssl.pth")
    if res_pl["macro_f1"]>overall_best["macro_f1"]:
        overall_best.update({"macro_f1":res_pl["macro_f1"],"model":copy.deepcopy(model_pl),
                              "tok":tok_pl,"name":cfg["primary_model"],
                              "hf_id":cfg["models"][cfg["primary_model"]],
                              "metrics":res_pl,"method":_PL_KEY})
        print(f"  *** New best: {_PL_KEY} Macro-F1={res_pl['macro_f1']:.4f} ***")
    del model_pl
    if dev=="cuda": torch.cuda.empty_cache()

    # ── C. CONSISTENCY SSL ────────────────────────────────────────────────────
    print(f"\n{'='*60}\n  SSL  >  Consistency ({_PRIMARY})\n{'='*60}")
    model_ct,tok_ct,hist_ct=train_consistency(
        cfg["models"][cfg["primary_model"]],df_train,df_val,unlabelled_texts,cfg)
    te_ld=make_loader(df_test,df_test["label"].tolist(),tok_ct,cfg)
    _,preds_ct,labs_ct,probs_ct=evaluate(model_ct,te_ld,dev)
    res_ct=compute_metrics(labs_ct,preds_ct,probs_ct)
    all_results[_CT_KEY]=res_ct; all_histories[_CT_KEY]=hist_ct
    print(f"\n  [{_CT_KEY}] Macro-F1={res_ct['macro_f1']:.4f}  AUC={res_ct['auc']:.4f}")
    viz_04_confusion_matrix(labs_ct,preds_ct,_CT_KEY,"04_cm_consistency.png")
    embs_ct,el_ct=extract_cls(model_ct,te_ld,dev)
    viz_11_tsne(embs_ct,el_ct,_CT_KEY,"11b_tsne_consistency.png")
    torch.save(model_ct.state_dict(),f"{sdir}/consistency_ssl.pth")
    if res_ct["macro_f1"]>overall_best["macro_f1"]:
        overall_best.update({"macro_f1":res_ct["macro_f1"],"model":copy.deepcopy(model_ct),
                              "tok":tok_ct,"name":cfg["primary_model"],
                              "hf_id":cfg["models"][cfg["primary_model"]],
                              "metrics":res_ct,"method":_CT_KEY})
        print(f"  *** New best: {_CT_KEY} Macro-F1={res_ct['macro_f1']:.4f} ***")
    del model_ct
    if dev=="cuda": torch.cuda.empty_cache()

    # ── D. GPT-4 ─────────────────────────────────────────────────────────────
    cap=cfg["gpt_max_eval"]
    gpt_preds=gpt4_predict(df_test["text"].tolist()[:cap],cfg,LABEL_NAMES[:N_CLS])
    if gpt_preds is not None:
        gpt_true=df_test["label"].values[:len(gpt_preds)]
        res_gpt=compute_metrics(gpt_true,gpt_preds)
        all_results["GPT-4"]=res_gpt
        print(f"\n  [GPT-4] Macro-F1={res_gpt['macro_f1']:.4f}")

    # ── E. ACTIVE LEARNING ────────────────────────────────────────────────────
    print(f"\n{'='*60}\n  ACTIVE LEARNING\n{'='*60}")
    tok_al=load_tokenizer_only(cfg["models"][cfg["primary_model"]])
    te_ld_al=make_loader(df_test,df_test["label"].tolist(),tok_al,cfg)
    al_hist=run_active_learning(cfg["models"][cfg["primary_model"]],
                                 df_train,te_ld_al,tok_al,cfg)
    viz_09_active_learning(al_hist)

    # ── F. LABEL EFFICIENCY ───────────────────────────────────────────────────
    print(f"\n{'='*60}\n  LABEL EFFICIENCY\n{'='*60}")
    model_lr_eff=cfg["model_lr"].get(cfg["primary_model"],cfg["lr"])
    eff_cfg={**cfg,"lr":model_lr_eff}; results_by_size={}
    for sz in cfg["efficiency_sizes"]:
        sz=min(sz,len(df_train)); sub=df_train.sample(n=sz,random_state=cfg["seed"])
        tok_e,model_e=load_model(cfg["models"][cfg["primary_model"]],cfg["num_classes"],dev)
        tr_e=make_loader(sub,sub["label"].tolist(),tok_e,cfg,True)
        vl_e=make_loader(df_val,df_val["label"].tolist(),tok_e,cfg)
        te_e=make_loader(df_test,df_test["label"].tolist(),tok_e,cfg)
        model_e,_=train_supervised(model_e,tr_e,vl_e,epochs=5,cfg=eff_cfg,tag=f"Eff-{sz}")
        _,p_e,l_e,pr_e=evaluate(model_e,te_e,dev)
        results_by_size[sz]=compute_metrics(l_e,p_e,pr_e)
        print(f"\n  [Eff] n={sz:5d} -> Macro-F1={results_by_size[sz]['macro_f1']:.4f}")
        del model_e
        if dev=="cuda": torch.cuda.empty_cache()
    viz_10_label_efficiency(results_by_size)

    # ── G. AGGREGATE VISUALIZATIONS ──────────────────────────────────────────
    print("\n[VIZ] Generating summary plots...")
    viz_03_training_curves({**all_histories})
    viz_07_model_comparison(all_results)
    viz_06_per_class_f1(all_results)
    ssl_only={k:v for k,v in all_results.items() if k in [_PL_KEY,_CT_KEY]}
    sup_ref=all_results.get(cfg["primary_model"],list(all_results.values())[0])
    if ssl_only: viz_12_ssl_gain(sup_ref,ssl_only)
    viz_13_radar(all_results)
    primary_res=all_results.get(cfg["primary_model"])
    if primary_res: viz_14_error_analysis(df_test,primary_res["preds"],primary_res["labels"])
    if all_results.get(_PL_KEY,{}).get("probs") is not None:
        viz_05_roc_pr(all_results[_PL_KEY]["labels"],
                      all_results[_PL_KEY]["probs"],
                      _PL_KEY,"05_roc_pr_pseudolabel")
    viz_15_calibration(all_results)
    viz_16_summary_table(all_results)

    # ── H. SAVE JSON RESULTS ──────────────────────────────────────────────────
    scalar_keys=["accuracy","macro_f1","weighted_f1","auc",
                 "toxic_f1","nontoxic_f1","toxic_prec","toxic_rec"]
    save_res={k:{m:float(v.get(m,0)) for m in scalar_keys} for k,v in all_results.items()}
    with open(f"{sdir}/results.json","w") as f: json.dump(save_res,f,indent=2)

    # ── I. SAVE BEST MODEL FOR STREAMLIT DEPLOYMENT ───────────────────────────
    print(f"\n{'='*60}")
    print(f"  OVERALL BEST MODEL")
    print(f"  Method   : {overall_best['method']}")
    print(f"  Model    : {overall_best['name']} ({overall_best['hf_id']})")
    print(f"  Macro-F1 : {overall_best['macro_f1']:.4f}")
    print(f"{'='*60}")
    if overall_best["model"] is not None:
        save_best_model_for_deployment(
            model     = overall_best["model"],
            tokenizer = overall_best["tok"],
            model_name= overall_best["name"],
            hf_id     = overall_best["hf_id"],
            metrics   = overall_best["metrics"],
            method    = overall_best["method"],
            cfg       = cfg,
        )

    # ── Final leaderboard ─────────────────────────────────────────────────────
    print(f"\n{'='*68}")
    print(f"  {'Method':<30} {'Acc':>7} {'MacroF1':>9} {'AUC':>7}"
          f" {'ToxicF1':>9} {'ToxPrec':>9} {'ToxRec':>8}")
    print(f"{'-'*68}")
    for mth,res in all_results.items():
        marker = " <-- DEPLOYED" if mth == overall_best.get("method","") else ""
        print(f"  {mth:<30} "
              f"{res.get('accuracy',0):>7.4f} "
              f"{res.get('macro_f1',0):>9.4f} "
              f"{res.get('auc',0):>7.4f} "
              f"{res.get('toxic_f1',0):>9.4f} "
              f"{res.get('toxic_prec',0):>9.4f} "
              f"{res.get('toxic_rec',0):>8.4f}{marker}")
    print(f"{'='*68}")
    print(f"\n[TWI-TOX] All outputs : {sdir}/")
    print(f"[TWI-TOX] Best model  : {cfg['best_model_dir']}/")
    print("[TWI-TOX] Done.\n")


if __name__ == "__main__":
    main()
