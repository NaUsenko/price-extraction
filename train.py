import gc
import json
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

MODELS = [
    "ai-forever/ruBert-large",
    "ai-forever/ruRoberta-large",
]
EPOCHS = 3
BS = 4
ACCUM = 4
LR = 2e-5
MAX_LEN = 384
STRIDE = 96
MAX_SPAN = 20
SEED = 42
VERTS = ["Goods", "Transport", "Realty", "Services"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ok_bound(body, s, e, tgt):
    if s > 0:
        a, b = body[s - 1], tgt[0]
        if (a.isdigit() and b.isdigit()) or (a.isalpha() and b.isalpha()):
            return False
    if e < len(body):
        a, b = body[e], tgt[-1]
        if (a.isdigit() and b.isdigit()) or (a.isalpha() and b.isalpha()):
            return False
    return True


def find_target(msgs, tgt):
    if tgt == "NONE":
        return None
    for idx in range(len(msgs) - 1, -1, -1):
        if msgs[idx]["side"]:
            continue
        body = msgs[idx]["text"]
        pos = body.rfind(tgt)
        while pos != -1:
            if ok_bound(body, pos, pos + len(tgt), tgt):
                return idx, pos, pos + len(tgt)
            pos = body.rfind(tgt, 0, pos)
    for idx in range(len(msgs) - 1, -1, -1):
        if not msgs[idx]["side"]:
            pos = msgs[idx]["text"].rfind(tgt)
            if pos != -1:
                return idx, pos, pos + len(tgt)
    return -1


def build_text(vert, msgs):
    parts = [f"Категория: {vert}\n"]
    pos = len(parts[0])
    buyer_spans = {}
    for i, m in enumerate(msgs):
        pref = "Покупатель: " if not m["side"] else "Продавец: "
        body = m["text"]
        line = pref + body + "\n"
        if not m["side"]:
            buyer_spans[i] = (pos + len(pref), pos + len(pref) + len(body))
        parts.append(line)
        pos += len(line)
    return "".join(parts), buyer_spans


def prepare_chunks(df, tok, is_train=True):
    items = []
    for doc_id, row in enumerate(df.itertuples()):
        msgs = json.loads(row.payload)
        tgt = getattr(row, "target", "NONE")
        loc = find_target(msgs, tgt) if is_train else None
        if loc == -1:
            continue

        text, b_spans = build_text(row.vertical, msgs)
        t_msg, t_s, t_e = (-1, -1, -1)
        if loc is not None:
            t_msg, rel_s, rel_e = loc
            base = b_spans[t_msg][0]
            t_s, t_e = base + rel_s, base + rel_e

        enc = tok(
            text,
            truncation=True,
            max_length=MAX_LEN,
            stride=STRIDE,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )

        for k in range(len(enc["input_ids"])):
            ids = enc["input_ids"][k]
            mask = enc["attention_mask"][k]
            offs = enc["offset_mapping"][k]
            seq_ids = enc.sequence_ids(k)

            msg_id = [-1] * len(ids)
            clean_offs = list(offs)
            for ti, (seq, (ts, te)) in enumerate(zip(seq_ids, offs)):
                if seq != 0:
                    continue
                while ts < te and text[ts].isspace():
                    ts += 1
                if ts >= te:
                    continue
                for m_idx, (bs, be) in b_spans.items():
                    if bs <= ts < be:
                        msg_id[ti] = m_idx
                        clean_offs[ti] = (ts, min(te, be))
                        break

            s_pos, e_pos = 0, 0
            if loc is not None:
                hits = [
                    ti for ti, m in enumerate(msg_id)
                    if m == t_msg and clean_offs[ti][1] > t_s and clean_offs[ti][0] < t_e
                ]
                if hits:
                    s_tok, e_tok = hits[0], hits[-1]
                    if clean_offs[s_tok][0] <= t_s and clean_offs[e_tok][1] >= t_e:
                        s_pos, e_pos = s_tok, e_tok

            items.append({
                "doc_id": doc_id,
                "ids": ids,
                "mask": mask,
                "s_pos": s_pos,
                "e_pos": e_pos,
                "msg_id": msg_id,
                "offs": clean_offs,
                "text": text,
            })
    return items


class QADataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return i, self.items[i]


def make_batches(items, bs):
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]) + random.randint(0, 24))
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]
    random.shuffle(batches)
    return batches


def make_collate(pad_id):
    def collate(batch):
        max_l = max(len(x["ids"]) for _, x in batch)
        b_ids, b_mask, s_pos, e_pos, idxs = [], [], [], [], []
        for idx, x in batch:
            pad = max_l - len(x["ids"])
            b_ids.append(x["ids"] + [pad_id] * pad)
            b_mask.append(x["mask"] + [0] * pad)
            s_pos.append(x["s_pos"])
            e_pos.append(x["e_pos"])
            idxs.append(idx)
        return {
            "idxs": idxs,
            "input_ids": torch.tensor(b_ids, dtype=torch.long),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long),
            "start_positions": torch.tensor(s_pos, dtype=torch.long),
            "end_positions": torch.tensor(e_pos, dtype=torch.long),
        }
    return collate


def stepik_f1(df, preds):
    scores = {}
    for v in VERTS:
        m = df["vertical"].values == v
        t = df["target"].values[m]
        p = np.array(preds)[m]
        p_cnt = int((p != "NONE").sum())
        t_cnt = int((t != "NONE").sum())
        c_cnt = int(((p != "NONE") & (p == t)).sum())
        scores[v] = (2 * c_cnt / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 0.0
    return float(np.mean(list(scores.values()))), scores


def predict_probs(mdl, ds, dl, n_docs):
    mdl.eval()
    doc_none = [1.0] * n_docs
    doc_cands = [defaultdict(float) for _ in range(n_docs)]

    with torch.no_grad():
        for batch in dl:
            inp = batch["input_ids"].cuda()
            msk = batch["attention_mask"].cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mdl(input_ids=inp, attention_mask=msk)
            ls = torch.log_softmax(out.start_logits.float(), dim=-1).cpu().numpy()
            le = torch.log_softmax(out.end_logits.float(), dim=-1).cpu().numpy()

            for bi, item_idx in enumerate(batch["idxs"]):
                it = ds.items[item_idx]
                doc_id = it["doc_id"]
                msg_id = it["msg_id"]
                offs = it["offs"]
                text = it["text"]

                p_none = float(np.exp(ls[bi, 0] + le[bi, 0]))
                if p_none < doc_none[doc_id]:
                    doc_none[doc_id] = p_none

                valid = [i for i, m in enumerate(msg_id) if m >= 0]
                if not valid:
                    continue
                v_arr = np.array(valid)
                top_s = v_arr[np.argsort(ls[bi, v_arr])[-12:]]
                top_e = v_arr[np.argsort(le[bi, v_arr])[-12:]]

                chunk_cands = defaultdict(float)
                for s in top_s:
                    for e in top_e:
                        if s <= e and (e - s + 1) <= MAX_SPAN and msg_id[s] == msg_id[e]:
                            span = text[offs[s][0]:offs[e][1]].strip().rstrip("? \t\r\n")
                            if span:
                                chunk_cands[span] += float(np.exp(ls[bi, s] + le[bi, e]))

                for span, p in chunk_cands.items():
                    if p > doc_cands[doc_id][span]:
                        doc_cands[doc_id][span] = p

    return doc_none, doc_cands


def decode_preds(doc_none, doc_cands, verts, thrs):
    preds = []
    for p_none, cands, v in zip(doc_none, doc_cands, verts):
        if not cands:
            preds.append("NONE")
            continue
        best_txt, best_p = max(cands.items(), key=lambda x: x[1])
        ratio = np.log(best_p + 1e-12) - np.log(p_none + 1e-12)
        preds.append(best_txt if ratio > thrs[v] else "NONE")
    return preds


def tune_thrs(df, doc_none, doc_cands):
    best_thrs = {}
    verts = df["vertical"].values
    t_all = df["target"].values

    best_txt, best_ratio = [], []
    for p_none, cands in zip(doc_none, doc_cands):
        if not cands:
            best_txt.append("NONE")
            best_ratio.append(-999.0)
        else:
            txt, p = max(cands.items(), key=lambda x: x[1])
            best_txt.append(txt)
            best_ratio.append(float(np.log(p + 1e-12) - np.log(p_none + 1e-12)))
    best_txt = np.array(best_txt, dtype=object)
    best_ratio = np.array(best_ratio)

    for v in VERTS:
        m = verts == v
        tv = t_all[m]
        txt_v = best_txt[m]
        rat_v = best_ratio[m]
        t_cnt = int((tv != "NONE").sum())
        best_f1, best_t = -1.0, 0.0
        for thr in np.linspace(-3.5, 3.5, 71):
            pv = np.where(rat_v > thr, txt_v, "NONE")
            p_cnt = int((pv != "NONE").sum())
            c_cnt = int(((pv != "NONE") & (pv == tv)).sum())
            f1 = (2 * c_cnt / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(thr)
        best_thrs[v] = best_t
    return best_thrs


def run_model(name, train_df, val_df, test_df):
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    collate = make_collate(pad_id)

    tr_ds = QADataset(prepare_chunks(train_df, tok, is_train=True))
    va_ds = QADataset(prepare_chunks(val_df, tok, is_train=False))
    te_ds = QADataset(prepare_chunks(test_df, tok, is_train=False))

    va_dl = DataLoader(va_ds, batch_size=8, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)
    te_dl = DataLoader(te_ds, batch_size=8, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=True)

    mdl = AutoModelForQuestionAnswering.from_pretrained(name).cuda()
    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=0.01, foreach=False)
    n_batches = (len(tr_ds) + BS - 1) // BS
    steps = (n_batches // ACCUM + 1) * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = -1.0
    best_val_probs = None
    save_dir = f"ckpt_{name.split('/')[-1]}"

    for ep in range(1, EPOCHS + 1):
        mdl.train()
        opt.zero_grad()
        batches = make_batches(tr_ds.items, BS)
        tr_dl = DataLoader(tr_ds, batch_sampler=batches, collate_fn=collate, num_workers=2, pin_memory=True)

        for step, batch in enumerate(tqdm(tr_dl, desc=f"{name} ep {ep}/{EPOCHS}"), 1):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = mdl(
                    input_ids=batch["input_ids"].cuda(),
                    attention_mask=batch["attention_mask"].cuda(),
                    start_positions=batch["start_positions"].cuda(),
                    end_positions=batch["end_positions"].cuda(),
                )
                loss = out.loss / ACCUM
            scaler.scale(loss).backward()
            if step % ACCUM == 0 or step == len(tr_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()

        v_none, v_cands = predict_probs(mdl, va_ds, va_dl, len(val_df))
        raw_preds = decode_preds(v_none, v_cands, val_df["vertical"].values, {v: 0.0 for v in VERTS})
        f1, by_v = stepik_f1(val_df, raw_preds)
        print(f"Epoch {ep} val Macro-F1: {f1:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in by_v.items()))

        if f1 > best_f1:
            best_f1 = f1
            best_val_probs = (v_none, v_cands)
            mdl.save_pretrained(save_dir)

    best_mdl = AutoModelForQuestionAnswering.from_pretrained(save_dir).cuda()
    t_none, t_cands = predict_probs(best_mdl, te_ds, te_dl, len(test_df))

    del mdl, best_mdl, opt, sched, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return best_val_probs, (t_none, t_cands)


def main():
    assert torch.cuda.is_available(), "Нужна CUDA GPU"
    set_seed(SEED)

    train_df = pd.read_csv("train.csv", dtype={"chat_id": str}, keep_default_na=False)
    val_df = pd.read_csv("val.csv", dtype={"chat_id": str}, keep_default_na=False)
    test_df = pd.read_csv("test.csv", dtype={"chat_id": str}, keep_default_na=False)

    val_ens_none = np.zeros(len(val_df))
    val_ens_cands = [defaultdict(float) for _ in range(len(val_df))]
    test_ens_none = np.zeros(len(test_df))
    test_ens_cands = [defaultdict(float) for _ in range(len(test_df))]

    for m_name in MODELS:
        (vn, vc), (tn, tc) = run_model(m_name, train_df, val_df, test_df)
        w = 1.0 / len(MODELS)
        val_ens_none += w * np.array(vn)
        test_ens_none += w * np.array(tn)
        for i, c in enumerate(vc):
            for k, v in c.items():
                val_ens_cands[i][k] += w * v
        for i, c in enumerate(tc):
            for k, v in c.items():
                test_ens_cands[i][k] += w * v

    thrs = tune_thrs(val_df, val_ens_none, val_ens_cands)
    tun_ens = decode_preds(val_ens_none, val_ens_cands, val_df["vertical"].values, thrs)
    f1_tun, by_v = stepik_f1(val_df, tun_ens)

    print(f"Val Macro-F1 (tuned): {f1_tun:.4f}", by_v)
    print("Пороги:", {k: round(v, 2) for k, v in thrs.items()})

    test_preds = decode_preds(test_ens_none, test_ens_cands, test_df["vertical"].values, thrs)
    sub = pd.DataFrame({"chat_id": test_df["chat_id"], "target_price": test_preds})
    sub["target_price"] = sub["target_price"].fillna("NONE").replace("", "NONE")
    sub.to_csv("answer.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()