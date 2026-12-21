"""Offline SC1 inference from a packaged model. Expects preprocessed text_phobert."""
import argparse
from pathlib import Path
import json

import pandas as pd
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


def predict(folder, texts):
    meta = json.loads((folder/"checkpoint_meta.json").read_text(encoding="utf8"))
    if meta["pooling"] != "cls" or meta["scenario"] != "sc1":
        raise ValueError("Expected SC1 CLS")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AutoConfig.from_pretrained(str(folder),local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(folder),local_files_only=True)
    model = torch.nn.Module()
    model.encoder = AutoModel.from_config(config)
    model.dropout = torch.nn.Dropout(meta["dropout"])
    model.classifier = torch.nn.Linear(config.hidden_size,meta["num_labels"])
    model.load_state_dict(torch.load(folder/"model_state.pt",map_location="cpu",weights_only=True))
    model.eval().to(device)
    labels = []
    with torch.inference_mode():
        for start in range(0,len(texts),16):
            batch = tokenizer(texts[start:start+16],truncation=True,padding="max_length",
                              max_length=meta["max_seq_length"],return_tensors="pt")
            hidden = model.encoder(input_ids=batch.input_ids.to(device),
                                   attention_mask=batch.attention_mask.to(device)).last_hidden_state
            scores = model.classifier(model.dropout(hidden[:,0,:]))
            labels.extend(meta["label_order"][i] for i in scores.argmax(-1).tolist())
    return labels


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.source,dtype=str,keep_default_na=False)
    if frame.empty or frame.sample_uid.duplicated().any() or frame.sample_uid.str.strip().eq("").any() or frame.text_phobert.str.strip().eq("").any():
        raise ValueError("Invalid SC1 input")
    output = frame[["sample_uid"]].copy()
    output["prediction"] = predict(Path(__file__).resolve().parent,frame.text_phobert.tolist())
    output.to_csv(args.destination,index=False,mode="x",encoding="utf-8-sig")
