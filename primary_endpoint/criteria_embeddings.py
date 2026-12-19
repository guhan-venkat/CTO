"""Rebuild HINT's eligibility-criteria sentence embeddings.

The file HINT loads (data/sentence2embedding.pkl in the TOP repository, at commit 8dc0497) is empty, so the criteria
encoder sees zeros for every sentence. This rebuilds it as HINT's save_sentence_bert_dict_pkl does, with transformers
in place of the biobert_embedding package: split each trial's criteria with HINT's own split_protocol, and embed every
sentence with BioBERT v1.1 as the mean of its last-layer token vectors. Embed every file HINT will train on or score,
since a sentence without a vector is a zero vector. The globs may match TOP's test files: only their criteria text is
read, never their labels.

    python primary_endpoint/criteria_embeddings.py --hint_repo clinical-trial-outcome-prediction \\
        --files 'clinical-trial-outcome-prediction/data/phase_*_*.csv' 'hint_endpoint/*.csv' \\
        --save_path sentence2embedding.pkl
"""
import argparse
import csv
import glob
import importlib.util
import os
import pickle
import time

MODEL = 'dmis-lab/biobert-v1.1'
CRITERIA_COLUMN = 9  # nctid, status, why_stop, label, phase, diseases, icdcodes, drugs, smiless, criteria


def load_split_protocol(hint_repo):
    """HINT's own split_protocol, from <hint_repo>/HINT/protocol_encode.py."""
    spec = importlib.util.spec_from_file_location('protocol_encode',
                                                  os.path.join(hint_repo, 'HINT', 'protocol_encode.py'))
    protocol_encode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol_encode)
    return protocol_encode.split_protocol


def criteria_sentences(paths, split_protocol):
    """Sorted distinct inclusion and exclusion sentences of every trial in the HINT CSVs at paths."""
    sentences = set()
    csv.field_size_limit(10 ** 9)
    for path in paths:
        with open(path, encoding='utf-8') as f:
            for row in list(csv.reader(f))[1:]:
                parts = split_protocol(row[CRITERIA_COLUMN])
                sentences.update(parts[0])
                sentences.update(parts[-1])
    return sorted(sentences)


def embed_sentences(sentences, tokenizer, model, device='cpu', batch_size=256):
    """Mean of the last-layer token vectors of each sentence (padding excluded), as an (n, hidden) float32 array."""
    import numpy as np
    import torch
    E = np.zeros((len(sentences), model.config.hidden_size), np.float32)
    order = np.argsort([len(s) for s in sentences], kind='stable')  # similar lengths per batch, less padding
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16 if device == 'cuda' else torch.bfloat16,
                                         enabled=device == 'cuda'):
        for b in range(0, len(sentences), batch_size):
            idx = order[b:b + batch_size]
            enc = tokenizer([sentences[i] for i in idx], padding=True, truncation=True, max_length=512,
                            return_tensors='pt').to(device)
            hidden = model(**enc).last_hidden_state.float()
            mask = enc['attention_mask'].unsqueeze(-1).float()
            E[idx] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
    assert np.isfinite(E).all()
    return E


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hint_repo', required=True, help='checkout of the TOP repository')
    parser.add_argument('--files', nargs='+', required=True, help='HINT CSVs (globs allowed)')
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--model', default=MODEL, help='Hugging Face encoder to embed with')
    parser.add_argument('--batch_size', type=int, default=256)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModel, AutoTokenizer

    paths = sorted({p for pattern in args.files for p in glob.glob(pattern)})
    sentences = criteria_sentences(paths, load_split_protocol(args.hint_repo))
    print(f'{len(sentences)} sentences in {len(paths)} files', flush=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    start = time.time()
    E = embed_sentences(sentences, tokenizer, model, device, args.batch_size)
    with open(args.save_path, 'wb') as f:
        pickle.dump({s: torch.from_numpy(E[i].copy()) for i, s in enumerate(sentences)}, f)
    print(f'{len(sentences)} vectors written in {time.time() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
