"""MIT. Zero-PyTorch OpenVINO 22L BERT + OpenVINO G2PW + Chinese/English text frontend.

Uses ONE shared ov.Core() with zero torch, zero transformers, and zero onnxruntime imports.
"""
import ast
import collections
import concurrent.futures
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path

GRAPH_VERSION = "ov-frontend-v1"
REF_GRAPH_VERSION = "reference-native-v1"
VALID_BERT_PRECISIONS = ("f32", "bf16", "f16")
REQUIRED_FRONTEND_FILES = ("bert_22l.xml", "bert_22l.bin", "vocab.txt", "g2pw.xml", "g2pw.bin")

PUNCTUATION = ["!", "?", "…", ",", ".", "-"]
PUNCTUATION_SET = set(PUNCTUATION)
SPLITS = {"，", "。", "？", "！", ",", ".", "?", "!", "~", ":", "：", "—", "…"}
REP_MAP = {
    "：": ",",
    "；": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "\n": ".",
    "·": ",",
    "、": ",",
    "...": "…",
    "$": ".",
    "/": ",",
    "—": "-",
    "~": "…",
    "～": "…",
}
NON_POLYPHONIC = {
    "一", "不", "和", "咋", "嗲", "剖", "差", "攢", "倒", "難",
    "奔", "勁", "拗", "肖", "瘙", "誒", "泊", "听", "噢",
}
NON_MONOPHONIC = {"似", "攢"}
MUST_ERHUA = {"小院儿", "胡同儿", "范儿", "老汉儿", "撒欢儿", "寻老礼儿", "妥妥儿", "媳妇儿"}
NOT_ERHUA = {
    "虐儿", "为儿", "护儿", "瞒儿", "救儿", "替儿", "有儿", "一儿", "我儿", "俺儿",
    "妻儿", "拐儿", "聋儿", "乞儿", "患儿", "幼儿", "孤儿", "婴儿", "婴幼儿", "连体儿",
    "脑瘫儿", "流浪儿", "体弱儿", "混血儿", "蜜雪儿", "舫儿", "祖儿", "美儿", "应采儿", "可儿",
    "侄儿", "孙儿", "侄孙儿", "女儿", "男儿", "红孩儿", "花儿", "虫儿", "马儿", "鸟儿",
    "猪儿", "猫儿", "狗儿", "少儿",
}


class FrontendCompatibilityError(RuntimeError):
    """Raised when ov-frontend or reference-native artifacts fail manifest/checksum checks."""


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_ov_threads(config):
    raw = config.get("ovThreads")
    if raw is None or raw == "":
        raw = config.get("threads")
    return max(1, int(raw or 4))


_REP_MAP_RE = re.compile("|".join(re.escape(p) for p in REP_MAP.keys()))
_NON_ZH_PUNC_RE = re.compile(r"[^\u4e00-\u9fa5" + "".join(PUNCTUATION) + r"]+")
_CONSEC_PUNC_RE = re.compile(
    f"([{''.join(re.escape(p) for p in PUNCTUATION)}])([{''.join(re.escape(p) for p in PUNCTUATION)}])+"
)
_G2P_ZH_SPLIT_RE = re.compile(r"(?<=[{0}])\s*".format("".join(PUNCTUATION)))
_ASCII_ALPHA_RE = re.compile(r"[a-zA-Z]+")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_EN_SPLIT_RE = re.compile(r"([A-Za-z][A-Za-z0-9'\- ]*[A-Za-z0-9]|[A-Za-z])")
_EN_ALPHA_RE = re.compile(r"[A-Za-z]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_PUNC_SUB_RE = re.compile(r"[;:：，；]")
_EN_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[.,!?;:\-]")
_EN_LOWER_ALPHA_RE = re.compile(r"[a-z]")
_WORDIZE_EN_RE = re.compile(r"[a-zA-Z0-9]+")
_SPLITS_RE = re.compile("[" + "".join(re.escape(sep) for sep in SPLITS) + "]")
_SPLITS_CAPTURE_RE = re.compile("([" + "".join(re.escape(s) for s in SPLITS) + "])")
_NON_WORD_RE = re.compile(r"\W+")


# ---------------------------------------------------------------------------
# Exact V2 symbols table (matching GPT_SoVITS/text/symbols2.py, zero upstream import)
# ---------------------------------------------------------------------------
def _build_symbols_v2():
    pu_symbols = PUNCTUATION + ["SP", "SP2", "SP3", "UNK"]
    pad = "_"
    c = [
        "AA", "EE", "OO", "b", "c", "ch", "d", "f", "g", "h", "j", "k", "l",
        "m", "n", "p", "q", "r", "s", "sh", "t", "w", "x", "y", "z", "zh",
    ]
    v_base = [
        "E", "En", "a", "ai", "an", "ang", "ao", "e", "ei", "en", "eng", "er",
        "i", "i0", "ia", "ian", "iang", "iao", "ie", "in", "ing", "iong", "ir",
        "iu", "o", "ong", "ou", "u", "ua", "uai", "uan", "uang", "ui", "un",
        "uo", "v", "van", "ve", "vn",
    ]
    v = [f"{item}{tone}" for tone in ("1", "2", "3", "4", "5") for item in v_base]
    ja_symbols = [
        "I", "N", "U", "a", "b", "by", "ch", "cl", "d", "dy", "e", "f", "g",
        "gy", "h", "hy", "i", "j", "k", "ky", "m", "my", "n", "ny", "o", "p",
        "py", "r", "ry", "s", "sh", "t", "ts", "u", "v", "w", "y", "z",
    ]
    arpa = [
        "AH0", "S", "AH1", "EY2", "AE2", "EH0", "OW2", "UH0", "NG", "B", "G",
        "AY0", "M", "AA0", "F", "AO0", "ER2", "UH1", "IY1", "AH2", "DH", "IY0",
        "EY1", "IH0", "K", "N", "W", "IY2", "T", "AA1", "ER1", "EH2", "OY0",
        "UH2", "UW1", "Z", "AW2", "AW1", "V", "UW2", "AA2", "ER", "AW0", "UW0",
        "R", "OW1", "EH1", "ZH", "AE0", "IH2", "IH", "Y", "JH", "P", "AY1",
        "EY0", "OY2", "TH", "HH", "D", "ER0", "CH", "AO1", "AE1", "AO2", "OY1",
        "AY2", "IH1", "OW0", "L", "SH",
    ]
    ko_symbols = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎㄲㄸㅃㅆㅉㅏㅓㅗㅜㅡㅣㅐㅔ空停"
    symbols = sorted(set([pad] + c + v + ja_symbols + pu_symbols + arpa))
    symbols += ["[", "]"]
    symbols += sorted(list(ko_symbols))
    return symbols


SYMBOLS_V2_BASE = _build_symbols_v2()
SYMBOL_TO_ID_V2 = {sym: idx for idx, sym in enumerate(SYMBOLS_V2_BASE)}


# ---------------------------------------------------------------------------
# Pure-Python WordPiece tokenizer (exact match to HuggingFace BertTokenizer)
# ---------------------------------------------------------------------------
def _is_whitespace(char):
    if char in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(char) == "Zs"


def _is_control(char):
    if char in ("\t", "\n", "\r"):
        return False
    cat = unicodedata.category(char)
    return cat.startswith("C")


def _is_punctuation(char):
    cp = ord(char)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(char).startswith("P")


def _is_chinese_char(cp):
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


def _strip_accents(text):
    text = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


class WordPieceTokenizer:
    """Zero-dependency BERT WordPiece tokenizer matching chinese-roberta-wwm-ext-large."""

    def __init__(self, vocab_path, do_lower_case=True, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]"):
        self.do_lower_case = do_lower_case
        self.unk_token = unk_token
        self.cls_token = cls_token
        self.sep_token = sep_token
        self.vocab = {}
        with open(vocab_path, "r", encoding="utf-8") as file:
            for idx, line in enumerate(file):
                token = line.rstrip("\r\n")
                self.vocab[token] = idx
        self.unk_id = self.vocab.get(unk_token, 100)
        self.cls_id = self.vocab.get(cls_token, 101)
        self.sep_id = self.vocab.get(sep_token, 102)
        self.max_input_chars_per_word = 100

    def _clean_text(self, text):
        out = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            out.append(" " if _is_whitespace(ch) else ch)
        return "".join(out)

    def _tokenize_chinese_chars(self, text):
        out = []
        for ch in text:
            if _is_chinese_char(ord(ch)):
                out.append(" ")
                out.append(ch)
                out.append(" ")
            else:
                out.append(ch)
        return "".join(out)

    def _split_on_punc(self, text):
        tokens = []
        buf = []
        for ch in text:
            if _is_punctuation(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
        return tokens

    def _basic_tokenize(self, text):
        text = self._clean_text(text)
        text = self._tokenize_chinese_chars(text)
        orig_tokens = text.strip().split()
        split_tokens = []
        for token in orig_tokens:
            if self.do_lower_case:
                token = _strip_accents(token.lower())
            split_tokens.extend(self._split_on_punc(token))
        return " ".join(split_tokens).strip().split()

    def _wordpiece(self, token):
        if len(token) > self.max_input_chars_per_word:
            return [self.unk_token]
        sub_tokens = []
        start = 0
        n = len(token)
        while start < n:
            end = n
            cur_substr = None
            while start < end:
                substr = token[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self.vocab:
                    cur_substr = substr
                    break
                end -= 1
            if cur_substr is None:
                return [self.unk_token]
            sub_tokens.append(cur_substr)
            start = end
        return sub_tokens

    def tokenize(self, text):
        tokens = []
        for basic_tok in self._basic_tokenize(text):
            tokens.extend(self._wordpiece(basic_tok))
        return tokens

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab.get(tok, self.unk_id) for tok in tokens]

    def encode(self, text):
        import numpy as np
        tokens = [self.cls_token] + self.tokenize(text) + [self.sep_token]
        ids = np.array([self.convert_tokens_to_ids(tokens)], dtype=np.int64)
        mask = np.ones_like(ids, dtype=np.int64)
        ttype = np.zeros_like(ids, dtype=np.int64)
        return {"input_ids": ids, "attention_mask": mask, "token_type_ids": ttype}


# ---------------------------------------------------------------------------
# G2PW input preparation + OpenVINO G2PW polyphone disambiguator
# ---------------------------------------------------------------------------
def _wordize_and_map(text):
    words = []
    text2word = []
    word2text = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos] == " ":
            end = pos + 1
            while end < n and text[end] == " ":
                end += 1
            text2word.extend([None] * (end - pos))
            pos = end
            continue
        m_en = _WORDIZE_EN_RE.match(text, pos)
        if m_en:
            en_word = m_en.group(0)
            start = len(text2word)
            end = start + len(en_word)
            word2text.append((start, end))
            text2word.extend([len(words)] * len(en_word))
            words.append(en_word)
            pos += len(en_word)
        else:
            start = len(text2word)
            word2text.append((start, start + 1))
            text2word.append(len(words))
            words.append(text[pos])
            pos += 1
    return words, text2word, word2text


def _tokenize_and_map(tokenizer, text):
    words, text2word, word2text = _wordize_and_map(text)
    tokens = []
    token2text = []
    for word, (w_start, w_end) in zip(words, word2text):
        word_tokens = tokenizer.tokenize(word)
        if not word_tokens or word_tokens == ["[UNK]"]:
            token2text.append((w_start, w_end))
            tokens.append("[UNK]")
        else:
            cur = w_start
            for wt in word_tokens:
                wt_len = len(wt[2:] if wt.startswith("##") else wt)
                token2text.append((cur, cur + wt_len))
                cur += wt_len
                tokens.append(wt)
    text2token = list(text2word)
    for i, (t_start, t_end) in enumerate(token2text):
        for p in range(t_start, min(t_end, len(text2token))):
            text2token[p] = i
    return tokens, text2token, token2text


def _load_rep_dict(*paths):
    merged = {}
    for p in paths:
        if not p or not Path(p).is_file():
            continue
        with open(p, "r", encoding="utf-8") as file:
            for raw in file:
                line = raw.strip()
                if not line or ":" not in line:
                    continue
                key, val_str = line.split(":", 1)
                merged[key.strip()] = ast.literal_eval(val_str.strip())
    return merged


class OvG2PW:
    """OpenVINO G2PW polyphone disambiguator using shared ov.Core() and WordPieceTokenizer."""

    def __init__(self, frontend_dir, tokenizer, ov_core, threads=4, precision="bf16", t2s_fn=None):
        self.frontend_dir = Path(frontend_dir)
        self.assets_dir = self.frontend_dir / "assets"
        self.tokenizer = tokenizer
        self._t2s_fn = t2s_fn

        poly_path = self.assets_dir / "POLYPHONIC_CHARS.txt"
        mono_path = self.assets_dir / "MONOPHONIC_CHARS.txt"
        poly_chars = [
            line.split("\t")
            for line in poly_path.read_text(encoding="utf-8").strip().split("\n")
            if line.strip()
        ]
        mono_chars = [
            line.split("\t")
            for line in mono_path.read_text(encoding="utf-8").strip().split("\n")
            if line.strip()
        ]

        self.labels = sorted({ph for _, ph in poly_chars})
        label_ids = {ph: idx for idx, ph in enumerate(self.labels)}
        self.char2phonemes = {}
        for ch, ph in poly_chars:
            self.char2phonemes.setdefault(ch, []).append(label_ids[ph])
        self.chars = sorted(self.char2phonemes)
        self.char2id = {ch: idx for idx, ch in enumerate(self.chars)}
        self.polyphonic_chars_new = set(self.chars) - NON_POLYPHONIC
        self.monophonic_chars_dict = {ch: ph for ch, ph in mono_chars if ch not in NON_MONOPHONIC}

        self.bopomofo_convert_dict = json.loads(
            (self.assets_dir / "bopomofo_to_pinyin_wo_tune_dict.json").read_text(encoding="utf-8")
        )
        self.char_bopomofo_dict = json.loads(
            (self.assets_dir / "char_bopomofo_dict.json").read_text(encoding="utf-8")
        )
        self.pp_dict = _load_rep_dict(
            self.assets_dir / "polyphonic.rep",
            self.assets_dir / "polyphonic-fix.rep",
        )

        from opencc import OpenCC
        self.cc = OpenCC("s2tw")
        self.polyphonic_context_chars = max(0, int(os.getenv("g2pw_polyphonic_context_chars", "16")))
        self.enable_sentence_dedup = os.getenv("g2pw_sentence_dedup", "true").strip().lower() in {
            "1", "true", "yes", "y", "on",
        }

        cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": str(max(1, int(threads))),
            "INFERENCE_PRECISION_HINT": precision,
            "CACHE_MODE": "OPTIMIZE_SIZE",
        }
        self.compiled = ov_core.compile_model(str(self.frontend_dir / "g2pw.xml"), "CPU", cfg)
        self.infer_request = self.compiled.create_infer_request()
        self.output_port = self.compiled.outputs[0]
        self.calls = 0

    def _bopomofo_to_pinyin(self, bopomofo):
        tone = bopomofo[-1]
        comp = self.bopomofo_convert_dict.get(bopomofo[:-1])
        return (comp + tone) if comp else None

    def correct_pronunciation(self, word, word_pinyins):
        override = self.pp_dict.get(word, "")
        if override == "":
            out = list(word_pinyins)
            for idx, ch in enumerate(word):
                ch_py = self.pp_dict.get(ch, "")
                if ch_py != "":
                    out[idx] = ch_py[0]
            return out
        return list(override)

    def _prepare_inputs(self, texts, query_ids):
        import numpy as np
        input_ids, token_type_ids, attention_masks, char_ids, position_ids = [], [], [], [], []
        # Each character has only a few valid readings. Expand just the requested rows.
        phoneme_masks = np.zeros((len(query_ids), len(self.labels)), dtype=np.float32)
        tok_cache = {}
        max_len = 512

        for row, (text_raw, qid) in enumerate(zip(texts, query_ids)):
            text = text_raw.lower()
            cached = tok_cache.get(text)
            if cached is None:
                tokens, text2token, token2text = _tokenize_and_map(self.tokenizer, text)
                if len(tokens) <= max_len - 2:
                    proc = ["[CLS]"] + tokens + ["[SEP]"]
                    cached = (
                        True,
                        tokens,
                        text2token,
                        token2text,
                        self.tokenizer.convert_tokens_to_ids(proc),
                        [0] * len(proc),
                        [1] * len(proc),
                    )
                else:
                    cached = (False, tokens, text2token, token2text, None, None, None)
                tok_cache[text] = cached

            is_short, tokens, text2token, token2text, in_id, tt_id, att_m = cached
            if is_short:
                q_char = text[qid]
                pos_id = text2token[qid] + 1
            else:
                trunc_len = max_len - 2
                tok_pos = text2token[qid]
                t_start = max(0, min(tok_pos - trunc_len // 2, len(tokens) - trunc_len))
                t_end = t_start + trunc_len
                c_start = token2text[t_start][0]
                c_end = token2text[t_end - 1][1]
                q_char = text[c_start:c_end][qid - c_start]
                proc = ["[CLS]"] + tokens[t_start:t_end] + ["[SEP]"]
                in_id = self.tokenizer.convert_tokens_to_ids(proc)
                tt_id = [0] * len(proc)
                att_m = [1] * len(proc)
                pos_id = (tok_pos - t_start) + 1

            input_ids.append(in_id)
            token_type_ids.append(tt_id)
            attention_masks.append(att_m)
            phoneme_masks[row, self.char2phonemes[q_char]] = 1
            char_ids.append(self.char2id[q_char])
            position_ids.append(pos_id)

        max_tok = max(len(seq) for seq in input_ids)
        pad = lambda seqs: [s + [0] * (max_tok - len(s)) for s in seqs]
        return {
            "input_ids": np.array(pad(input_ids), dtype=np.int64),
            "token_type_ids": np.array(pad(token_type_ids), dtype=np.int64),
            "attention_masks": np.array(pad(attention_masks), dtype=np.int64),
            "phoneme_masks": phoneme_masks,
            "char_ids": np.array(char_ids, dtype=np.int64),
            "position_ids": np.array(position_ids, dtype=np.int64),
        }

    def _infer(self, model_input):
        import numpy as np
        feed = {
            "input_ids": np.ascontiguousarray(model_input["input_ids"], dtype=np.int64),
            "token_type_ids": np.ascontiguousarray(model_input["token_type_ids"], dtype=np.int64),
            "attention_mask": np.ascontiguousarray(model_input["attention_masks"], dtype=np.int64),
            "phoneme_mask": np.ascontiguousarray(model_input["phoneme_masks"], dtype=np.float32),
            "char_ids": np.ascontiguousarray(model_input["char_ids"], dtype=np.int64),
            "position_ids": np.ascontiguousarray(model_input["position_ids"], dtype=np.int64),
        }
        probs = np.asarray(self.infer_request.infer(feed)[self.output_port])
        self.calls += 1
        if probs.shape[0] == 0:
            return []
        preds = np.argmax(probs, axis=1)
        return [self.labels[int(p)] for p in preds.tolist()]

    def __call__(self, sentences):
        from pypinyin import Style, pinyin
        if isinstance(sentences, str):
            sentences = [sentences]

        translated = []
        for sent in sentences:
            t_sent = self.cc.convert(sent)
            translated.append(t_sent if len(t_sent) == len(sent) else sent)

        texts, model_qids, result_qids, sent_ids, partial_results = [], [], [], [], []
        for sid, sent in enumerate(translated):
            partial = [None] * len(sent)
            poly_indices = []
            need_pypinyin = False
            for i, ch in enumerate(sent):
                if ch in self.polyphonic_chars_new:
                    poly_indices.append(i)
                elif ch in self.monophonic_chars_dict:
                    partial[i] = self._bopomofo_to_pinyin(self.monophonic_chars_dict[ch])
                elif ch in PUNCTUATION_SET:
                    partial[i] = ch
                else:
                    need_pypinyin = True
            if need_pypinyin:
                sent_s = self._t2s_fn(sent) if self._t2s_fn else sent
                py_res = pinyin(sent_s, neutral_tone_with_five=True, style=Style.TONE3)
                for i, ch in enumerate(sent):
                    if partial[i] is None and ch not in self.polyphonic_chars_new:
                        partial[i] = py_res[i][0]
            if poly_indices:
                if self.polyphonic_context_chars > 0:
                    left = max(0, poly_indices[0] - self.polyphonic_context_chars)
                    right = min(len(sent), poly_indices[-1] + self.polyphonic_context_chars + 1)
                    sub = sent[left:right]
                    offset = left
                else:
                    sub = sent
                    offset = 0
                for idx in poly_indices:
                    texts.append(sub)
                    model_qids.append(idx - offset)
                    result_qids.append(idx)
                    sent_ids.append(sid)
            partial_results.append(partial)

        if not texts:
            return partial_results

        model_input = self._prepare_inputs(texts, model_qids)
        if self.enable_sentence_dedup and len(texts) > 1:
            grouped = {}
            for idx, txt in enumerate(texts):
                grouped.setdefault(txt, []).append(idx)
            if len(grouped) == 1:
                g_in = dict(model_input)
                for k in ("input_ids", "token_type_ids", "attention_masks"):
                    g_in[k] = g_in[k][:1]
                preds = self._infer(g_in)
            elif all(len(v) == 1 for v in grouped.values()) or len(texts) <= 8:
                # Single batched BERT forward beats multiple sequential batch=1 calls on CPU.
                preds = self._infer(model_input)
            else:
                preds = [""] * len(texts)
                for idxs in grouped.values():
                    g_in = {k: v[idxs] for k, v in model_input.items()}
                    if len(idxs) > 1:
                        for k in ("input_ids", "token_type_ids", "attention_masks"):
                            g_in[k] = g_in[k][:1]
                    g_preds = self._infer(g_in)
                    for out_i, pred in zip(idxs, g_preds):
                        preds[out_i] = pred
        else:
            preds = self._infer(model_input)

        for sid, qid, pred in zip(sent_ids, result_qids, preds):
            partial_results[sid][qid] = self._bopomofo_to_pinyin(pred)
        return partial_results


# ---------------------------------------------------------------------------
# OpenVINO 22L BERT
# ---------------------------------------------------------------------------
class OvBert22L:
    """OpenVINO pruned 22-layer Chinese RoBERTa-large feature extractor (zero PyTorch)."""

    def __init__(self, frontend_dir, tokenizer, ov_core, threads=4, precision="bf16"):
        self.frontend_dir = Path(frontend_dir)
        self.tokenizer = tokenizer
        self.precision = str(precision or "bf16").strip().lower()
        if self.precision not in VALID_BERT_PRECISIONS:
            raise ValueError(f"Unsupported ovBertPrecision={self.precision!r}; expected one of {VALID_BERT_PRECISIONS}")
        cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": str(max(1, int(threads))),
            "INFERENCE_PRECISION_HINT": self.precision,
            "CACHE_MODE": "OPTIMIZE_SIZE",
        }
        self.compiled = ov_core.compile_model(str(self.frontend_dir / "bert_22l.xml"), "CPU", cfg)
        self.infer_request = self.compiled.create_infer_request()
        self.output_port = self.compiled.outputs[0]
        self.calls = 0

    def extract(self, text, word2ph):
        import numpy as np
        assert len(word2ph) == len(text), f"word2ph len {len(word2ph)} != text len {len(text)}"
        encoded = self.tokenizer.encode(text)
        raw = self.infer_request.infer(encoded)[self.output_port]
        self.calls += 1
        # raw shape: [1, seq_len, 1024]; strip [CLS] and [SEP]
        hidden = np.asarray(raw, dtype=np.float32)[0, 1:-1, :]
        if hidden.shape[0] != len(word2ph):
            hidden = hidden[: len(word2ph)]
        repeats = np.asarray(word2ph, dtype=np.int64)
        phone_feat = np.repeat(hidden, repeats, axis=0).T
        return np.ascontiguousarray(phone_feat, dtype=np.float32)


# ---------------------------------------------------------------------------
# Text segmentation helpers (exact match to TextPreprocessor + text_segmentation_method)
# ---------------------------------------------------------------------------
def _get_first(text):
    return _SPLITS_RE.split(text)[0].strip()


def merge_short_text_in_array(texts, threshold):
    if len(texts) < 2:
        return list(texts)
    result = []
    buf = ""
    for ele in texts:
        buf += ele
        if len(buf) >= threshold:
            result.append(buf)
            buf = ""
    if buf:
        if not result:
            result.append(buf)
        else:
            result[-1] += buf
    return result


def split_big_text(text, max_len=510):
    segments = _SPLITS_CAPTURE_RE.split(text)
    result = []
    cur = ""
    for seg in segments:
        if len(cur + seg) > max_len:
            if cur:
                result.append(cur)
            cur = seg
        else:
            cur += seg
    if cur:
        result.append(cur)
    return result


def cut5(inp):
    inp = inp.strip("\n")
    punds = {",", ".", ";", "?", "!", "、", "，", "。", "？", "！", "：", "…"}
    mergeitems = []
    items = []
    for i, ch in enumerate(inp):
        if ch in punds:
            if ch == "." and 0 < i < len(inp) - 1 and inp[i - 1].isdigit() and inp[i + 1].isdigit():
                items.append(ch)
            else:
                items.append(ch)
                mergeitems.append("".join(items))
                items = []
        else:
            items.append(ch)
    if items:
        mergeitems.append("".join(items))
    opt = [item for item in mergeitems if not set(item).issubset(punds)]
    return "\n".join(opt)


def replace_consecutive_punctuation(text):
    return _CONSEC_PUNC_RE.sub(r"\1", text)


def pre_seg_text(text, lang="zh", text_split_method="cut5"):
    text = text.strip("\n")
    if not text:
        return []
    if text[0] not in SPLITS and len(_get_first(text)) < 4:
        text = ("。" + text) if lang != "en" else ("." + text)
    if text_split_method == "cut5":
        text = cut5(text)
    while "\n\n" in text:
        text = text.replace("\n\n", "\n")
    raw_lines = [t for t in text.split("\n") if t not in (None, " ", "")]
    if not raw_lines:
        raise ValueError("Input text is empty after filtering")
    merged = merge_short_text_in_array(raw_lines, 5)
    texts = []
    for seg in merged:
        if not seg.strip() or not _NON_WORD_RE.sub("", seg):
            continue
        if seg[-1] not in SPLITS:
            seg += "。" if lang != "en" else "."
        if len(seg) > 510:
            texts.extend(split_big_text(seg))
        else:
            texts.append(seg)
    return texts


def _load_module_from_path(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_bundled_zh_helpers(assets_dir):
    """Load bundled zh_normalization (TextNormalizer + tranditional_to_simplified) and ToneSandhi."""
    import types
    assets_dir = Path(assets_dir)
    zh_dir = assets_dir / "zh_normalization"
    if zh_dir.is_dir():
        parent = str(assets_dir)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        if "text" not in sys.modules:
            text_pkg = types.ModuleType("text")
            text_pkg.__path__ = [parent]
            sys.modules["text"] = text_pkg
        from zh_normalization.char_convert import tranditional_to_simplified
        from zh_normalization.text_normlization import TextNormalizer
        normalizer = TextNormalizer()
    else:
        tranditional_to_simplified = lambda s: s
        normalizer = None

    ts_path = assets_dir / "tone_sandhi.py"
    if ts_path.is_file():
        ts_mod = _load_module_from_path("_sovitskit_ov_tone_sandhi", ts_path)
        tone_modifier = ts_mod.ToneSandhi()
    else:
        tone_modifier = None
    return normalizer, tranditional_to_simplified, tone_modifier


def _load_english_lexicon(assets_dir):
    assets_dir = Path(assets_dir)
    lex = {}
    cmu = assets_dir / "cmudict.rep"
    if cmu.is_file():
        with open(cmu, "r", encoding="utf-8", errors="ignore") as f:
            for idx, raw in enumerate(f, 1):
                if idx < 57:
                    continue
                line = raw.strip()
                if "  " not in line:
                    continue
                w, phs = line.split("  ", 1)
                lex[w.lower()] = phs.split(" ")
    fast = assets_dir / "cmudict-fast.rep"
    if fast.is_file():
        with open(fast, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                parts = raw.strip().split(" ")
                if len(parts) > 1 and parts[0].lower() not in lex:
                    lex[parts[0].lower()] = parts[1:]
    hot = assets_dir / "engdict-hot.rep"
    if hot.is_file():
        with open(hot, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                parts = raw.strip().split(" ")
                if len(parts) > 1:
                    lex[parts[0].lower()] = parts[1:]
    return lex


def _load_english_lexicon_compact(assets_dir):
    """Fast, low-RAM English CMU lexicon loader storing raw phone strings (split lazily per word lookup)."""
    assets_dir = Path(assets_dir)
    lex = {}
    cmu = assets_dir / "cmudict.rep"
    if cmu.is_file():
        lines = cmu.read_text(encoding="utf-8", errors="ignore").splitlines()[56:]
        for raw in lines:
            line = raw.strip()
            pos = line.find("  ")
            if pos > 0:
                lex[line[:pos].lower()] = line[pos + 2 :]
    fast = assets_dir / "cmudict-fast.rep"
    if fast.is_file():
        for raw in fast.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            pos = line.find(" ")
            if pos > 0:
                key = line[:pos].lower()
                if key not in lex:
                    lex[key] = line[pos + 1 :]
    hot = assets_dir / "engdict-hot.rep"
    if hot.is_file():
        for raw in hot.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            pos = line.find(" ")
            if pos > 0:
                lex[line[:pos].lower()] = line[pos + 1 :]
    return lex


_LETTER_PHONES = {
    "a": ["EY1"], "b": ["B", "IY1"], "c": ["S", "IY1"], "d": ["D", "IY1"], "e": ["IY1"],
    "f": ["EH1", "F"], "g": ["JH", "IY1"], "h": ["EY1", "CH"], "i": ["AY1"], "j": ["JH", "EY1"],
    "k": ["K", "EY1"], "l": ["EH1", "L"], "m": ["EH1", "M"], "n": ["EH1", "N"], "o": ["OW1"],
    "p": ["P", "IY1"], "q": ["K", "Y", "UW1"], "r": ["AA1", "R"], "s": ["EH1", "S"], "t": ["T", "IY1"],
    "u": ["Y", "UW1"], "v": ["V", "IY1"], "w": ["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
    "x": ["EH1", "K", "S"], "y": ["W", "AY1"], "z": ["Z", "IY1"],
}


def _segment_languages_simple(text, language):
    """Lightweight zh/en splitter used when split-lang is unavailable or language is fixed."""
    if language == "en":
        return [("en", text)]
    if language == "all_zh":
        return [("zh", text)]
    # Split ASCII English word runs from Chinese/CJK text
    parts = _EN_SPLIT_RE.split(text)
    out = []
    for part in parts:
        if not part:
            continue
        is_en = bool(_EN_ALPHA_RE.search(part)) and not bool(_CJK_RE.search(part))
        lang_tag = "en" if is_en else ("zh" if language in ("zh", "auto", "") else language)
        if out and out[-1][0] == lang_tag:
            out[-1] = (lang_tag, out[-1][1] + part)
        else:
            out.append((lang_tag, part))
    return out or [("zh", text)]


def verify_frontend_manifest(directory):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        raise FrontendCompatibilityError(f"Missing or unreadable ov-frontend manifest: {exc}") from exc
    if not manifest.get("validated") or manifest.get("graphVersion") != GRAPH_VERSION:
        raise FrontendCompatibilityError(
            f"Incompatible or unvalidated ov-frontend manifest (graphVersion={manifest.get('graphVersion')!r})"
        )
    files_map = manifest.get("files")
    if not isinstance(files_map, dict):
        raise FrontendCompatibilityError("ov-frontend manifest missing 'files' checksum map")
    for req_name in REQUIRED_FRONTEND_FILES:
        if req_name not in files_map:
            raise FrontendCompatibilityError(f"ov-frontend manifest missing required file: {req_name}")
        fp = directory / req_name
        if not fp.is_file():
            raise FrontendCompatibilityError(f"Missing required ov-frontend file: {req_name}")
        if sha256(fp) != files_map[req_name]:
            raise FrontendCompatibilityError(f"ov-frontend SHA-256 mismatch for {req_name}; rebuild with prepare-ov-frontend")
    return manifest


class OvTextFrontend:
    """Zero-PyTorch Chinese/English text frontend backed by shared ov.Core() (G2PW + 22L BERT)."""

    def __init__(self, directory, config, ov_core=None):
        self.directory = Path(directory)
        self.assets_dir = self.directory / "assets"
        self.manifest = verify_frontend_manifest(self.directory)

        if ov_core is None:
            import openvino as ov
            ov_core = ov.Core()
            cache_dir = config.get("ovCacheDirectory")
            if not cache_dir and config.get("stateDir"):
                cache_dir = str(Path(config["stateDir"]) / "cache" / "openvino")
            if cache_dir:
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                ov_core.set_property({"CACHE_DIR": str(cache_dir)})

        threads = resolve_ov_threads(config)
        self.ov_threads = threads
        bert_prec = str(config.get("ovBertPrecision") or "bf16").strip().lower()
        if bert_prec not in VALID_BERT_PRECISIONS:
            raise ValueError(f"Unsupported ovBertPrecision: {bert_prec!r}")
        self.bert_precision = bert_prec
        self.ov_core = ov_core

        self.tokenizer = WordPieceTokenizer(self.directory / "vocab.txt")
        self.normalizer, self.t2s_fn, self.tone_modifier = _load_bundled_zh_helpers(self.assets_dir)
        self.g2pw = OvG2PW(self.directory, self.tokenizer, ov_core, threads=threads, precision=bert_prec, t2s_fn=self.t2s_fn)
        self.bert = OvBert22L(self.directory, self.tokenizer, ov_core, threads=threads, precision=bert_prec)

        ocp_path = self.assets_dir / "opencpop-strict.txt"
        self.pinyin_to_symbol_map = {}
        for line in ocp_path.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                k, v = line.split("\t", 1)
                self.pinyin_to_symbol_map[k] = v.strip()

        # Pre-load compact English CMU lexicon at startup to avoid first-request spikes on mixed zh+en input.
        self._en_lexicon = _load_english_lexicon_compact(self.assets_dir)

        from pypinyin.contrib.tone_convert import to_finals_tone3, to_initials
        self._to_initials = to_initials
        self._to_finals_tone3 = to_finals_tone3
        self._py_split_cache = {}

        import jieba_fast
        jieba_fast.setLogLevel(logging.CRITICAL)
        import jieba_fast.posseg as psg
        self._psg = psg

        self._lock = threading.RLock()
        self._prefetch_lock = threading.Lock()
        self._prefetch_executor = None
        self._prefetch_futures = {}
        self._prefetch_results = collections.OrderedDict()
        self._prefetch_generation = 0
        self._prefetch_max_entries = 32

        if not config.get("_skipFrontendWarmup"):
            self._warmup()

    def _warmup(self):
        """Pre-warm jieba_fast dictionary, CMU lexicon, G2PW, and 22L BERT so Request #1 has zero lazy-init spikes."""
        self._psg.lcut("你好")
        self._g2p_en("AMD")
        self.segment_and_extract("你好，世界。", language="zh")
        self.g2pw.calls = 0
        self.bert.calls = 0

    def _segment_languages(self, text, language):
        return _segment_languages_simple(text, language)

    def _replace_punctuation_zh(self, text):
        text = text.replace("嗯", "恩").replace("呣", "母")
        replaced = _REP_MAP_RE.sub(lambda m: REP_MAP[m.group()], text)
        return _NON_ZH_PUNC_RE.sub("", replaced)

    def _normalize_zh(self, text):
        if self.normalizer is not None:
            sentences = self.normalizer.normalize(text)
            dest = "".join(self._replace_punctuation_zh(s) for s in sentences)
        else:
            dest = self._replace_punctuation_zh(text)
        return replace_consecutive_punctuation(dest)

    def _merge_erhua(self, initials, finals, word, pos):
        for i, phn in enumerate(finals):
            if i == len(finals) - 1 and word[i] == "儿" and phn == "er1":
                finals[i] = "er2"
        if word not in MUST_ERHUA and (word in NOT_ERHUA or pos in {"a", "j", "nr"}):
            return initials, finals
        if len(finals) != len(word):
            return initials, finals
        new_i, new_f = [], []
        for i, phn in enumerate(finals):
            if (
                i == len(finals) - 1
                and word[i] == "儿"
                and phn in {"er2", "er5"}
                and word[-2:] not in NOT_ERHUA
                and new_f
            ):
                phn = "er" + new_f[-1][-1]
            new_i.append(initials[i])
            new_f.append(phn)
        return new_i, new_f

    def _split_zh_g2p_segments(self, norm_text):
        segments = [seg for seg in _G2P_ZH_SPLIT_RE.split(norm_text) if seg.strip() != ""]
        processed = [_ASCII_ALPHA_RE.sub("", seg) for seg in segments]
        batch_inputs = [seg for seg in processed if seg]
        return processed, batch_inputs

    def _g2p_zh(self, norm_text, precomputed=None):
        if precomputed is not None:
            processed, g2pw_results = precomputed
        else:
            processed, batch_inputs = self._split_zh_g2p_segments(norm_text)
            g2pw_results = self.g2pw(batch_inputs) if batch_inputs else []
        cursor = 0
        py_cache = self._py_split_cache
        to_init = self._to_initials
        to_fin = self._to_finals_tone3

        phones_list = []
        word2ph = []
        for seg in processed:
            pinyins = g2pw_results[cursor] if seg else []
            if seg:
                cursor += 1
            seg_cut = self._psg.lcut(seg)
            if self.tone_modifier is not None:
                seg_cut = self.tone_modifier.pre_merge_for_modify(seg_cut)

            initials = []
            finals = []
            pre_len = 0
            for word, pos in seg_cut:
                now_len = pre_len + len(word)
                if pos == "eng":
                    pre_len = now_len
                    continue
                word_pys = self.g2pw.correct_pronunciation(word, pinyins[pre_len:now_len])
                sub_i, sub_f = [], []
                for py in word_pys:
                    if py and py[0].isalpha():
                        pair = py_cache.get(py)
                        if pair is None:
                            pair = (to_init(py), to_fin(py, neutral_tone_with_five=True))
                            py_cache[py] = pair
                        sub_i.append(pair[0])
                        sub_f.append(pair[1])
                    else:
                        sub_i.append(py)
                        sub_f.append(py)
                pre_len = now_len
                if self.tone_modifier is not None:
                    sub_f = self.tone_modifier.modified_tone(word, pos, sub_f)
                sub_i, sub_f = self._merge_erhua(sub_i, sub_f, word, pos)
                initials.extend(sub_i)
                finals.extend(sub_f)

            for c, v in zip(initials, finals):
                if c == v:
                    phones_list.append(c)
                    word2ph.append(1)
                else:
                    v_no_tone = v[:-1]
                    tone = v[-1]
                    py = c + v_no_tone
                    if c:
                        v_rep = {"uei": "ui", "iou": "iu", "uen": "un"}
                        if v_no_tone in v_rep:
                            py = c + v_rep[v_no_tone]
                    else:
                        p_rep = {"ing": "ying", "i": "yi", "in": "yin", "u": "wu"}
                        if py in p_rep:
                            py = p_rep[py]
                        else:
                            s_rep = {"v": "yu", "e": "e", "i": "y", "u": "w"}
                            if py and py[0] in s_rep:
                                py = s_rep[py[0]] + py[1:]
                    mapped = self.pinyin_to_symbol_map.get(py)
                    if mapped:
                        new_c, new_v = mapped.split(" ")
                        phones_list.extend([new_c, new_v + tone])
                        word2ph.append(2)
                    else:
                        phones_list.append("UNK")
                        word2ph.append(1)
        return phones_list, word2ph

    def _g2p_en(self, text):
        if self._en_lexicon is None:
            self._en_lexicon = _load_english_lexicon_compact(self.assets_dir)
        norm = _EN_PUNC_SUB_RE.sub(",", text)
        norm = norm.replace("。", ".").replace("！", "!").replace("？", "?")
        tokens = _EN_TOKEN_RE.findall(norm)
        phones = []
        lex = self._en_lexicon
        for tok in tokens:
            low = tok.lower()
            if not _EN_LOWER_ALPHA_RE.search(low):
                phones.append(tok if tok in SYMBOL_TO_ID_V2 else ",")
            elif low in lex:
                val = lex[low]
                phones.extend(val.split(" ") if isinstance(val, str) else val)
            elif low.endswith("'s") and low[:-2] in lex:
                val = lex[low[:-2]]
                base = val.split(" ") if isinstance(val, str) else list(val)
                base.append("S" if base and base[-1] in ("P", "T", "K", "F", "TH", "HH") else "Z")
                phones.extend(base)
            else:
                for ch in low:
                    if ch in _LETTER_PHONES:
                        phones.extend(_LETTER_PHONES[ch])
        if len(phones) < 4:
            phones = [","] + phones
        return phones, norm

    def segment_and_extract(self, text, language="zh", final=False):
        import numpy as np
        bert_ms = 0.0
        with self._lock:
            t_start = time.perf_counter()
            cleaned = _MULTI_SPACE_RE.sub(" ", text)
            lang_segments = self._segment_languages(cleaned, language)

            # Losslessly batch G2PW across multiple Chinese segments in a mixed-language clause
            # while keeping each segment's exact norm_text, sub-segment strings, and BERT context.
            prepared = []
            all_zh_batch_inputs = []
            for seg_lang, seg_txt in lang_segments:
                eff_lang = seg_lang.replace("all_", "")
                if eff_lang == "zh":
                    norm_txt = self._normalize_zh(seg_txt)
                    if not norm_txt:
                        continue
                    processed, batch_inputs = self._split_zh_g2p_segments(norm_txt)
                    start_idx = len(all_zh_batch_inputs)
                    all_zh_batch_inputs.extend(batch_inputs)
                    end_idx = len(all_zh_batch_inputs)
                    prepared.append(("zh", norm_txt, processed, start_idx, end_idx))
                else:
                    prepared.append((eff_lang, seg_txt, None, 0, 0))

            all_g2pw_results = self.g2pw(all_zh_batch_inputs) if all_zh_batch_inputs else []

            phones_all = []
            bert_list = []
            norm_list = []
            for eff_lang, seg_payload, processed, start_idx, end_idx in prepared:
                if eff_lang == "zh":
                    norm_txt = seg_payload
                    seg_g2pw = all_g2pw_results[start_idx:end_idx]
                    ph_syms, word2ph = self._g2p_zh(norm_txt, precomputed=(processed, seg_g2pw))
                    ph_ids = [SYMBOL_TO_ID_V2.get(s, SYMBOL_TO_ID_V2["UNK"]) for s in ph_syms]
                    t_b = time.perf_counter()
                    bert_feat = self.bert.extract(norm_txt, word2ph)
                    bert_ms += (time.perf_counter() - t_b) * 1000.0
                else:
                    ph_syms, norm_txt = self._g2p_en(seg_payload)
                    ph_ids = [SYMBOL_TO_ID_V2.get(s, SYMBOL_TO_ID_V2["UNK"]) for s in ph_syms]
                    bert_feat = np.zeros((1024, len(ph_ids)), dtype=np.float32)
                phones_all.extend(ph_ids)
                bert_list.append(bert_feat)
                norm_list.append(norm_txt)

            if not bert_list:
                return [], np.zeros((1024, 0), dtype=np.float32), "", dict(frontendMs=0.0, bertMs=0.0)
            bert = np.concatenate(bert_list, axis=1) if len(bert_list) > 1 else bert_list[0]
            norm_text = "".join(norm_list)
            if not final and len(phones_all) < 6:
                return self.segment_and_extract("." + text, language, final=True)
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return phones_all, bert, norm_text, dict(frontendMs=max(0.0, total_ms - bert_ms), bertMs=bert_ms)

    def pre_seg_text(self, text, language="zh", text_split_method="cut5"):
        return pre_seg_text(text, lang=language, text_split_method=text_split_method)

    def prefetch_texts(self, texts, language="zh"):
        if not texts:
            return 0
        submitted = 0
        with self._prefetch_lock:
            gen = self._prefetch_generation
            if self._prefetch_executor is None:
                self._prefetch_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="sovitskit-ov-prefetch"
                )
            for txt in texts:
                if not isinstance(txt, str) or not txt:
                    continue
                key = (txt, language)
                if key in self._prefetch_results or key in self._prefetch_futures:
                    continue
                if len(self._prefetch_results) + len(self._prefetch_futures) >= self._prefetch_max_entries:
                    break

                def _job(t=txt, lang=language, expected_gen=gen, cache_key=key):
                    with self._prefetch_lock:
                        if self._prefetch_generation != expected_gen:
                            return None
                    res = self.segment_and_extract(t, lang)
                    with self._prefetch_lock:
                        if self._prefetch_generation == expected_gen and cache_key in self._prefetch_futures:
                            self._prefetch_futures.pop(cache_key, None)
                            while len(self._prefetch_results) >= self._prefetch_max_entries:
                                self._prefetch_results.popitem(last=False)
                            self._prefetch_results[cache_key] = res
                    return res

                self._prefetch_futures[key] = self._prefetch_executor.submit(_job)
                submitted += 1
        return submitted

    def get_prefetched_or_extract(self, text, language="zh"):
        key = (text, language)
        future = None
        with self._prefetch_lock:
            if key in self._prefetch_results:
                return self._prefetch_results.pop(key)
            future = self._prefetch_futures.pop(key, None)
        if future is not None:
            try:
                res = future.result()
            except concurrent.futures.CancelledError:
                res = None
            with self._prefetch_lock:
                self._prefetch_results.pop(key, None)
            if res is not None:
                return res
        return self.segment_and_extract(text, language)

    def clear_prefetch(self):
        with self._prefetch_lock:
            self._prefetch_generation += 1
            futures = list(self._prefetch_futures.values())
            self._prefetch_futures.clear()
            self._prefetch_results.clear()
        for fut in futures:
            fut.cancel()

    def close(self):
        self.clear_prefetch()
        if self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=False)
            self._prefetch_executor = None


# ---------------------------------------------------------------------------
# Pure-NumPy reference_native.npz loader (accepts dir or direct .npz file)
# ---------------------------------------------------------------------------
def load_reference_native(ref_path):
    """Load pre-extracted pure-NumPy reference features (directory with manifest.json or .npz file)."""
    import numpy as np
    path = Path(ref_path)
    if path.is_dir():
        npz_path = path / "reference_native.npz"
        manifest_path = path / "manifest.json"
    elif path.is_file():
        npz_path = path
        manifest_path = path.with_name("manifest.json")
    else:
        raise FrontendCompatibilityError(f"referenceNativePath does not exist: {path}")

    if not npz_path.is_file():
        raise FrontendCompatibilityError(f"Missing reference_native.npz at {npz_path}")

    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FrontendCompatibilityError(f"Unreadable reference manifest: {exc}") from exc
        if not manifest.get("validated") or manifest.get("graphVersion") != REF_GRAPH_VERSION:
            raise FrontendCompatibilityError(
                f"Invalid or unvalidated reference manifest (graphVersion={manifest.get('graphVersion')!r})"
            )
        expected_sha = manifest.get("referenceSha256")
        if not expected_sha or sha256(npz_path) != expected_sha:
            raise FrontendCompatibilityError("reference_native.npz SHA-256 mismatch; rebuild with prepare-ov-frontend")
    elif path.is_dir():
        raise FrontendCompatibilityError(f"Missing reference manifest.json in {path}")

    with np.load(npz_path, allow_pickle=False) as data:
        required = ("prompt_semantic", "ge", "ge512", "ref_phones", "ref_bert")
        for key in required:
            if key not in data:
                raise FrontendCompatibilityError(f"reference_native.npz missing required array: {key}")
        result = {
            "prompt_semantic": np.ascontiguousarray(data["prompt_semantic"], dtype=np.int64),
            "ge": np.ascontiguousarray(data["ge"], dtype=np.float32),
            "ge512": np.ascontiguousarray(data["ge512"], dtype=np.float32),
            "ref_phones": np.ascontiguousarray(data["ref_phones"], dtype=np.int64).reshape(-1),
            "ref_bert": np.ascontiguousarray(data["ref_bert"], dtype=np.float32),
            "ref_text": str(data["ref_text"].item()) if "ref_text" in data else "",
            "ref_norm_text": str(data["ref_norm_text"].item()) if "ref_norm_text" in data else "",
            "ref_language": str(data["ref_language"].item()) if "ref_language" in data else "zh",
        }
        if "refer_spec" in data:
            result["refer_spec"] = np.ascontiguousarray(data["refer_spec"], dtype=np.float32)
        if "sv_emb" in data:
            result["sv_emb"] = np.ascontiguousarray(data["sv_emb"], dtype=np.float32)
    return result
