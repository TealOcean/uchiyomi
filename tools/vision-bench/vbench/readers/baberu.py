"""Baberu v1.2 ONNX reader. Qualification assumptions are marked UNVERIFIED below.

Card: genshiai-daichi/baberu-ocr/blob/b9868433dbda3ed9ba1357d008599ff4ada873d5/README.md
Only the pinned card was available for inspection; no model was run to infer its ABI.
"""
import json
import os
import re
import unicodedata

import numpy as np
from PIL import Image

from .. import fetch


def _canonical(name):
    name = re.sub(r"^(past_key_values|present_key_values|past|present)[._/]?", "", name)
    return re.sub(r"[._/]", "", name)


def _dtype(meta):
    return {"tensor(float)": np.float32, "tensor(float16)": np.float16,
            "tensor(int64)": np.int64, "tensor(int32)": np.int32,
            "tensor(bool)": np.bool_}[meta.type]


class Adapter:
    name = "baberu"
    batch_size = 1

    def load(self):
        os.environ["HF_HUB_OFFLINE"] = "1"
        path = fetch.model_dir("baberu")
        import onnxruntime as ort

        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("required provider unavailable: CoreMLExecutionProvider")
        cache = fetch.bench_root() / "coreml-cache"
        cache.mkdir(parents=True, exist_ok=True)
        options = dict(ModelFormat="MLProgram", MLComputeUnits=os.environ.get("BENCH_COREML_UNITS", "ALL"),
                       ModelCacheDirectory=str(cache))
        def session(name):
            return ort.InferenceSession(str(path / "onnx" / name), providers=["CoreMLExecutionProvider"],
                                        provider_options=[options])
        self.vision = session("vision_fp16.onnx")
        self.prefill = session("decoder_prefill_int8.onnx")
        self.step = session("decoder_step_int8.onnx")
        cfg = json.loads((path / "config.json").read_text())
        tokenizer = json.loads((path / "tokenizer/tokenizer_config.json").read_text())
        vocab = json.loads((path / "tokenizer/vocab.json").read_text())
        # UNVERIFIED: card says character vocabulary, but omits its JSON schema. Accept explicit common schemas.
        if isinstance(vocab, dict):
            vocab = vocab.get("token_to_id", vocab.get("char_to_id", vocab.get("vocab", vocab)))
        if isinstance(vocab, list):
            self.chars = dict(enumerate(vocab))
        elif isinstance(vocab, dict) and all(type(v) is int for v in vocab.values()):
            self.chars = {value: key for key, value in vocab.items()}
        elif isinstance(vocab, dict) and all(str(k).isdigit() and isinstance(v, str) for k, v in vocab.items()):
            self.chars = {int(key): value for key, value in vocab.items()}
        else:
            raise ValueError("unsupported pinned character vocabulary schema")
        if any(not isinstance(v, str) for v in self.chars.values()):
            raise ValueError("invalid pinned character vocabulary")
        ids = {value: key for key, value in self.chars.items()}
        def special(name):
            value = tokenizer.get(name + "_token_id", cfg.get(name + "_token_id"))
            token = tokenizer.get(name + "_token", "<" + name + ">")
            if isinstance(token, dict):
                token = token["content"]
            if value is None:
                value = ids.get(token)
            if type(value) is not int or value not in self.chars:
                raise ValueError("missing pinned special token: " + name)
            return value
        # UNVERIFIED: special IDs come from explicit config or named vocab entries, never guessed integers.
        self.bos, self.eos = special("bos"), special("eos")
        self.specials = {i for token, i in ids.items() if token.startswith("<") and token.endswith(">")}
        self.specials.update((self.bos, self.eos))
        # UNVERIFIED: absent an explicit generation limit, 256 tokens matches the card's training-label limit.
        self.max_tokens = int(cfg.get("max_new_tokens", 256))

    def _vision(self, image):
        meta, = self.vision.get_inputs()
        # UNVERIFIED: card specifies 224x224 + DINOv2, but not resize/padding/interpolation/normalization.
        # Most likely: RGB aspect-preserving white letterbox, bicubic, ImageNet mean/std, NCHW.
        image = image.convert("RGB")
        ratio = min(224 / image.width, 224 / image.height)
        size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
        canvas = Image.new("RGB", (224, 224), "white")
        canvas.paste(image.resize(size, Image.Resampling.BICUBIC), ((224-size[0])//2, (224-size[1])//2))
        array = np.asarray(canvas, dtype=np.float32) / 255
        array = (array - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        outputs = self.vision.run(None, {meta.name: array.transpose(2, 0, 1)[None].astype(_dtype(meta))})
        return {meta.name: value for meta, value in zip(self.vision.get_outputs(), outputs)}

    def _decode_call(self, session, token, vision, state):
        # UNVERIFIED: actual ABI is read from the verified sessions on load/use, not established by the card.
        # Assume vision-prefill + BOS then single-token cached decode. Unknown inputs fail closed.
        feeds = {}
        cache = {_canonical(k): v for k, v in state.items() if "logit" not in k}
        cached = [v for k, v in state.items() if re.search(r"past|present|cache", k) and v.ndim >= 3]
        length = cached[0].shape[2] if cached else next(iter(vision.values())).shape[1]
        for meta in session.get_inputs():
            name = meta.name
            if name in {"input_ids", "token_ids", "token", "tokens"}:
                value = np.array([[token]])
                if len(meta.shape) == 1:
                    value = value[0]
            elif name in vision:
                value = vision[name]
            elif name in {"image_embeds", "image_features", "vision_features", "encoder_hidden_states", "inputs_embeds", "memory"} and len(vision) == 1:
                value = next(iter(vision.values()))
            elif _canonical(name) in cache:
                value = cache[_canonical(name)]
            elif name in {"position_ids", "cache_position", "position"}:
                # UNVERIFIED: cache tensors use [batch, heads, sequence, head_dim]; positions count vision prefix.
                value = np.full([1] * len(meta.shape), length)
            elif name == "attention_mask":
                # UNVERIFIED: exported attention_mask is a 2D keep-mask including prefix and the new token.
                value = np.ones((1, length + 1))
            else:
                raise ValueError("unsupported Baberu ONNX input: " + name)
            feeds[name] = np.asarray(value, dtype=_dtype(meta))
        values = session.run(None, feeds)
        outputs = {m.name: value for m, value in zip(session.get_outputs(), values)}
        matches = [v for k, v in outputs.items() if "logits" in k]
        if len(matches) != 1:
            raise ValueError("Baberu decoder must expose logits")
        logits = matches[0].reshape(-1, matches[0].shape[-1])[-1].astype(np.float32)
        return logits, outputs

    def _one(self, image):
        vision = self._vision(image)
        logits, state = self._decode_call(self.prefill, self.bos, vision, {})
        tokens = []
        for _ in range(self.max_tokens):
            # Card: greedy, repetition_penalty=1.2, per-character/symbol run caps 12/16.
            # UNVERIFIED: penalty applies once to each previously emitted token (standard HF convention).
            for value in set(tokens):
                logits[value] = logits[value] * 1.2 if logits[value] < 0 else logits[value] / 1.2
            token = int(logits.argmax())
            if token == self.eos:
                break
            if token not in self.chars:
                raise ValueError("decoded token absent from pinned vocabulary")
            tokens.append(token)
            char = self.chars[token]
            limit = 12 if char and unicodedata.category(char[0])[0] in {"L", "N"} else 16
            if len(tokens) >= limit and all(t == token for t in tokens[-limit:]):
                break
            logits, state = self._decode_call(self.step, token, vision, state)
        return "".join(self.chars[t] for t in tokens if t not in self.specials)

    def read(self, images):
        return [self._one(im) if min(im.size) > 3 else "" for im in images]
