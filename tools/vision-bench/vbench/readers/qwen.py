"""One PNG per OpenAI-compatible request, with explicit endpoint configuration."""
import base64
from io import BytesIO
import json
import math
import os
from urllib.request import Request, urlopen

PROMPT = "Transcribe the Japanese text in this image exactly. Reply with the text only."


class Adapter:
    name = "qwen"
    batch_size = 1

    def load(self):
        values = {}
        for key in ("BENCH_LLM_URL", "BENCH_LLM_KEY", "BENCH_LLM_MODEL"):
            value = os.environ.get(key, "").strip()
            if not value:
                raise ValueError(f"{key} is required")
            values[key] = value
        self.url = values["BENCH_LLM_URL"].rstrip("/")
        if not self.url.endswith("/chat/completions"):
            self.url += "/chat/completions"
        self.key, self.model = values["BENCH_LLM_KEY"], values["BENCH_LLM_MODEL"]
        self.timeout = float(os.environ.get("BENCH_LLM_TIMEOUT_S", "60"))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("BENCH_LLM_TIMEOUT_S must be positive and finite")

    def read(self, images):
        results = []
        for image in images:
            png = BytesIO()
            image.convert("RGB").save(png, format="PNG")
            data = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")
            body = dict(model=self.model, temperature=0, chat_template_kwargs={"enable_thinking": False},
                        messages=[dict(role="user", content=[dict(type="text", text=PROMPT),
                                  dict(type="image_url", image_url={"url": data})])])
            request = Request(self.url, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
            with urlopen(request, timeout=self.timeout) as response:
                content = json.load(response)["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("reader response must contain text")
            results.append(content.strip())
        return results
