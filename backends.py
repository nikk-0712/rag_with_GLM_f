# transformers / llama.cpp / ollama adapters



import json, requests

class LLMResponse:
    def __init__(self, text: str): self.text = text

class TransformersGLM:
    def __init__(self, model_dir):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, device_map="auto",
            torch_dtype=("auto")
        )
    def generate(self, prompt: str, max_new_tokens=512):
        out = self.model.generate(**self.tok(prompt, return_tensors="pt").to(self.model.device),
                                  max_new_tokens=max_new_tokens, do_sample=False)
        return LLMResponse(self.tok.decode(out[0], skip_special_tokens=True))

class LlamaCppGLM:
    def __init__(self, gguf_path):
        from llama_cpp import Llama
        self.llm = Llama(model_path=gguf_path, n_ctx=32768, n_gpu_layers=-1)
    def generate(self, prompt: str, max_new_tokens=512):
        out = self.llm(prompt, max_tokens=max_new_tokens, temperature=0.0, stop=["</|assistant|>"])
        return LLMResponse(out["choices"][0]["text"])

class OllamaGLM:
    def __init__(self, model_tag):
        self.model = model_tag
    def generate(self, prompt: str, max_new_tokens=512):
        r = requests.post("http://127.0.0.1:11434/api/generate",
                          json={"model": self.model, "prompt": prompt,
                                "options":{"num_predict": max_new_tokens, "temperature": 0}},
                          stream=True, timeout=600)
        r.raise_for_status()
        text=""
        for line in r.iter_lines():
            if not line: continue
            text += json.loads(line.decode("utf-8")).get("response","")
        return LLMResponse(text.strip())
