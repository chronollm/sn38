"""Multi-architecture model loader.

Detects architecture from config.json and returns (model, tokenizer).
The model exposes a unified interface: forward(), encode(), decode(),
eos_token_ids, pad_token_id.

Supported:
- Registered architectures (sn38/architectures/) → AutoModelForCausalLM
- Any HuggingFace built-in model → AutoModelForCausalLM + AutoTokenizer
"""

import os

import torch
import torch.nn as nn

import sn38.architectures  # registration is lazy; see load_model

_ANSWER_SYSTEM_PROMPT = "Complete the sentence with a short answer. Do not repeat the prompt."

_EVAL_BATCH_SIZE = None


def eval_batch_size():
    """Batch size for this process, from total VRAM. Computed once."""
    global _EVAL_BATCH_SIZE
    if _EVAL_BATCH_SIZE is None:
        if not torch.cuda.is_available():
            # CPU decode is DRAM-bandwidth-bound: the weights are streamed once
            # per generation step whatever the batch, so a small batch wastes most
            # of the bandwidth. Keep it a constant - it changes generated text.
            _EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", 64))
        else:
            gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            _EVAL_BATCH_SIZE = 64 if gb >= 120 else 32 if gb >= 60 else 16 if gb >= 20 else 8
    return _EVAL_BATCH_SIZE


class _HFWrapper(nn.Module):
    """Wraps a HuggingFace CausalLM with a unified interface."""

    def __init__(self, hf_model, tokenizer):
        super().__init__()
        self.hf_model = hf_model
        self.tokenizer = tokenizer
        # stop tokens: from model config or tokenizer
        stop = getattr(hf_model.config, "eos_token_id", None) or tokenizer.eos_token_id
        if stop is None:
            self.stop_token_ids = set()
        elif isinstance(stop, list):
            self.stop_token_ids = set(stop)
        else:
            self.stop_token_ids = {stop}
        # pad token: for batched scoring, just needs a valid filler token ID
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
        self.bos_token_id = tokenizer.bos_token_id

    @torch.inference_mode()
    def forward(self, input_ids):
        return self.hf_model(input_ids).logits

    def encode(self, text, add_special_tokens=False):
        ids = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return list(ids) if not isinstance(ids, list) else ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=50, temperature=None, top_k=None, do_sample=None, seed=None):
        """Generate a completion for a single prompt.

        prompt: input text.
        max_new_tokens: max number of tokens to generate.
        temperature: sampling temperature, forwarded only if set.
        top_k: top-k sampling cutoff, forwarded only if set.
        do_sample: force sampling on/off, forwarded only if set.
        seed: RNG seed.
        """

        generate_kwargs = {}
        if temperature is not None:
            generate_kwargs["temperature"] = temperature
        if top_k is not None:
            generate_kwargs["top_k"] = top_k
        if do_sample is not None:
            generate_kwargs["do_sample"] = do_sample
        if seed is not None:
            # transformers' generate() takes no per-call generator/seed argument,
            # so seeding can only be done through the global RNG.
            torch.manual_seed(seed)

        if self.tokenizer.chat_template:
            inputs = self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
            )["input_ids"].to(self.hf_model.device)
        else:
            inputs = torch.tensor([self.encode(prompt, add_special_tokens=True)], device=self.hf_model.device)

        out = self.hf_model.generate(inputs, max_new_tokens=max_new_tokens, pad_token_id=self.pad_token_id, **generate_kwargs)
        return self.decode(out[0, inputs.shape[1]:].tolist(), skip_special_tokens=True).strip()

    def generate_batch(self, prompts, max_new_tokens=100, batch_size=None, **kwargs):
        """Generate completions for many prompts, in chunks of batch_size."""
        bs = batch_size or eval_batch_size()
        out = []
        for i in range(0, len(prompts), bs):
            out += self._generate_chunk(prompts[i:i + bs], max_new_tokens, **kwargs)
        return out

    @torch.inference_mode()
    def _generate_chunk(self, prompts, max_new_tokens, **kwargs):
        """One batched forward pass over prompts."""
        all_ids = []
        for prompt in prompts:
            if self.tokenizer.chat_template:
                ids = self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": _ANSWER_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    add_generation_prompt=True,
                    tokenize=True,
                )
                if not isinstance(ids, (list, tuple)):   # BatchEncoding on some versions
                    ids = ids["input_ids"]
                if ids and isinstance(ids[0], (list, tuple)):
                    ids = ids[0]
                ids = list(ids)
            else:
                ids = self.encode(prompt, add_special_tokens=True)
            all_ids.append(ids)

        # left padding: a decoder-only model must generate from the last real token
        max_len = max(len(ids) for ids in all_ids)
        padded, attention_mask = [], []
        for ids in all_ids:
            pad_len = max_len - len(ids)
            padded.append([self.pad_token_id] * pad_len + ids)
            attention_mask.append([0] * pad_len + [1] * len(ids))

        input_ids = torch.tensor(padded, device=self.hf_model.device)
        attn_mask = torch.tensor(attention_mask, device=self.hf_model.device)
        out = self.hf_model.generate(
            input_ids, attention_mask=attn_mask,
            max_new_tokens=max_new_tokens, pad_token_id=self.pad_token_id, **kwargs,
        )
        return [self.decode(out[i, input_ids.shape[1]:].tolist(), skip_special_tokens=True).strip()
                for i in range(len(prompts))]

    def parameters(self):
        return self.hf_model.parameters()

    def inner_state_dict(self):
        return self.hf_model.state_dict()


def load_model(model_path: str, device: torch.device) -> tuple:
    """Load a model from a local directory. Returns (model, tokenizer).

    The model has a unified interface: forward(), encode(), decode(),
    eos_token_ids, pad_token_id. No need to handle tokenizer differences externally.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sn38.architectures.register_for(model_path)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, trust_remote_code=False,
    )
    hf_model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    rows = hf_model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > rows:
        raise ValueError(f"tokenizer has {len(tokenizer)} tokens but embeddings only {rows}")
    return _HFWrapper(hf_model, tokenizer), tokenizer
