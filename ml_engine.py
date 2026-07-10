import torch

try:
    from transformers import pipeline
except Exception:  # pragma: no cover - used for optional dependency fallback
    pipeline = None


class LLMEngine:
    def __init__(self):
        self.pipe = None
        self.fallback_mode = False

    def load_model(self):
        """Loads the model into memory. This happens only once."""
        if self.pipe is not None or self.fallback_mode:
            return

        print("Loading model...")
        if pipeline is None:
            self.fallback_mode = True
            print("Transformers is unavailable; using fallback mode.")
            return

        try:
            model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            self.pipe = pipeline(
                "text-generation",
                model=model_id,
                dtype=torch.float32,
                device="cpu",
            )
            print("Model loaded successfully.")
        except Exception as exc:
            self.fallback_mode = True
            print(f"Model unavailable, using fallback mode: {exc}")

    def generate(self, prompt: str, max_new_tokens: int = 256):
        """Generates text based on the prompt provided."""
        if self.pipe is None and not self.fallback_mode:
            self.load_model()

        if self.fallback_mode:
            return f"Fallback response to: {prompt[:120]}"

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        prompt_formatted = self.pipe.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        outputs = self.pipe(
            prompt_formatted,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
        )
        generated_text = outputs[0]["generated_text"]
        return generated_text[len(prompt_formatted):]


llm_engine = LLMEngine()