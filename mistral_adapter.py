"""
MISTRAL ADAPTER — Drop-in replacement per anthropic.Anthropic()

Adatta l'API Mistral (via openai-compatible endpoint) alla stessa
interfaccia usata nel progetto. Permette di swappare provider senza
toccare il codice del terminale.

Setup:
  pip install openai --break-system-packages
  export MISTRAL_API_KEY="la-tua-chiave-da-console.mistral.ai"
"""

import os
from openai import OpenAI


class _TextBlock:
    def __init__(self, text):
        self.text = text


class _Response:
    def __init__(self, text):
        self.content = [_TextBlock(text)]


class _StreamWrapper:
    def __init__(self, response_stream):
        self._stream = response_stream

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    @property
    def text_stream(self):
        for chunk in self._stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class _Messages:

    def __init__(self):
        self._client = OpenAI(
            api_key=os.environ.get("MISTRAL_API_KEY", ""),
            base_url="https://api.mistral.ai/v1",
        )

    def _build_messages(self, messages, system=None):
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block["text"])
                    elif isinstance(block, str):
                        text_parts.append(block)
                content = "\n".join(text_parts)
            msgs.append({"role": role, "content": content})
        return msgs

    def create(self, model=None, max_tokens=250, temperature=0.8,
               messages=None, system=None, **kwargs):
        msgs = self._build_messages(messages or [], system)
        response = self._client.chat.completions.create(
            model=model,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=min(temperature, 2.0),
            stream=False,
        )
        text = response.choices[0].message.content or ""
        return _Response(text)

    def stream(self, model=None, max_tokens=250, temperature=0.8,
               messages=None, system=None, **kwargs):
        msgs = self._build_messages(messages or [], system)
        response = self._client.chat.completions.create(
            model=model,
            messages=msgs,
            max_tokens=max_tokens,
            temperature=min(temperature, 2.0),
            stream=True,
        )
        return _StreamWrapper(response)


class APIError(Exception):
    pass


class GeminiAsAnthropic:
    APIError = APIError

    def __init__(self, **kwargs):
        self.messages = _Messages()


Anthropic = GeminiAsAnthropic
