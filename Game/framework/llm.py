import asyncio

from openai import AsyncOpenAI

from .evaluation import Ledger
from .evaluation.generation import Generation
from .evaluation.client import collect_stream, text_options, text_only
from .evaluation.usage import get

# Prefer the new google-genai SDK; fall back to google-generativeai if unavailable.
try:
    from google import genai as genai_new  # New SDK (google-genai)

    HAS_GOOGLE_GENAI = True
except Exception:
    genai_new = None
    HAS_GOOGLE_GENAI = False

try:
    import google.generativeai as genai  # Legacy SDK (google-generativeai)
except Exception:
    genai = None


def _record(brain, provider, response=None, text="", status="ok"):
    """Route every provider response through the per-run journal."""
    if not hasattr(brain, "ledger"):
        brain.ledger = Ledger()
    stage = getattr(brain, "usage_stage", "action")
    index = brain.ledger.record(
        stage,
        model=brain.model,
        actor=getattr(brain, "actor", "unknown"),
        turn=getattr(brain, "usage_turn", 1),
        attempt=getattr(brain, "usage_attempt", 1),
        text=text,
        provider=provider,
        response=response,
        status=status,
        visible_only=text_only(),
    )
    if stage == "message":
        brain.last_message_call = index if status == "ok" else None


class Chat:
    def __init__(
        self, base_url, api_key, model="gpt-4o-mini", stream=False, memory=False, generation=None
    ):
        self.model = model
        self.msg = []
        self.memory = memory
        self.sys_prompt = {"role": "system", "content": ""}
        self.stream = stream
        self.api_key = api_key
        self.base_url = base_url
        self.ledger = Ledger()
        self.usage_stage = "action"
        self.usage_turn = 1
        self.usage_attempt = 1
        self.last_message_call = None
        self.generation = generation or Generation.resolve(self.model)

    def jump_back(self):
        while len(self.msg) > 0 and self.msg[-1]["role"] == "assistant":
            self.msg = self.msg[:-1]
        if len(self.msg) > 0:
            self.msg = self.msg[:-1]

    def system(self, content):
        self.sys_prompt = {"role": "system", "content": content}

    async def generate(self, content):
        if not self.api_key:
            raise RuntimeError(f"Missing API key for model client: model={self.model}")
        self.msg.append({"role": "user", "content": content})
        options = dict(
            model=self.model,
            stream=self.stream,
            timeout=3600,
            messages=[self.sys_prompt] + (self.msg if self.memory else self.msg[-1:]),
        )
        options.update(self.generation.request(self.model))
        if getattr(self, "usage_stage", None) == "message":
            options.update(text_options())
        if self.stream:
            options["stream_options"] = {"include_usage": True}
        response = None
        try:
            async with AsyncOpenAI(
                api_key=self.api_key, base_url=self.base_url, max_retries=0
            ) as client:
                response = await client.chat.completions.create(**options)
                if self.stream:
                    response = collect_stream([chunk async for chunk in response])
            choices = get(response, "choices") or []
            if len(choices) != 1:
                raise ValueError("One completion per Game decision is required")
            text = get(get(choices[0], "message"), "content") or ""
        except Exception:
            _record(self, "openai", response, status="error")
            raise
        _record(self, "openai", response, text)
        self.msg.append({"role": "assistant", "content": text})
        return text


class GeminiChat:
    """Official Gemini API adapter with the same interface as Chat.
    - Prefers google-genai, with a legacy google-generativeai fallback.
    - Supports .system(), .generate(), .jump_back(), .msg and the shared ledger.
    - Async generate runs the synchronous SDK in a thread to avoid blocking.
    """

    def __init__(self, api_key, model="gemini-1.5-flash", stream=False, memory=False, generation=None):
        self.model = model
        self.msg = []
        self.memory = memory
        self.sys_prompt = {"role": "system", "content": ""}
        self.stream = stream  # Native Gemini returns a single response.
        self.api_key = api_key
        self.ledger = Ledger()
        self.usage_stage = "action"
        self.usage_turn = 1
        self.usage_attempt = 1
        self.last_message_call = None
        self.generation = generation or Generation.resolve(self.model)

        # Prefer the new SDK; otherwise use the legacy SDK.
        self._use_new_sdk = bool(HAS_GOOGLE_GENAI)
        if self._use_new_sdk:
            try:
                # The new SDK reads GEMINI_API_KEY/GOOGLE_API_KEY from the environment by default.
                self.client = genai_new.Client(api_key=self.api_key)
            except Exception:
                self._use_new_sdk = False
        if not self._use_new_sdk:
            if genai is None:
                raise ImportError(
                    "google-generativeai is not installed; run: pip install google-generativeai"
                )
            try:
                genai.configure(api_key=self.api_key)
            except Exception:
                pass

    def jump_back(self):
        while len(self.msg) > 0 and self.msg[-1]["role"] == "assistant":
            self.msg = self.msg[:-1]
        if len(self.msg) > 0:
            self.msg = self.msg[:-1]

    def system(self, content):
        self.sys_prompt = {"role": "system", "content": content or ""}

    def _to_gemini_contents(self, extra_user_text=None):
        """Convert internal message history to a Gemini contents list."""
        contents = []
        if self.memory:
            for m in self.msg:
                role = m.get("role")
                text = str(m.get("content") or "")
                if role == "user":
                    contents.append({"role": "user", "parts": [text]})
                elif role == "assistant":
                    contents.append({"role": "model", "parts": [text]})
        else:
            if extra_user_text is not None:
                contents.append({"role": "user", "parts": [str(extra_user_text)]})
        return contents

    async def generate(self, content):
        try:
            return await self._generate(content)
        except Exception:
            _record(self, "gemini", status="error")
            raise

    async def _generate(self, content):
        # Maintain consistent conversation history, matching the OpenAI adapter.
        self.msg.append({"role": "user", "content": content})

        options = self.generation.request(self.model, native_gemini=True)
        if self._use_new_sdk:
            # Run the new SDK's synchronous call in the thread pool.
            def _call_new():
                # Combine system prompt and conversation history.
                hist_lines = []
                sys_text = self.sys_prompt.get("content", "")
                if sys_text:
                    hist_lines.append(sys_text)
                if self.memory:
                    for m in self.msg:
                        role = m.get("role")
                        text = str(m.get("content") or "")
                        if role == "user":
                            hist_lines.append(f"User: {text}")
                        elif role == "assistant":
                            hist_lines.append(f"Assistant: {text}")
                else:
                    hist_lines.append(str(content))
                contents = "\n".join(hist_lines)
                return self.client.models.generate_content(
                    model=self.model, contents=contents, config=options
                )

            resp = await asyncio.to_thread(_call_new)
            text = getattr(resp, "text", "") or ""
        else:
            # Legacy SDK GenerativeModel.
            def _call_old():
                model = genai.GenerativeModel(
                    self.model, system_instruction=self.sys_prompt.get("content", "")
                )
                contents = self._to_gemini_contents(extra_user_text=None if self.memory else content)
                resp = model.generate_content(
                    contents, generation_config=options, request_options={"timeout": 3600}
                )
                return resp

            resp = await asyncio.to_thread(_call_old)
            text = getattr(resp, "text", None)
            if text is None:
                try:
                    cand = getattr(resp, "candidates", []) or []
                    text = "\n".join(
                        [
                            "".join([p.text for p in (getattr(c, "content", None) or {}).parts])
                            for c in cand
                            if getattr(getattr(c, "content", None), "parts", None)
                        ]
                    )
                except Exception:
                    text = ""
        _record(self, "gemini", resp, text or "")

        # Append to history.
        self.msg.append({"role": "assistant", "content": text})
        return text


class UserAgent:
    def __init__(self, base_url, api_key, model="gpt-4o-mini", stream=False, memory=False):
        self.system_prompt = ""
        self.usage = 0

    async def generate(self, content):
        print("SYSTEM")
        print(self.system_prompt)
        print("PROMPT")
        print(content)
        return input(">>>")

    def system(self, content):
        self.system_prompt = content
