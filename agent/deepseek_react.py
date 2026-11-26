import json
import os
import time
from http.client import RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL = "deepseek-flash"
ENDPOINT = "https://api.deepseek.com/chat/completions"


class DeepSeekFlash:
    def __init__(self):
        self.api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set DEEPSEEK_API_KEY in the environment before starting the agent.")

    def complete(self, messages, tools):
        return self.request({
            "model": MODEL, "messages": messages, "tools": tools, "tool_choice": "auto",
            "thinking": {"type": "enabled"}, "max_tokens": 4096,
        })

    def judge(self, instructions, evidence, *, images=()):
        content = json.dumps(evidence, ensure_ascii=False)
        if images:
            content = [{"type": "text", "text": content}, *(
                {"type": "image_url", "image_url": {"url": url, "detail": "original"}} for url in images
            )]
        message = self.request({
            "model": MODEL,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": content},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled" if images else "enabled"},
            "max_tokens": 1536 if images else 2048,
        })
        response = json.loads(message.get("content") or "{}")
        if not isinstance(response, dict):
            raise ValueError("Expected a JSON judgment object.")
        return response

    def request(self, payload):
        body = json.dumps(payload).encode("utf-8")
        request = Request(ENDPOINT, data=body, headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
        })
        for attempt in range(3):
            try:
                with urlopen(request, timeout=120) as response:
                    return json.load(response)["choices"][0]["message"]
            except HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"DeepSeek API returned HTTP {error.code}.") from None
            except (URLError, TimeoutError, RemoteDisconnected, ConnectionResetError):
                if attempt == 2:
                    raise RuntimeError("Could not reach the DeepSeek API.") from None
            time.sleep(2 ** attempt)


def run_loop(brain, messages, tools, execute, terminal, max_turns):
    for turn in range(1, max_turns + 1):
        response = brain.complete(messages, tools)
        calls = response.get("tool_calls") or []
        # DeepSeek requires complete reasoning_content on assistant turns with tools.
        # Keep it in the model conversation only, outside the saved execution trace.
        assistant = {"role": "assistant", "content": response.get("content")}
        if "reasoning_content" in response:
            assistant["reasoning_content"] = response["reasoning_content"]
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        if not calls:
            messages.append({
                "role": "user",
                "content": "Select a tool call, or use finish to record a final acceptance or review decision.",
            })
            continue
        for call in calls:
            function = call["function"]
            if terminal():
                result = {"ok": False, "error": "The run is already complete."}
            else:
                try:
                    arguments = json.loads(function["arguments"])
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")
                except (ValueError, TypeError):
                    result = {"ok": False, "error": "Send a JSON object as the tool arguments."}
                else:
                    result = execute(turn, function["name"], arguments)
            messages.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps(result, ensure_ascii=False),
            })
        if terminal():
            break
