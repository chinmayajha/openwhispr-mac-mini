"""Configure local OpenWhispr.app via its native Electron IPC + localStorage over localhost CDP."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import urllib.request
from pathlib import Path

import websockets

STARTER_DICTIONARY = [
    "OpenWhispr",
    "WisprFlow",
    "Mozark",
    "Chinmay",
    "Indiranagar",
    "Koramangala",
    "Nginx",
    "FastAPI",
    "Tailscale",
    "Cloudflare",
    "Qwen3",
    "kubectl",
    "Parakeet",
    "Phonon",
]


def load_credentials() -> tuple[str, str]:
    cred_path = Path(os.path.expanduser("~/.config/openwhispr-client/credentials.env"))
    env: dict[str, str] = {}
    for line in cred_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env["OPENWHISPR_HTTPS_URL"].rstrip("/"), env["OPENWHISPR_API_KEY"]


def find_panel_ws(port: int = 9229) -> str:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/json/list",
        headers={"User-Agent": "OpenAI File Downloader, XaiImageApiFetch/1.0"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        targets = json.loads(resp.read())
    for t in targets:
        if t.get("type") == "page" and "panel=true" in t.get("url", ""):
            return t["webSocketDebuggerUrl"]
    for t in targets:
        if t.get("type") == "page":
            return t["webSocketDebuggerUrl"]
    raise RuntimeError("No OpenWhispr CDP page target found")


async def eval_js(ws, expr: str, req_id: int) -> object:
    await ws.send(json.dumps({
        "id": req_id,
        "method": "Runtime.evaluate",
        "params": {"expression": expr, "awaitPromise": True, "returnByValue": True},
    }))
    while True:
        msg = json.loads(await ws.recv())
        if msg.get("id") == req_id:
            if "exceptionDetails" in msg.get("result", {}):
                raise RuntimeError(json.dumps(msg["result"]["exceptionDetails"]))
            return msg.get("result", {}).get("result", {}).get("value")


async def configure(port: int = 9229, summarizer_model: str = "meeting-summarizer") -> None:
    https_url, api_key = load_credentials()
    base_v1 = f"{https_url}/v1"
    summarizer_v1 = f"{https_url}/v1/summarizer/v1"
    ws_url = find_panel_ws(port)

    async with websockets.connect(ws_url, max_size=10 * 1024 * 1024) as ws:
        # 1. Inspect available electronAPI methods
        methods = await eval_js(
            ws,
            "Object.keys(window.electronAPI || {}).filter(k => /key|header|test|provider|secret|cleanup|transcri/i.test(k)).sort()",
            1,
        )
        print("Available electronAPI methods:", methods)

        # 2. Save secrets natively through OpenWhispr's Keychain-backed IPC
        headers_obj = {
            "dictation": [{"name": "Authorization", "value": f"Bearer {api_key}"}],
            "upload": [{"name": "Authorization", "value": f"Bearer {api_key}"}],
            "meeting": [{"name": "Authorization", "value": f"Bearer {api_key}"}],
        }
        headers_serialized = json.dumps(headers_obj, separators=(",", ":"))

        save_script = f"""
        (async () => {{
          const api = window.electronAPI;
          const saved = {{}};
          if (api?.saveSelfHostedSttHeaders) {{
            saved.selfHostedSttHeaders = await api.saveSelfHostedSttHeaders({json.dumps(headers_serialized)});
          }}
          for (const fn of [
            "saveCleanupCustomKey",
            "saveCustomCleanupKey",
            "saveNoteFormattingCustomKey",
            "saveTranslationCustomKey",
            "saveDictationAgentCustomKey",
            "saveChatAgentCustomKey"
          ]) {{
            if (typeof api?.[fn] === "function") {{
              saved[fn] = await api[fn]({json.dumps(api_key)});
            }}
          }}
          return saved;
        }})()
        """
        saved_res = await eval_js(ws, save_script, 2)
        print("Saved secrets via native IPC:", saved_res)

        # 3. Configure localStorage settings for Self-Hosted Transcription + Self-Hosted Cleanup + Dictionary
        kv = {
            "_providerSettingsMigrated": "1",
            "uploadTranscriptionMigrated": "true",
            "useLocalWhisper": "false",
            "transcriptionMode": "self-hosted",
            "remoteTranscriptionType": "openai-compatible",
            "remoteTranscriptionUrl": base_v1,
            "remoteTranscriptionModel": "cohere-transcribe-2.0-6bit",
            "cloudTranscriptionMode": "byok",
            "cloudTranscriptionProvider": "custom",
            "cloudTranscriptionBaseUrl": base_v1,
            "cloudTranscriptionModel": "cohere-transcribe-2.0-6bit",
            "meetingTranscriptionMode": "self-hosted",
            "meetingRemoteTranscriptionType": "openai-compatible",
            "meetingRemoteTranscriptionUrl": base_v1,
            "meetingRemoteTranscriptionModel": "cohere-transcribe-2.0-6bit",
            "uploadTranscriptionMode": "self-hosted",
            "uploadRemoteTranscriptionUrl": base_v1,
            "uploadRemoteTranscriptionModel": "cohere-transcribe-2.0-6bit",
            "preferredLanguage": "en",
            "useCleanupModel": "true",
            "cleanupMode": "self-hosted",
            "cleanupCloudMode": "byok",
            "cleanupProvider": "custom",
            "cleanupRemoteUrl": base_v1,
            "cleanupCloudBaseUrl": base_v1,
            "cleanupModel": "openwhispr-text-edit-0.8b",
            "noteFormattingMode": "self-hosted",
            "noteFormattingCloudMode": "byok",
            "noteFormattingProvider": "custom",
            "noteFormattingRemoteUrl": summarizer_v1,
            "noteFormattingCloudBaseUrl": summarizer_v1,
            "noteFormattingModel": summarizer_model,
            "noteFormattingDisableThinking": "true",
            "chatAgentMode": "self-hosted",
            "chatAgentCloudMode": "byok",
            "chatAgentProvider": "custom",
            "chatAgentRemoteUrl": summarizer_v1,
            "chatAgentCloudBaseUrl": summarizer_v1,
            "chatAgentModel": summarizer_model,
            "chatAgentDisableThinking": "true",
            "notifyMeetingDetection": "false",
            "meetingProcessDetection": "false",
            "customDictionary": json.dumps(STARTER_DICTIONARY),
            "onboardingCompleted": "true",
        }
        ls_script = f"""
        (async () => {{
          const entries = {json.dumps(kv)};
          for (const [k, v] of Object.entries(entries)) {{
            localStorage.setItem(k, v);
          }}
          if (typeof window.electronAPI?.syncNotificationPreferences === "function") {{
            await window.electronAPI.syncNotificationPreferences({{
              notifyMeetingDetection: false,
              meetingProcessDetection: false,
            }});
          }}
          return Object.keys(entries).length;
        }})()
        """
        n_keys = await eval_js(ws, ls_script, 3)
        print(f"Configured {n_keys} OpenWhispr localStorage keys and disabled built-in meeting detection popup.")

        # 4. Run OpenWhispr's OWN real testProviderConnection for Transcription, Cleanup, and Summarizer!
        test_script = f"""
        (async () => {{
          const api = window.electronAPI;
          const stt = await api.testProviderConnection({{
            scope: "transcription",
            provider: "custom",
            baseUrl: {json.dumps(base_v1)},
            model: "cohere-transcribe-2.0-6bit",
            headers: [{{ name: "Authorization", value: {json.dumps("Bearer " + api_key)} }}],
          }});
          const cleanup = await api.testProviderConnection({{
            scope: "reasoning",
            provider: "custom",
            baseUrl: {json.dumps(base_v1)},
            model: "openwhispr-text-edit-0.8b",
            apiKey: {json.dumps(api_key)},
          }});
          const summarizer = await api.testProviderConnection({{
            scope: "reasoning",
            provider: "custom",
            baseUrl: {json.dumps(summarizer_v1)},
            model: {json.dumps(summarizer_model)},
            apiKey: {json.dumps(api_key)},
          }});
          const stt_bad_key = await api.testProviderConnection({{
            scope: "transcription",
            provider: "custom",
            baseUrl: {json.dumps(base_v1)},
            model: "cohere-transcribe-2.0-6bit",
            headers: [{{ name: "Authorization", value: "Bearer wrong_key" }}],
          }});
          return {{ stt, cleanup, summarizer, stt_bad_key }};
        }})()
        """
        verdicts = await eval_js(ws, test_script, 4)
        print("OpenWhispr native testProviderConnection verdicts:")
        print(json.dumps(verdicts, indent=2))
        assert verdicts["stt"].get("success") is True, f"STT check failed: {verdicts['stt']}"
        assert verdicts["cleanup"].get("success") is True, f"Cleanup check failed: {verdicts['cleanup']}"
        assert verdicts["summarizer"].get("success") is True, f"Summarizer check failed: {verdicts['summarizer']}"
        assert verdicts["stt_bad_key"].get("success") is False, "Wrong key should be rejected!"

        # Reload panel so Zustand rehydrates cleanly from updated localStorage + secrets
        await eval_js(ws, "location.reload(); true", 5)
        print("SUCCESS: OpenWhispr Desktop natively verified Transcription, Cleanup, Summarizer, and disabled meeting popup!")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9229
    sum_model = sys.argv[2] if len(sys.argv) > 2 else "meeting-summarizer"
    asyncio.run(configure(port, sum_model))
