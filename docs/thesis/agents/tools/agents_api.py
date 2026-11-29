"""Calls to the Gemini and Perplexity APIs (and a mock for testing). Used by loop.py.

Safety:
  * nothing is sent unless config.json has "allow_external_send": true (the user's explicit consent);
  * keys come from environment variables or from the env_file (KEY=VALUE lines, outside the repository) and are never printed or logged;
  * every call is counted in api_usage.jsonl (service, model, characters in/out, ok) and the call budget of config.json is enforced.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request


class AgentError(Exception):
    pass


def load_config(ag):
    return json.load(open(os.path.join(ag, "config.json"), encoding="utf-8"))


def get_key(cfg_service, cfg):
    name = cfg_service["key_env"]
    if os.environ.get(name):
        return os.environ[name]
    path = os.path.expanduser(cfg.get("env_file", ""))
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'")
    raise AgentError("API key %s not found: set the environment variable or add it to %s" % (name, cfg.get("env_file")))


def usage_path(ag):
    return os.path.join(ag, "api_usage.jsonl")


def calls_so_far(ag):
    p = usage_path(ag)
    return sum(1 for _ in open(p, encoding="utf-8")) if os.path.exists(p) else 0


def log_call(ag, service, model, chars_in, chars_out, ok):
    with open(usage_path(ag), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "service": service, "model": model, "chars_in": chars_in, "chars_out": chars_out, "ok": ok}) + "\n")


def gate(ag, cfg, chars_in, mock):
    if mock:
        return
    if not cfg.get("allow_external_send"):
        raise AgentError("external sending is switched off: the user must set \"allow_external_send\": true in config.json to give consent")
    if chars_in > cfg["limits"]["max_chars_per_call"]:
        raise AgentError("input of %d characters exceeds the limit %d of config.json" % (chars_in, cfg["limits"]["max_chars_per_call"]))
    if calls_so_far(ag) >= cfg["limits"]["max_api_calls_total"]:
        raise AgentError("API call budget (%d) used up" % cfg["limits"]["max_api_calls_total"])


def http_json(url, payload, headers, timeout=600, method="POST"):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    last = None
    for i in range(4):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            return json.load(urllib.request.urlopen(req, timeout=timeout))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:500]
            last = "HTTP %s: %s" % (e.code, body)
            if e.code not in (429, 500, 502, 503, 504):
                break
        except Exception as e:  # network
            last = str(e)
        time.sleep(8 * (i + 1))
    raise AgentError(last)


# ---------------------------------------------------------------------------------------------- Gemini
def gemini_list_models(ag, cfg):
    key = get_key(cfg["gemini"], cfg)
    r = http_json(cfg["gemini"]["endpoint_base"] + "/models?pageSize=200", None, {"x-goog-api-key": key}, method="GET")
    return [(m["name"], m.get("displayName", ""), m.get("supportedGenerationMethods", [])) for m in r.get("models", [])]


def gemini_generate(ag, cfg, system_prompt, user_text, json_mode=True, mock=False):
    g = cfg["gemini"]
    if mock:
        return MOCK_GEMINI
    gate(ag, cfg, len(system_prompt) + len(user_text), mock)
    if g.get("backend", "api") == "cli":
        return gemini_cli(ag, cfg, system_prompt, user_text)
    if g["model"].startswith("SET-ME"):
        raise AgentError("choose the Gemini model in config.json (run: loop.py list-gemini-models)")
    key = get_key(g, cfg)
    payload = {"systemInstruction": {"parts": [{"text": system_prompt}]},
               "contents": [{"role": "user", "parts": [{"text": user_text}]}],
               "generationConfig": {"temperature": g.get("temperature", 0.2), "maxOutputTokens": g.get("max_output_tokens", 16000)}}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    model = g["model"].replace("models/", "")
    try:
        r = http_json("%s/models/%s:generateContent" % (g["endpoint_base"], model), payload, {"x-goog-api-key": key, "Content-Type": "application/json"})
        cand = r["candidates"][0]
        text = "".join(p.get("text", "") for p in cand["content"]["parts"])
        log_call(ag, "gemini", model, len(system_prompt) + len(user_text), len(text), True)
        return text
    except (KeyError, IndexError) as e:
        log_call(ag, "gemini", model, len(system_prompt) + len(user_text), 0, False)
        raise AgentError("unexpected Gemini response format: %s" % e)
    except AgentError:
        log_call(ag, "gemini", model, len(system_prompt) + len(user_text), 0, False)
        raise


def gemini_cli(ag, cfg, system_prompt, user_text):
    """Gemini CLI in non-interactive mode, signed in with the user's Google account (their plan, no API key).
    The instructions and the material travel on standard input; -p only carries a short fixed sentence, so that no quoting problem
    can arise on Windows (the CLI is a .cmd shim there). The user must have signed in once, interactively, with `gemini`."""
    import shutil
    import subprocess
    g = cfg["gemini"]
    exe = shutil.which(g.get("cli_command", "gemini"))
    if not exe:
        raise AgentError("the Gemini CLI is not installed or not on PATH (install: npm install -g @google/gemini-cli, then run `gemini` once and sign in)")
    cmd = [exe, "-p", "Follow the instructions at the top of the standard input exactly. Output only what they ask for."]
    if g.get("model") and not str(g["model"]).startswith("SET-ME"):
        cmd += ["-m", g["model"]]
    stdin = system_prompt + "\n\n=== MATERIAL ===\n" + user_text
    import tempfile
    # run in an empty temporary directory: the CLI is an agent and must not see or touch the repository
    with tempfile.TemporaryDirectory() as empty:
        r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, cwd=empty)
    ok = r.returncode == 0 and bool(r.stdout.strip())
    log_call(ag, "gemini-cli", g.get("model") or "default", len(stdin), len(r.stdout), ok)
    if not ok:
        raise AgentError("Gemini CLI failed (exit %d): %s" % (r.returncode, (r.stderr or r.stdout)[:400].strip()))
    return r.stdout


# ---------------------------------------------------------------------------------------------- Perplexity
def perplexity_chat(ag, cfg, model, system_prompt, user_text, mock=False):
    p = cfg["perplexity"]
    if mock:
        return MOCK_PPLX_COMPARE if "OVERALL VERDICT" in system_prompt else MOCK_PPLX_ARBITRATE, ["https://doi.org/10.1109/FPT.2018.00015"]
    gate(ag, cfg, len(system_prompt) + len(user_text), mock)
    key = get_key(p, cfg)
    payload = {"model": model, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_text}]}
    try:
        r = http_json(p["endpoint"], payload, {"Authorization": "Bearer " + key, "Content-Type": "application/json"}, timeout=1800)
        text = r["choices"][0]["message"]["content"]
        cites = r.get("citations") or [s.get("url") for s in (r.get("search_results") or []) if s.get("url")]
        log_call(ag, "perplexity", model, len(system_prompt) + len(user_text), len(text), True)
        return text, cites
    except (KeyError, IndexError) as e:
        log_call(ag, "perplexity", model, len(system_prompt) + len(user_text), 0, False)
        raise AgentError("unexpected Perplexity response format: %s (the API may have moved to the 'Agent API': check docs.perplexity.ai)" % e)
    except AgentError:
        log_call(ag, "perplexity", model, len(system_prompt) + len(user_text), 0, False)
        raise


def parse_json_loose(text):
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r"(\[.*\]|\{.*\})", t, re.S)
        if not m:
            raise AgentError("the reviewer's answer is not JSON")
        return json.loads(m.group(1))


# ---------------------------------------------------------------------------------------------- mocks (testing only)
MOCK_GEMINI = json.dumps([
    {"id": "F1", "location": "Results, Latency", "type": "correctness", "severity": "high", "quote": "the accelerator's own time is negligible",
     "problem": "stated as fact but not measured directly", "fix": "say 'estimated' or measure it", "confidence": "high", "needs_author_evidence": False},
    {"id": "F2", "location": "Introduction, para 2", "type": "diction", "severity": "medium", "quote": "can outperform mobile GPUs", "problem": "ambiguous subject", "fix": "name the work", "confidence": "medium", "needs_author_evidence": False},
    {"id": "F3", "location": "Related work", "type": "citation", "severity": "low", "quote": "[7]", "problem": "cannot verify the claim", "fix": "check", "confidence": "low", "needs_author_evidence": True}])
MOCK_PPLX_ARBITRATE = "1. Verdict: author is right\n2. Reasoning: mock\n3. Sources: mock\n4. Change: no change\n5. Confidence: low\nVERDICT: author is right\n"
MOCK_PPLX_COMPARE = "Mock comparison.\nOVERALL VERDICT: sufficient if\nMissing: energy measurement\nSee 10.1109/FPT.2018.00015 and 10.1109/FPT.2018.99999\n"
