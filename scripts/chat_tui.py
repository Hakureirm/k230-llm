#!/usr/bin/env python3
"""Streaming terminal chat client for the K230 llama-server.

Runs on your Mac (or any machine on the same network). The board (Buildroot) has
no python3/curl, so the TUI lives here and talks to the board's server API.

Usage:
    python3 scripts/chat_tui.py [server_url]
    # default server_url = http://192.168.0.100:8080   (the K230)
    # or:  K230_URL=http://192.168.0.100:8080 python3 scripts/chat_tui.py

Commands inside the chat:  /reset  clear history   ·   /bye (or Ctrl-C) quit
Press Ctrl-C while it is generating to stop that response.
"""
import sys, os, json, time, urllib.request, urllib.error

BASE = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("K230_URL", "http://192.168.0.100:8080")).rstrip("/")
SYS  = "You are a helpful assistant. 你是一个有帮助的助手，回答简洁。"

C = {"u": "\033[36m", "a": "\033[32m", "d": "\033[90m", "x": "\033[0m"}  # cyan/green/grey/reset

def stream_reply(messages):
    body = json.dumps({"messages": messages, "stream": True,
                       "temperature": 0.7, "max_tokens": 512}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    acc, ntok, t0 = "", 0, time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:                         # SSE lines, delivered as they arrive
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except json.JSONDecodeError:
                continue
            delta = (j.get("choices") or [{}])[0].get("delta", {}).get("content", "")
            if delta:
                sys.stdout.write(delta); sys.stdout.flush()
                acc += delta; ntok += 1
    dt = time.time() - t0
    if dt > 0:
        sys.stdout.write(f"\n{C['d']}[{ntok} tok · {dt:.1f}s · {ntok/dt:.2f} tok/s]{C['x']}\n")
    return acc

def main():
    print(f"{C['d']}K230 chat — server {BASE}")
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=5) as r:
            print(f"server health: {r.read().decode().strip()[:60]}{C['x']}")
    except Exception as e:
        print(f"⚠ cannot reach server ({e}). Is llama-server running on the board?{C['x']}")
    print("输入消息开始聊天（/reset 清空，/bye 或 Ctrl-C 退出）\n")
    messages = [{"role": "system", "content": SYS}]
    while True:
        try:
            user = input(f"{C['u']}你 ▸ {C['x']}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye"); return
        if not user:
            continue
        if user in ("/bye", "/quit", "/exit"):
            print("bye"); return
        if user == "/reset":
            messages = messages[:1]; print(f"{C['d']}[history cleared]{C['x']}"); continue
        messages.append({"role": "user", "content": user})
        sys.stdout.write(f"{C['a']}BitCPM4 ▸ {C['x']}")
        try:
            reply = stream_reply(messages)
            messages.append({"role": "assistant", "content": reply})
        except KeyboardInterrupt:
            print(f"\n{C['d']}[stopped]{C['x']}"); messages.pop()
        except (urllib.error.URLError, OSError) as e:
            print(f"\n{C['d']}[network error: {e}]{C['x']}"); messages.pop()

if __name__ == "__main__":
    main()
