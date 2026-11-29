#!/usr/bin/env python3
"""A tiny MCP server over stdio for Clamor's tests: two tools (one read-only), tools listed over two
pages, and a ping to the client after initialization (which must be answered)."""
import json, sys

def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

notes = []
for line in sys.stdin:
    msg = json.loads(line)
    method, mid = msg.get("method"), msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}})
    elif method == "notifications/initialized":
        send({"jsonrpc": "2.0", "id": "ping-1", "method": "ping"})
    elif mid == "ping-1":
        pass  # the client answered our ping
    elif method == "tools/list":
        if not (msg.get("params") or {}).get("cursor"):
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "add", "description": "Add two numbers.", "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}, "annotations": {"readOnlyHint": True}}], "nextCursor": "page2"}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "write.note", "description": "Save a note.", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}})
    elif method == "tools/call":
        p = msg["params"]
        if p["name"] == "add":
            a = p["arguments"]
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": str(a["a"] + a["b"])}]}})
        elif p["name"] == "write.note":
            notes.append(p["arguments"].get("text", ""))
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"saved ({len(notes)} notes)"}]}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "no such tool"}], "isError": True}})
