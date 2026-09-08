import { describe, expect, test } from "bun:test"
import { EventEmitter } from "node:events"
import { PassThrough } from "node:stream"
import {
  deriveGrokModelLabel,
  grokSubscriptionEnv,
  GrokAcpManager,
  mapGrokSessionUpdate,
  parseGrokModelsOutput,
  type GrokChildProcess,
} from "./grok-acp"
import type { HarnessEvent } from "./harness-types"

function transcriptEntries(events: HarnessEvent[]) {
  return events.flatMap((event) => (event.type === "transcript" && event.entry ? [event.entry] : []))
}

function makeFakeChild() {
  const stdin = new PassThrough()
  const stdout = new PassThrough()
  const stderr = new PassThrough()
  const emitter = new EventEmitter()
  const child: GrokChildProcess = {
    stdin,
    stdout,
    stderr,
    kill: () => {
      emitter.emit("close", 0)
      return true
    },
    once: (event, listener) => {
      emitter.once(event, listener)
      return child
    },
  }
  return {
    child,
    stdin,
    stdout,
    stderr,
    close: (code: number | null) => emitter.emit("close", code),
    error: (err: Error) => emitter.emit("error", err),
  }
}

function collectStdin(stdin: PassThrough) {
  let data = ""
  stdin.on("data", (chunk) => {
    data += chunk.toString()
  })
  return () => data.split("\n").filter(Boolean).map((line) => JSON.parse(line) as Record<string, unknown>)
}

describe("parseGrokModelsOutput", () => {
  test("parses the grok.com subscription catalog", () => {
    const output = [
      "You are logged in with grok.com.",
      "",
      "Default model: grok-4.6",
      "",
      "Available models:",
      "  * grok-4.6 (default)",
      "  - grok-4.5",
    ].join("\n")

    expect(parseGrokModelsOutput(output)).toEqual([
      { id: "grok-4.6", label: "Grok 4.6", isDefault: true },
      { id: "grok-4.5", label: "Grok 4.5", isDefault: false },
    ])
  })

  test("returns no entries for empty or error output", () => {
    expect(parseGrokModelsOutput("")).toEqual([])
    expect(parseGrokModelsOutput("Error: not logged in")).toEqual([])
  })
})

describe("deriveGrokModelLabel", () => {
  test("title-cases grok model ids", () => {
    expect(deriveGrokModelLabel("grok-4.6")).toBe("Grok 4.6")
    expect(deriveGrokModelLabel("grok-4.5")).toBe("Grok 4.5")
  })
})

describe("grokSubscriptionEnv", () => {
  test("strips API-key fallbacks so the grok.com session wins", () => {
    const env = grokSubscriptionEnv({
      PATH: "/usr/bin",
      XAI_API_KEY: "xai-secret",
      GROK_CODE_XAI_API_KEY: "xai-legacy",
      GROK_MODELS_BASE_URL: "https://api.x.ai",
      HOME: "/Users/winter",
    })
    expect(env.XAI_API_KEY).toBeUndefined()
    expect(env.GROK_CODE_XAI_API_KEY).toBeUndefined()
    expect(env.GROK_MODELS_BASE_URL).toBeUndefined()
    expect(env.PATH).toBe("/usr/bin")
    expect(env.HOME).toBe("/Users/winter")
  })
})

describe("mapGrokSessionUpdate", () => {
  test("agent_message_chunk becomes assistant_text", () => {
    const events = mapGrokSessionUpdate({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "hello from grok" },
    }, "grok-4.6")
    expect(transcriptEntries(events)[0]).toMatchObject({ kind: "assistant_text", text: "hello from grok" })
  })

  test("thoughts are dropped", () => {
    expect(mapGrokSessionUpdate({
      sessionUpdate: "agent_thought_chunk",
      content: { type: "text", text: "hmm" },
    }, "grok-4.6")).toEqual([])
  })

  test("execute tool_call maps onto Bash", () => {
    const events = mapGrokSessionUpdate({
      sessionUpdate: "tool_call",
      toolCallId: "call-1",
      title: "List files",
      kind: "execute",
      status: "pending",
      rawInput: { command: "ls" },
    }, "grok-4.6")
    expect(transcriptEntries(events)[0]).toMatchObject({
      kind: "tool_call",
      tool: { toolKind: "bash", toolId: "call-1", input: { command: "ls" } },
    })
  })

  test("completed tool_call_update becomes a tool_result", () => {
    const events = mapGrokSessionUpdate({
      sessionUpdate: "tool_call_update",
      toolCallId: "call-1",
      status: "completed",
      content: [{ type: "content", content: { type: "text", text: "ok" } }],
    }, "grok-4.6")
    expect(transcriptEntries(events)[0]).toMatchObject({
      kind: "tool_result",
      toolId: "call-1",
      isError: false,
    })
  })

  test("usage_update becomes a context window snapshot", () => {
    const events = mapGrokSessionUpdate({
      sessionUpdate: "usage_update",
      used: 12000,
      size: 500000,
    }, "grok-4.6")
    expect(transcriptEntries(events)[0]).toMatchObject({
      kind: "context_window_updated",
      usage: { usedTokens: 12000, maxTokens: 500000 },
    })
  })

  test("plan updates become TodoWrite", () => {
    const events = mapGrokSessionUpdate({
      sessionUpdate: "plan",
      entries: [
        { content: "Inspect repo", status: "in_progress" },
        { content: "Patch files", status: "pending" },
      ],
    }, "grok-4.6")
    const entries = transcriptEntries(events)
    expect(entries[0]).toMatchObject({
      kind: "tool_call",
      tool: { toolKind: "todo_write" },
    })
    expect(entries[1]).toMatchObject({ kind: "tool_result", isError: false })
  })
})

describe("GrokAcpManager", () => {
  test("spawns grok agent stdio with subscription env and selected model", async () => {
    const fake = makeFakeChild()
    const read = collectStdin(fake.stdin)
    let captured: { cwd: string; argv: string[]; env: NodeJS.ProcessEnv } | undefined
    const manager = new GrokAcpManager({
      spawnProcess: (args) => {
        captured = args
        return fake.child
      },
    })

    const sessionPromise = manager.startSession({
      chatId: "chat-1",
      cwd: "/repo",
      model: "grok-4.6",
      effort: "high",
      planMode: false,
      sessionToken: null,
    })

    await new Promise((resolve) => setTimeout(resolve, 20))
    const first = read()[0]
    expect(first?.method).toBe("initialize")
    fake.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: first?.id, result: { protocolVersion: 1, agentCapabilities: {} } })}\n`)

    await new Promise((resolve) => setTimeout(resolve, 20))
    const second = read().find((message) => message.method === "session/new")
    expect(second?.params).toMatchObject({ cwd: "/repo", _meta: { yoloMode: true } })
    fake.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: second?.id, result: { sessionId: "sess-grok-1" } })}\n`)

    expect(await sessionPromise).toEqual({ sessionToken: "sess-grok-1" })
    expect(captured?.cwd).toBe("/repo")
    expect(captured?.argv).toEqual([
      "agent", "--always-approve", "--model", "grok-4.6", "--reasoning-effort", "high", "stdio",
    ])
    expect(captured?.env.XAI_API_KEY).toBeUndefined()
    manager.stopSession("chat-1")
  })

  test("streams prompt updates into a grok harness turn", async () => {
    const fake = makeFakeChild()
    const read = collectStdin(fake.stdin)
    const manager = new GrokAcpManager({ spawnProcess: () => fake.child })

    const sessionPromise = manager.startSession({
      chatId: "chat-2",
      cwd: "/repo",
      model: "grok-4.5",
      planMode: false,
      sessionToken: null,
    })
    await new Promise((resolve) => setTimeout(resolve, 20))
    const init = read().find((message) => message.method === "initialize")
    fake.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: init?.id, result: { protocolVersion: 1 } })}\n`)
    await new Promise((resolve) => setTimeout(resolve, 20))
    const created = read().find((message) => message.method === "session/new")
    fake.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: created?.id, result: { sessionId: "sess-2" } })}\n`)
    await sessionPromise

    const turn = await manager.startTurn({
      chatId: "chat-2",
      cwd: "/repo",
      content: "List the files",
      model: "grok-4.5",
      planMode: false,
      sessionToken: "sess-2",
    })
    expect(turn.provider).toBe("grok")
    const iter = turn.stream[Symbol.asyncIterator]()

    expect((await iter.next()).value).toMatchObject({ type: "session_token", sessionToken: "sess-2" })
    expect((await iter.next()).value).toMatchObject({
      type: "transcript",
      entry: { kind: "system_init", provider: "grok", model: "grok-4.5" },
    })

    await new Promise((resolve) => setTimeout(resolve, 20))
    const prompt = read().find((message) => message.method === "session/prompt")
    expect(prompt?.params).toMatchObject({
      sessionId: "sess-2",
      prompt: [{ type: "text", text: "List the files" }],
    })

    fake.stdout.write(`${JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: "sess-2", update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "src/" } } },
    })}\n`)
    expect((await iter.next()).value).toMatchObject({
      type: "transcript",
      entry: { kind: "assistant_text", text: "src/" },
    })

    fake.stdout.write(`${JSON.stringify({ jsonrpc: "2.0", id: prompt?.id, result: { stopReason: "end_turn" } })}\n`)
    expect((await iter.next()).value).toMatchObject({
      type: "transcript",
      entry: { kind: "result", isError: false },
    })
    expect((await iter.next()).done).toBe(true)
    manager.stopSession("chat-2")
  })

  test("plan mode still uses always-approve; grok agent has no --permission-mode flag", async () => {
    const fake = makeFakeChild()
    let captured: { argv: string[] } | undefined
    const manager = new GrokAcpManager({
      spawnProcess: (args) => {
        captured = args
        return fake.child
      },
    })
    const sessionPromise = manager.startSession({
      chatId: "chat-3",
      cwd: "/repo",
      model: "grok-4.6",
      planMode: true,
      sessionToken: null,
    })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(captured?.argv).toEqual([
      "agent", "--always-approve", "--model", "grok-4.6", "stdio",
    ])
    expect(captured?.argv).not.toContain("--permission-mode")
    manager.stopSession("chat-3")
    void sessionPromise.catch(() => undefined)
  })
})
