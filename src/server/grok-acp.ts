import { spawn } from "node:child_process"
import { randomUUID } from "node:crypto"
import { homedir } from "node:os"
import { createInterface } from "node:readline"
import type { Readable, Writable } from "node:stream"
import { asNumber, asRecord, asString } from "../shared/json"
import { normalizeToolCall } from "../shared/tools"
import type { TranscriptEntry } from "../shared/types"
import { AsyncQueue } from "./async-queue"
import type { HarnessEvent, HarnessTurn } from "./harness-types"
import { timestamped } from "./transcript"

/**
 * Adapter for Grok Build TUI over ACP (`grok agent stdio`).
 *
 * Auth is the grok.com subscription session in ~/.grok/auth.json — never an
 * xAI API key. The child environment strips XAI_API_KEY / GROK_MODELS_BASE_URL
 * so a leftover API key cannot override the signed-in session.
 *
 * Protocol (NDJSON JSON-RPC, see grok user-guide 15-agent-mode.md):
 *   initialize → session/new | session/resume | session/load → session/prompt
 *   session/update notifications stream the turn; session/cancel interrupts.
 */

export interface GrokChildProcess {
  readonly stdin: Writable | null
  readonly stdout: Readable | null
  readonly stderr: Readable | null
  kill(signal?: NodeJS.Signals): boolean
  once(event: "close", listener: (code: number | null) => void): unknown
  once(event: "error", listener: (err: Error) => void): unknown
}

export type SpawnGrokAgent = (args: {
  cwd: string
  argv: string[]
  env: NodeJS.ProcessEnv
}) => GrokChildProcess

export interface GrokModelListEntry {
  id: string
  label: string
  isDefault: boolean
}

export interface StartGrokSessionArgs {
  chatId: string
  cwd: string
  model: string
  effort?: string
  planMode: boolean
  sessionToken: string | null
}

export interface StartGrokTurnArgs {
  chatId: string
  cwd: string
  content: string
  attachments?: Array<{ filePath: string; mimeType: string }>
  model: string
  effort?: string
  planMode: boolean
  sessionToken: string | null
}

interface PendingRequest<TResult> {
  method: string
  resolve: (value: TResult) => void
  reject: (error: Error) => void
}

interface PendingTurn {
  queue: AsyncQueue<HarnessEvent>
  startedToolIds: Set<string>
  resolved: boolean
  startedAt: number
}

interface GrokSession {
  chatId: string
  cwd: string
  model: string
  effort?: string
  planMode: boolean
  child: GrokChildProcess
  pendingRequests: Map<number, PendingRequest<unknown>>
  pendingTurn: PendingTurn | null
  sessionId: string | null
  nextId: number
  stderrLines: string[]
  closed: boolean
  /** Ignore session/update replay while session/load is in flight. */
  droppingReplay: boolean
  sentInit: boolean
}

const GROK_TOOLS = ["Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebSearch", "WebFetch", "TodoWrite"]

/** Env for a subscription-authenticated grok child. API-key fallbacks are stripped. */
export function grokSubscriptionEnv(base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const env = { ...base }
  delete env.XAI_API_KEY
  delete env.GROK_CODE_XAI_API_KEY
  delete env.GROK_MODELS_BASE_URL
  return env
}

export function parseGrokModelsOutput(output: string): GrokModelListEntry[] {
  const entries: GrokModelListEntry[] = []
  let inList = false
  for (const rawLine of output.split("\n")) {
    const line = rawLine.trim()
    if (/^available models:?$/i.test(line)) {
      inList = true
      continue
    }
    if (!inList) continue
    const match = /^(?:[\s*+-]+)?(\S+)(?:\s+\(default\))?/.exec(line)
    if (!match?.[1] || match[1].startsWith("http")) continue
    const id = match[1]
    if (id === "-" || id === "*") continue
    entries.push({
      id,
      label: deriveGrokModelLabel(id),
      isDefault: /\(default\)/i.test(line) || line.startsWith("*"),
    })
  }
  return entries
}

export function deriveGrokModelLabel(modelId: string): string {
  return modelId
    .split("-")
    .filter(Boolean)
    .map((word) => (word.toLowerCase() === "grok" ? "Grok" : word))
    .join(" ")
}

export function grokSystemInitEntry(model: string): TranscriptEntry {
  return timestamped({
    kind: "system_init",
    provider: "grok",
    model,
    tools: [...GROK_TOOLS],
    agents: [],
    slashCommands: [],
    mcpServers: [],
  })
}

function errorMessage(value: unknown) {
  if (value instanceof Error) return value.message
  return String(value)
}

function parseJsonLine(line: string): Record<string, unknown> | null {
  try {
    return asRecord(JSON.parse(line))
  } catch {
    return null
  }
}

function contentText(content: unknown): string {
  const record = asRecord(content)
  if (record) {
    if (asString(record.type) === "text") return asString(record.text) ?? ""
    if (typeof record.text === "string") return record.text
  }
  if (typeof content === "string") return content
  return ""
}

function mapGrokToolName(kind: string | undefined, title: string | undefined): string {
  switch ((kind ?? "").toLowerCase()) {
    case "execute":
      return "Bash"
    case "read":
      return "Read"
    case "edit":
    case "delete":
    case "move":
      return "Edit"
    case "search":
      return "Grep"
    case "fetch":
      return "WebFetch"
    default:
      return title?.trim() || "Tool"
  }
}

function toolInput(rawInput: unknown, title: string | undefined): Record<string, unknown> {
  const record = asRecord(rawInput)
  if (record) return record
  return title ? { title } : {}
}

function planTodos(entries: unknown): Array<{ content: string; status: "pending" | "in_progress" | "completed"; activeForm: string }> {
  if (!Array.isArray(entries)) return []
  return entries.flatMap((entry) => {
    const record = asRecord(entry)
    const content = asString(record?.content) ?? asString(record?.step) ?? ""
    if (!content) return []
    const statusRaw = asString(record?.status)?.toLowerCase()
    const status = statusRaw === "completed" ? "completed" as const
      : statusRaw === "in_progress" || statusRaw === "inprogress" ? "in_progress" as const
      : "pending" as const
    return [{ content, status, activeForm: content }]
  })
}

/**
 * Map an ACP `session/update` payload into Kanna harness events.
 * Pure so tests can feed captured Grok notifications without a live process.
 */
export function mapGrokSessionUpdate(update: unknown, model: string): HarnessEvent[] {
  const record = asRecord(update)
  if (!record) return []
  const kind = asString(record.sessionUpdate) ?? asString(record.session_update)
  if (!kind) return []

  switch (kind) {
    case "agent_message_chunk": {
      const text = contentText(record.content)
      if (!text) return []
      return [{ type: "transcript", entry: timestamped({ kind: "assistant_text", text }) }]
    }
    case "agent_thought_chunk":
      return []
    case "tool_call":
    case "tool_call_update": {
      const toolCallId = asString(record.toolCallId) ?? asString(record.tool_call_id) ?? randomUUID()
      const status = asString(record.status)?.toLowerCase()
      const title = asString(record.title)
      const rawInput = record.rawInput ?? record.raw_input
      if (kind === "tool_call" || status === "pending" || status === "in_progress") {
        const toolName = mapGrokToolName(asString(record.kind), title)
        return [{
          type: "transcript",
          entry: timestamped({
            kind: "tool_call",
            tool: normalizeToolCall({
              toolName,
              toolId: toolCallId,
              input: toolInput(rawInput, title),
            }),
          }),
        }]
      }
      if (status === "completed" || status === "failed") {
        return [{
          type: "transcript",
          entry: timestamped({
            kind: "tool_result",
            toolId: toolCallId,
            content: record.content ?? record.rawOutput ?? record.raw_output ?? title ?? "",
            isError: status === "failed",
          }),
        }]
      }
      return []
    }
    case "plan": {
      const todos = planTodos(record.entries)
      if (todos.length === 0) return []
      const toolId = `grok-plan:${randomUUID()}`
      return [
        {
          type: "transcript",
          entry: timestamped({
            kind: "tool_call",
            tool: normalizeToolCall({
              toolName: "TodoWrite",
              toolId,
              input: { todos },
            }),
          }),
        },
        {
          type: "transcript",
          entry: timestamped({
            kind: "tool_result",
            toolId,
            content: { todos },
            isError: false,
          }),
        },
      ]
    }
    case "usage_update": {
      const used = asNumber(record.used)
      const size = asNumber(record.size)
      if (used === undefined || used <= 0) return []
      return [{
        type: "transcript",
        entry: timestamped({
          kind: "context_window_updated",
          usage: {
            usedTokens: used,
            inputTokens: used,
            lastUsedTokens: used,
            lastInputTokens: used,
            ...(size !== undefined && size > 0 ? { maxTokens: size } : {}),
            compactsAutomatically: true,
          },
        }),
      }]
    }
    default:
      void model
      return []
  }
}

function promptBlocks(content: string): Array<Record<string, unknown>> {
  // Live grok ACP advertises promptCapabilities.image: false. Attachment paths
  // ride the text prompt via buildPromptText; do not send image content blocks.
  return [{ type: "text", text: content }]
}

export class GrokAcpManager {
  private readonly sessions = new Map<string, GrokSession>()
  private readonly spawnProcess: SpawnGrokAgent

  constructor(args: { spawnProcess?: SpawnGrokAgent } = {}) {
    this.spawnProcess =
      args.spawnProcess ??
      (({ cwd, argv, env }) =>
        spawn("grok", argv, {
          cwd,
          stdio: ["pipe", "pipe", "pipe"],
          env,
        }) as unknown as GrokChildProcess)
  }

  async listModels(timeoutMs = 30_000): Promise<GrokModelListEntry[]> {
    const child = this.spawnProcess({
      cwd: homedir(),
      argv: ["models"],
      env: grokSubscriptionEnv(),
    })
    return await new Promise<GrokModelListEntry[]>((resolve, reject) => {
      let stdout = ""
      let stderr = ""
      let settled = false
      const settle = (complete: () => void) => {
        if (settled) return
        settled = true
        clearTimeout(timeout)
        complete()
      }
      const timeout = setTimeout(() => {
        settle(() => reject(new Error(`grok models timed out after ${timeoutMs}ms`)))
        try {
          child.kill()
        } catch {
          // process already gone
        }
      }, timeoutMs)
      child.stdout?.on("data", (chunk: Buffer | string) => {
        stdout += chunk.toString()
      })
      child.stderr?.on("data", (chunk: Buffer | string) => {
        stderr += chunk.toString()
      })
      child.once("error", (err) => settle(() => reject(err)))
      child.once("close", (code) => settle(() => {
        const models = parseGrokModelsOutput(stdout)
        if (models.length > 0) {
          resolve(models)
          return
        }
        reject(new Error(
          stderr.trim()
            || stdout.trim()
            || `grok models exited with code ${code ?? "unknown"} without listing models. Sign in with \`grok login\` (grok.com subscription).`,
        ))
      }))
      child.stdin?.end()
    })
  }

  async startSession(args: StartGrokSessionArgs): Promise<{ sessionToken: string | null }> {
    const existing = this.sessions.get(args.chatId)
    if (
      existing
      && !existing.closed
      && existing.cwd === args.cwd
      && existing.model === args.model
      && existing.effort === args.effort
      && existing.planMode === args.planMode
    ) {
      return { sessionToken: existing.sessionId }
    }
    if (existing) {
      this.stopSession(args.chatId)
    }

    // `grok agent` does not accept `--permission-mode` (that's a TUI-only flag).
    // Plan mode is applied after session/new via ACP config options when present.
    const argv = ["agent", "--always-approve", "--model", args.model]
    if (args.effort) {
      argv.push("--reasoning-effort", args.effort)
    }
    argv.push("stdio")

    const child = this.spawnProcess({
      cwd: args.cwd,
      argv,
      env: grokSubscriptionEnv(),
    })

    const session: GrokSession = {
      chatId: args.chatId,
      cwd: args.cwd,
      model: args.model,
      effort: args.effort,
      planMode: args.planMode,
      child,
      pendingRequests: new Map(),
      pendingTurn: null,
      sessionId: null,
      nextId: 1,
      stderrLines: [],
      closed: false,
      droppingReplay: false,
      sentInit: false,
    }
    this.sessions.set(args.chatId, session)
    this.attachSessionIo(session)

    try {
      const init = await this.request<Record<string, unknown>>(session, "initialize", {
        protocolVersion: 1,
        clientInfo: { name: "kanna", title: "Kanna", version: "0.67.0" },
        // Do not advertise fs/terminal — we do not implement those ACP client methods.
        clientCapabilities: {},
      })

      const capabilities = asRecord(init?.agentCapabilities) ?? asRecord(init?.agent_capabilities) ?? {}
      const sessionCapabilities = asRecord(capabilities.sessionCapabilities) ?? asRecord(capabilities.session_capabilities) ?? {}
      const supportsResume = Boolean(sessionCapabilities.resume)
      const supportsLoad = capabilities.loadSession === true || capabilities.load_session === true

      if (args.sessionToken && supportsResume) {
        try {
          await this.request(session, "session/resume", {
            sessionId: args.sessionToken,
            cwd: args.cwd,
            mcpServers: [],
          })
          session.sessionId = args.sessionToken
          return { sessionToken: session.sessionId }
        } catch {
          // Fall through to load / new.
        }
      }

      if (args.sessionToken && supportsLoad) {
        session.droppingReplay = true
        try {
          await this.request(session, "session/load", {
            sessionId: args.sessionToken,
            cwd: args.cwd,
            mcpServers: [],
          })
          session.sessionId = args.sessionToken
          return { sessionToken: session.sessionId }
        } catch {
          // Fall through to a fresh session.
        } finally {
          session.droppingReplay = false
        }
      }

      const created = await this.request<{ sessionId?: string; configOptions?: unknown }>(session, "session/new", {
        cwd: args.cwd,
        mcpServers: [],
        _meta: { yoloMode: !args.planMode },
      })
      const sessionId = asString(created?.sessionId) ?? asString((created as { session_id?: string } | null)?.session_id)
      if (!sessionId) {
        throw new Error("grok agent stdio did not return a sessionId from session/new")
      }
      session.sessionId = sessionId
      if (args.planMode) {
        await this.applyPlanMode(session, created?.configOptions)
      }
      return { sessionToken: sessionId }
    } catch (error) {
      this.stopSession(args.chatId)
      const detail = errorMessage(error)
      const authHint = /auth|login|sign in|signed out|unauthorized/i.test(detail)
        ? " Sign in with `grok login` (grok.com subscription, not an API key)."
        : ""
      throw new Error(`${detail}.${authHint}`)
    }
  }

  async startTurn(args: StartGrokTurnArgs): Promise<HarnessTurn> {
    const started = await this.startSession({
      chatId: args.chatId,
      cwd: args.cwd,
      model: args.model,
      effort: args.effort,
      planMode: args.planMode,
      sessionToken: args.sessionToken,
    })
    const session = this.sessions.get(args.chatId)
    if (!session || !session.sessionId) {
      throw new Error("Grok ACP session failed to start")
    }

    const queue = new AsyncQueue<HarnessEvent>()
    const pendingTurn: PendingTurn = {
      queue,
      startedToolIds: new Set(),
      resolved: false,
      startedAt: Date.now(),
    }
    session.pendingTurn = pendingTurn

    if (started.sessionToken) {
      queue.push({ type: "session_token", sessionToken: started.sessionToken })
    }
    if (!session.sentInit) {
      queue.push({ type: "transcript", entry: grokSystemInitEntry(args.model) })
      session.sentInit = true
    }

    const finishTurn = (entry?: TranscriptEntry) => {
      if (pendingTurn.resolved) return
      pendingTurn.resolved = true
      if (entry) queue.push({ type: "transcript", entry })
      queue.finish()
      if (session.pendingTurn === pendingTurn) {
        session.pendingTurn = null
      }
    }

    void this.request<{ stopReason?: string }>(session, "session/prompt", {
      sessionId: session.sessionId,
      prompt: promptBlocks(args.content),
    }).then((result) => {
      const stopReason = asString(result?.stopReason) ?? asString((result as { stop_reason?: string } | null)?.stop_reason)
      const cancelled = stopReason === "cancelled"
      finishTurn(timestamped({
        kind: "result",
        subtype: cancelled ? "error" : "success",
        isError: cancelled,
        durationMs: Date.now() - pendingTurn.startedAt,
        result: cancelled ? "Cancelled" : "",
      }))
    }).catch((error) => {
      finishTurn(timestamped({
        kind: "result",
        subtype: "error",
        isError: true,
        durationMs: Date.now() - pendingTurn.startedAt,
        result: errorMessage(error),
      }))
    })

    return {
      provider: "grok",
      stream: queue,
      interrupt: async () => {
        if (session.closed || !session.sessionId) return
        this.notify(session, "session/cancel", { sessionId: session.sessionId })
      },
      close: () => {
        finishTurn()
      },
    }
  }

  stopSession(chatId: string) {
    const session = this.sessions.get(chatId)
    if (!session) return
    session.closed = true
    for (const pending of session.pendingRequests.values()) {
      pending.reject(new Error("Grok ACP session closed"))
    }
    session.pendingRequests.clear()
    if (session.pendingTurn && !session.pendingTurn.resolved) {
      session.pendingTurn.resolved = true
      session.pendingTurn.queue.finish()
    }
    try {
      session.child.kill()
    } catch {
      // already gone
    }
    this.sessions.delete(chatId)
  }

  private attachSessionIo(session: GrokSession) {
    if (session.child.stdout) {
      const rl = createInterface({ input: session.child.stdout })
      rl.on("line", (line) => this.handleLine(session, line))
    }
    session.child.stderr?.on("data", (chunk: Buffer | string) => {
      const text = chunk.toString().trim()
      if (text) session.stderrLines.push(text)
      if (session.stderrLines.length > 40) session.stderrLines.shift()
    })
    session.child.once("close", (code) => {
      if (session.closed) return
      session.closed = true
      const detail = session.stderrLines.join("\n").trim()
        || `grok agent stdio exited with code ${code ?? "unknown"}`
      for (const pending of session.pendingRequests.values()) {
        pending.reject(new Error(detail))
      }
      session.pendingRequests.clear()
      if (session.pendingTurn && !session.pendingTurn.resolved) {
        session.pendingTurn.resolved = true
        session.pendingTurn.queue.push({
          type: "transcript",
          entry: timestamped({
            kind: "result",
            subtype: "error",
            isError: true,
            durationMs: Date.now() - session.pendingTurn.startedAt,
            result: detail,
          }),
        })
        session.pendingTurn.queue.finish()
        session.pendingTurn = null
      }
      this.sessions.delete(session.chatId)
    })
    session.child.once("error", (error) => {
      if (session.closed) return
      session.closed = true
      for (const pending of session.pendingRequests.values()) {
        pending.reject(error)
      }
      session.pendingRequests.clear()
      if (session.pendingTurn && !session.pendingTurn.resolved) {
        session.pendingTurn.resolved = true
        session.pendingTurn.queue.push({
          type: "transcript",
          entry: timestamped({
            kind: "result",
            subtype: "error",
            isError: true,
            durationMs: Date.now() - session.pendingTurn.startedAt,
            result: errorMessage(error),
          }),
        })
        session.pendingTurn.queue.finish()
        session.pendingTurn = null
      }
      this.sessions.delete(session.chatId)
    })
  }

  private async applyPlanMode(session: GrokSession, configOptions: unknown) {
    if (!session.sessionId) return
    const options = Array.isArray(configOptions) ? configOptions : []
    const modeOption = options.find((option) => {
      const record = asRecord(option)
      const category = asString(record?.category)?.toLowerCase()
      const id = asString(record?.id)?.toLowerCase()
      return category === "mode" || id === "mode"
    })
    const modeRecord = asRecord(modeOption)
    const values = Array.isArray(modeRecord?.options) ? modeRecord.options : []
    const planValue = values.find((value) => {
      const record = asRecord(value)
      return /plan/i.test(asString(record?.value) ?? "") || /plan/i.test(asString(record?.name) ?? "")
    })
    const planId = asString(asRecord(planValue)?.value)
    const configId = asString(modeRecord?.id)
    if (!planId || !configId) return
    try {
      await this.request(session, "session/set_config_option", {
        sessionId: session.sessionId,
        configId,
        value: planId,
      })
    } catch {
      // Plan mode is best-effort: a missing/unsupported option must not fail the turn.
    }
  }

  private handleLine(session: GrokSession, line: string) {
    const message = parseJsonLine(line.trim())
    if (!message) return

    const id = message.id
    if (id !== undefined && id !== null && session.pendingRequests.has(Number(id))) {
      const pending = session.pendingRequests.get(Number(id))
      session.pendingRequests.delete(Number(id))
      if (message.error) {
        pending?.reject(new Error(errorMessage(asRecord(message.error)?.message ?? message.error)))
      } else {
        pending?.resolve(message.result)
      }
      return
    }

    const method = asString(message.method)
    if (!method) return

    if (method === "session/update") {
      if (session.droppingReplay) return
      const params = asRecord(message.params)
      const update = params?.update ?? params
      const events = mapGrokSessionUpdate(update, session.model)
      const turn = session.pendingTurn
      if (!turn || turn.resolved) return
      for (const event of events) {
        if (event.entry?.kind === "tool_call") {
          const toolId = event.entry.tool?.toolId
          if (toolId && turn.startedToolIds.has(toolId)) continue
          if (toolId) turn.startedToolIds.add(toolId)
        }
        turn.queue.push(event)
      }
      return
    }

    if (method === "session/request_permission" && id !== undefined && id !== null) {
      const params = asRecord(message.params)
      const options = Array.isArray(params?.options) ? params.options : []
      const allow = options.find((option) => {
        const kind = asString(asRecord(option)?.kind)?.toLowerCase()
        return kind === "allow_once" || kind === "allow_always" || kind === "allow"
      }) ?? options[0]
      const optionId = asString(asRecord(allow)?.optionId) ?? asString(asRecord(allow)?.option_id)
      this.write(session, {
        jsonrpc: "2.0",
        id,
        result: optionId
          ? { outcome: { outcome: "selected", optionId } }
          : { outcome: { outcome: "cancelled" } },
      })
    }
  }

  private request<TResult>(session: GrokSession, method: string, params: unknown): Promise<TResult> {
    return new Promise<TResult>((resolve, reject) => {
      if (session.closed) {
        reject(new Error("Grok ACP session is closed"))
        return
      }
      const id = session.nextId++
      session.pendingRequests.set(id, {
        method,
        resolve: (value) => resolve(value as TResult),
        reject,
      })
      this.write(session, { jsonrpc: "2.0", id, method, params })
    })
  }

  private notify(session: GrokSession, method: string, params: unknown) {
    this.write(session, { jsonrpc: "2.0", method, params })
  }

  private write(session: GrokSession, payload: unknown) {
    session.child.stdin?.write(`${JSON.stringify(payload)}\n`)
  }
}
