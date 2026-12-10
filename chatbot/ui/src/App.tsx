import { LayoutDashboard, MessageSquare, Moon, Network, Sun } from "lucide-react";
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { ChatMessage } from "./components/ChatMessage";
import { Composer } from "./components/Composer";
import { Sidebar } from "./components/Sidebar";
import { getHealth, getPublicConfig, sendChat, streamChat } from "./lib/api";
import { describeStreamEvent } from "./lib/streamEvents";
import { loadConversations, loadUserId, newConversation, saveConversations } from "./lib/storage";
import type {
  ChatResponse,
  Conversation,
  HealthStatus,
  HistoryMessage,
  Message,
  PublicConfig,
} from "./lib/types";

const THEME_KEY = "mxh-graphrag-theme";
const AtlasDashboard = lazy(() =>
  import("./components/AtlasDashboard").then((module) => ({ default: module.AtlasDashboard })),
);
const AnswerGraphPanel = lazy(() =>
  import("./components/AnswerGraphPanel").then((module) => ({ default: module.AnswerGraphPanel })),
);
const DEFAULT_CONFIG: PublicConfig = {
  mode: "fake",
  graph_provider: "fake",
  llm_provider: "fake",
  scope_id: "nlpgraph-v1",
  max_iterations: 5,
  max_records_per_query: 20,
  max_graph_hops: 5,
  debug_traces: true,
  enable_sse: true,
};

const SUGGESTIONS = [
  "An Nguyen có những bài báo nào?",
  "Đồng tác giả của An Nguyen là ai?",
  "Đường kết nối giữa An Nguyen và Binh Tran?",
  "Top tác giả có nhiều đồng tác giả nhất",
];

const USER_ID = loadUserId();

export default function App() {
  const [conversations, setConversations] = useState<Conversation[]>(loadConversations);
  const [activeId, setActiveId] = useState(conversations[0].id);
  const [config, setConfig] = useState<PublicConfig>(DEFAULT_CONFIG);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [graphOpen, setGraphOpen] = useState(true);
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const stored = localStorage.getItem(THEME_KEY);
    if (stored === "light" || stored === "dark") return stored;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  const [busy, setBusy] = useState(false);
  const [pendingEvent, setPendingEvent] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<"chat" | "atlas">(() =>
    window.location.hash === "#atlas" ? "atlas" : "chat",
  );
  const controllerRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const active = useMemo(
    () => conversations.find((conversation) => conversation.id === activeId) ?? conversations[0],
    [activeId, conversations],
  );
  const selectedAnswer = (selectedMessageId && active.messages.find((message) => message.id === selectedMessageId))
    || [...active.messages].reverse().find((message) => message.response);

  useEffect(() => {
    saveConversations(conversations);
  }, [conversations]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  useEffect(() => {
    window.history.replaceState(null, "", view === "atlas" ? "#atlas" : "#chat");
  }, [view]);

  useEffect(() => {
    Promise.all([getPublicConfig(), getHealth()])
      .then(([publicConfig, healthStatus]) => {
        setConfig(publicConfig);
        setHealth(healthStatus);
      })
      .catch((caught: unknown) => setError(caught instanceof Error ? caught.message : "Không kết nối được API."));
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [active.messages]);

  function updateConversation(conversationId: string, updater: (conversation: Conversation) => Conversation) {
    setConversations((current) =>
      current.map((conversation) => (conversation.id === conversationId ? updater(conversation) : conversation)),
    );
  }

  function addConversation() {
    const created = newConversation();
    setConversations((current) => [created, ...current]);
    setActiveId(created.id);
    setSelectedMessageId(null);
    setError(null);
    setView("chat");
  }

  function renameConversation(id: string) {
    const current = conversations.find((conversation) => conversation.id === id);
    const title = window.prompt("Tên hội thoại", current?.title ?? "");
    if (!title?.trim()) {
      return;
    }
    updateConversation(id, (conversation) => ({ ...conversation, title: title.trim(), updatedAt: Date.now() }));
  }

  function deleteConversation(id: string) {
    const selected = conversations.find((conversation) => conversation.id === id);
    if (!window.confirm(`Xóa hội thoại “${selected?.title ?? "không tên"}”?`)) {
      return;
    }
    setConversations((current) => {
      const remaining = current.filter((conversation) => conversation.id !== id);
      if (remaining.length > 0) {
        if (activeId === id) {
          setActiveId(remaining[0].id);
          setSelectedMessageId(null);
        }
        return remaining;
      }
      const replacement = newConversation();
      setActiveId(replacement.id);
      setSelectedMessageId(null);
      return [replacement];
    });
  }

  async function ask(question: string) {
    if (busy) {
      return;
    }
    setBusy(true);
    setError(null);
    const requestConversationId = active.id;
    // Send the real conversation history so the backend can resolve follow-ups
    // ("đồng tác giả của người đó?") and answer history meta-questions.
    const history: HistoryMessage[] = active.messages
      .filter((message) => !message.pending && message.content.trim().length > 0)
      .slice(-12)
      .map((message) => ({ role: message.role, content: message.content.slice(0, 2000) }));
    // The conversation id doubles as the server session id (short-term memory + summary).
    const memoryIds = { session_id: requestConversationId, user_id: USER_ID };
    const userMessage: Message = { id: crypto.randomUUID(), role: "user", content: question };
    const pendingId = crypto.randomUUID();
    const pendingMessage: Message = { id: pendingId, role: "assistant", content: "", pending: true };
    setSelectedMessageId(pendingId);
    setGraphOpen(true);
    updateConversation(requestConversationId, (conversation) => ({
      ...conversation,
      title: conversation.messages.length === 0 ? question.slice(0, 52) : conversation.title,
      messages: [...conversation.messages, userMessage, pendingMessage],
      updatedAt: Date.now(),
    }));
    const controller = new AbortController();
    controllerRef.current = controller;

    try {
      let response: ChatResponse;
      if (config.enable_sse) {
        try {
          response = await streamChat(
            question,
            true,
            (event) => setPendingEvent(describeStreamEvent(event.event, event.data)),
            history,
            controller.signal,
            memoryIds,
          );
        } catch (streamError) {
          if (controller.signal.aborted) {
            throw streamError;
          }
          response = await sendChat(question, true, history, controller.signal, memoryIds);
        }
      } else {
        response = await sendChat(question, true, history, controller.signal, memoryIds);
      }
      updateConversation(requestConversationId, (conversation) => ({
        ...conversation,
        messages: conversation.messages.map((message) =>
          message.id === pendingId
            ? { ...message, content: response.answer, response, pending: false }
            : message,
        ),
        updatedAt: Date.now(),
      }));
    } catch (caught: unknown) {
      const message = caught instanceof Error ? caught.message : "Yêu cầu thất bại.";
      if (message.includes("aborted")) {
        updateConversation(requestConversationId, (conversation) => ({
          ...conversation,
          messages: conversation.messages.filter((item) => item.id !== pendingId),
        }));
      } else {
        setError(message);
        updateConversation(requestConversationId, (conversation) => ({
          ...conversation,
          messages: conversation.messages.map((item) =>
            item.id === pendingId ? { ...item, content: message, pending: false } : item,
          ),
        }));
      }
    } finally {
      controllerRef.current = null;
      setBusy(false);
      setPendingEvent(null);
    }
  }

  function stop() {
    controllerRef.current?.abort();
  }

  const degraded = health?.status === "degraded";
  return (
    <div className="app-shell">
      <Sidebar
        conversations={conversations}
        activeId={active.id}
        collapsed={sidebarCollapsed}
        mode={config.mode}
        onToggle={() => setSidebarCollapsed((value) => !value)}
        onNew={addConversation}
        onSelect={(id) => { setActiveId(id); setSelectedMessageId(null); setView("chat"); }}
        onRename={renameConversation}
        onDelete={deleteConversation}
      />
      <main id="main-chat" className="chat-main">
        <header className="topbar">
          <div className="brand-lockup">
            <Network aria-hidden="true" />
            <div><strong>NLP Graph Atlas</strong><span>{config.scope_id}</span></div>
          </div>
          <div className="topbar__actions">
            <nav className="view-switcher" aria-label="Chuyển khu vực">
              <button className={view === "chat" ? "view-switcher__active" : ""} onClick={() => setView("chat")}><MessageSquare aria-hidden="true" />Chat</button>
              <button className={view === "atlas" ? "view-switcher__active" : ""} onClick={() => setView("atlas")}><LayoutDashboard aria-hidden="true" />Atlas</button>
            </nav>
            <span className={degraded ? "health-dot health-dot--bad" : "health-dot"}>
              {health ? (degraded ? "Dịch vụ chưa sẵn sàng" : "Đã kết nối") : "Đang kiểm tra"}
            </span>
            <button className="icon-button" onClick={() => setTheme((value) => (value === "light" ? "dark" : "light"))} aria-label="Đổi giao diện sáng tối">
              {theme === "light" ? <Moon aria-hidden="true" /> : <Sun aria-hidden="true" />}
            </button>
          </div>
        </header>

        {view === "chat" && config.mode === "fake" && <div className="simulation-banner">SIMULATED CHAT — no real LLM/DB · Atlas vẫn đọc snapshot phân tích thật.</div>}
        {view === "chat" && degraded && <div className="service-alert" role="alert"><strong>Chế độ real chưa sẵn sàng.</strong><span>{health?.llm.detail} · {health?.graph.detail}</span></div>}
        {error && <div className="error-alert" role="alert" tabIndex={-1}>{error}</div>}

        {view === "atlas" ? <Suspense fallback={<section className="atlas-loading">Đang tải Atlas…</section>}><AtlasDashboard onAsk={(question) => { setView("chat"); void ask(question); }} /></Suspense> : <div className={`chat-workspace${graphOpen && active.messages.length > 0 ? " chat-workspace--with-graph" : ""}`}><section className="message-stage" aria-label="Nội dung hội thoại">
          {active.messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state__mark"><Network aria-hidden="true" /></div>
              <h1>Đi theo bằng chứng trong graph.</h1>
              <p>Đặt câu hỏi mở về tác giả, bài báo, tổ chức, venue, chủ đề và quan hệ trích dẫn trong corpus NLP 2023–2025.</p>
              {config.mode === "fake" && (
                <div className="suggestion-grid">
                  {SUGGESTIONS.map((suggestion) => <button key={suggestion} onClick={() => ask(suggestion)}>{suggestion}</button>)}
                </div>
              )}
            </div>
          ) : (
            <div className="messages">
              {active.messages.map((message) => <ChatMessage key={message.id} message={message} graphSelected={graphOpen && selectedAnswer?.id === message.id} onShowGraph={() => { setSelectedMessageId(message.id); setGraphOpen(true); }} />)}
              {busy && pendingEvent && (
                <div className="live-status" role="status" aria-live="polite">{pendingEvent}</div>
              )}
              <div ref={endRef} />
            </div>
          )}
        </section>{graphOpen && active.messages.length > 0 && <Suspense fallback={null}><AnswerGraphPanel response={selectedAnswer?.response ?? null} onClose={() => setGraphOpen(false)} /></Suspense>}</div>}
        {view === "chat" && <Composer busy={busy} disabled={Boolean(degraded)} onSend={ask} onStop={stop} />}
      </main>
    </div>
  );
}

