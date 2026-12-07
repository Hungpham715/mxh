// Local persistence for conversations and the anonymous memory user id.
// Storage failures (private window, blocked site data) degrade to in-memory state.

import type { Conversation } from "./types";

const STORAGE_KEY = "mxh-graphrag-conversations-v1";
const USER_ID_KEY = "mxh-graphrag-user-id";

export function newConversation(): Conversation {
  return { id: crypto.randomUUID(), title: "Hội thoại mới", messages: [], updatedAt: Date.now() };
}

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return [newConversation()];
    }
    const parsed = JSON.parse(raw) as Conversation[];
    return parsed.length > 0 ? parsed : [newConversation()];
  } catch {
    return [newConversation()];
  }
}

export function saveConversations(conversations: Conversation[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations.slice(0, 30)));
}

// Anonymous id for the server's long-term memory. Not a login: clearing site data resets it.
export function loadUserId(): string {
  try {
    const stored = localStorage.getItem(USER_ID_KEY);
    if (stored) {
      return stored;
    }
    const created = crypto.randomUUID();
    localStorage.setItem(USER_ID_KEY, created);
    return created;
  } catch {
    // Storage blocked (private window): memory still works for this page load.
    return crypto.randomUUID();
  }
}