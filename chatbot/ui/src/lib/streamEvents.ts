// Human-readable labels for the SSE progress events emitted by /api/chat/stream.

export function describeStreamEvent(event: string, data: unknown): string {
  const payload = (data ?? {}) as Record<string, unknown>;
  switch (event) {
    case "start":
      return "Bắt đầu xử lý…";
    case "parse":
      return `Đã hiểu câu hỏi (tuyến: ${String(payload.route ?? "?")}, ý định: ${String(payload.intent ?? "?")})`;
    case "linked":
      return "Đã nối thực thể với graph…";
    case "query_start":
      return `Đang truy vấn graph: ${String(payload.action ?? "?")}…`;
    case "query_result":
      return `Nhận ${String(payload.records ?? 0)} bản ghi (${String(payload.new_facts ?? 0)} fact mới)`;
    case "decision":
      return `Quyết định bước tiếp theo: ${String(payload.decision ?? "?")}`;
    case "answer":
      return "Đang soạn câu trả lời từ bằng chứng…";
    case "done":
      return "Hoàn tất";
    default:
      return event;
  }
}