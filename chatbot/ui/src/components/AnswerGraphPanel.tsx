import cytoscape, { type Core } from "cytoscape";
import { Network, Scan, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { ChatResponse } from "../lib/types";

const COLORS: Record<string, string> = {
  Author: "#2764ae",
  Paper: "#18724b",
  Institution: "#a16207",
  Method: "#8b4ea1",
  Dataset: "#bd4b3e",
  Task: "#397f8c",
  Topic: "#6d7335",
};

export function AnswerGraphPanel({ response, onClose }: { response: ChatResponse | null; onClose: () => void }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<Core | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const graph = response?.answer_graph;

  useEffect(() => {
    setSelectedId(null);
    if (!containerRef.current || !graph?.nodes.length) return;
    const instance = cytoscape({
      container: containerRef.current,
      elements: [
        ...graph.nodes.map((node) => ({ data: { ...node, kind: node.label, label: node.name } })),
        ...graph.edges.map((edge) => ({ data: edge })),
      ],
      style: [
        {
          selector: "node",
          style: {
            "background-color": (node) => COLORS[String(node.data("kind"))] ?? "#64748b",
            "border-color": "#ffffff",
            "border-width": 2,
            width: 27,
            height: 27,
            label: "data(label)",
            color: "#17324d",
            "font-size": 10,
            "text-wrap": "ellipsis",
            "text-max-width": "125px",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.92,
            "text-background-padding": "2px",
            "text-valign": "bottom",
            "text-margin-y": 6,
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.8,
            "line-color": "#93a5b7",
            "target-arrow-color": "#93a5b7",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.7,
            "curve-style": "bezier",
            opacity: 0.8,
          },
        },
        { selector: "node:selected", style: { "border-color": "#d4942b", "border-width": 4 } },
      ],
      layout: { name: "cose", animate: false, randomize: false, nodeRepulsion: () => 4000, idealEdgeLength: () => 85 },
      minZoom: 0.2,
      maxZoom: 3,
    });
    instance.on("tap", "node", (event) => setSelectedId(String(event.target.id())));
    graphRef.current = instance;
    return () => { instance.destroy(); graphRef.current = null; };
  }, [graph]);

  const selected = graph?.nodes.find((node) => node.id === selectedId);
  const relatedEdges = graph?.edges.filter((edge) => edge.source === selectedId || edge.target === selectedId) ?? [];

  return (
    <aside className="answer-graph-panel" aria-label="Đồ thị của câu trả lời">
      <div className="answer-graph-panel__header">
        <div><span className="eyebrow"><Network aria-hidden="true" /> GRAPH THEO CÂU HỎI</span><h2>Bằng chứng liên kết</h2></div>
        <button className="icon-button icon-button--small" onClick={onClose} aria-label="Đóng đồ thị"><X aria-hidden="true" /></button>
      </div>
      {graph?.nodes.length ? (
        <>
          <div className="answer-graph-panel__meta">
            <span>{graph.nodes.length} node · {graph.edges.length} quan hệ</span>
            <button onClick={() => graphRef.current?.fit(undefined, 24)}><Scan aria-hidden="true" /> Vừa khung</button>
          </div>
          <div ref={containerRef} className="answer-graph-panel__canvas" aria-label="Đồ thị tương tác của câu trả lời" />
          {selected ? (
            <div className="answer-graph-panel__detail">
              <small>{selected.label}</small><strong>{selected.name}</strong>
              <span>{selected.id}</span>
              {relatedEdges.length > 0 && <ul>{relatedEdges.slice(0, 8).map((edge) => (
                <li key={edge.id}>{edge.predicate.replaceAll("_", " ")} · {graph.nodes.find((node) => node.id === (edge.source === selectedId ? edge.target : edge.source))?.name ?? "?"}</li>
              ))}</ul>}
            </div>
          ) : <p className="answer-graph-panel__hint">Chạm vào node để xem thực thể và quan hệ.</p>}
          {graph.truncated && <p className="answer-graph-panel__hint">Đồ thị chỉ hiện một phần các quan hệ của lượt hỏi này.</p>}
          <p className="answer-graph-panel__hint">Đồ thị lấy từ các quan hệ của lượt hỏi này; vị trí node do giao diện tính.</p>
        </>
      ) : <p className="answer-graph-panel__empty">{response ? "Lượt hỏi này chưa trả về thực thể hoặc quan hệ để vẽ." : "Chọn một câu trả lời để xem graph của lượt hỏi đó."}</p>}
    </aside>
  );
}
