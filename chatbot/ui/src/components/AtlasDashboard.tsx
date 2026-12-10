import cytoscape, { type Core } from "cytoscape";
import fcose from "cytoscape-fcose";
import { BookOpen, CircleDot, Database, ExternalLink, Search, ShieldCheck, Users } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { getAtlasSnapshot } from "../lib/api";
import type { AtlasNode, AtlasPaperNode, AtlasSnapshot } from "../lib/types";

const COMMUNITY_COLORS = [
  "#2764ae", "#a16207", "#18724b", "#8b4ea1", "#bd4b3e", "#397f8c", "#6d7335", "#6d5ca8",
];
cytoscape.use(fcose);

interface AtlasDashboardProps {
  onAsk: (question: string) => void;
}

type GraphKind = "authors" | "papers";

function formatNumber(value: number): string {
  return new Intl.NumberFormat("vi-VN").format(value);
}

function openAlexUrl(id: string): string | null {
  const normalized = id.startsWith("oa:") ? id.slice(3) : id;
  return /^[AWI]\d+$/.test(normalized) ? `https://openalex.org/${normalized}` : null;
}

export function AtlasDashboard({ onAsk }: AtlasDashboardProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const graphRef = useRef<Core | null>(null);
  const [snapshot, setSnapshot] = useState<AtlasSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [graphKind, setGraphKind] = useState<GraphKind>("authors");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    getAtlasSnapshot().then(setSnapshot).catch((caught: unknown) => {
      setError(caught instanceof Error ? caught.message : "Không đọc được snapshot phân tích thật.");
    });
  }, []);

  useEffect(() => {
    setSelectedId(null);
    setQuery("");
  }, [graphKind]);

  const visible = useMemo(() => {
    if (!snapshot) return { nodes: [], edges: [] };
    const needle = query.trim().toLocaleLowerCase("vi");
    if (graphKind === "authors") {
      const nodes = snapshot.graph.nodes.filter((node) =>
        !needle || node.name.toLocaleLowerCase("vi").includes(needle) || node.id.toLocaleLowerCase("vi").includes(needle));
      const ids = new Set(nodes.map((node) => node.id));
      return {
        nodes: nodes.map((node) => ({
          data: { ...node, kind: "author", label: node.name, size: 18 + Math.min(34, node.degree * 0.7) },
        })),
        edges: snapshot.graph.edges
          .filter((edge) => ids.has(edge.source) && ids.has(edge.target))
          .map((edge) => ({ data: { ...edge, kind: "coauthor" } })),
      };
    }
    const paperGraph = snapshot.paper_graph;
    if (!paperGraph) return { nodes: [], edges: [] };
    const nodes = paperGraph.nodes.filter((node) =>
      !needle || node.title.toLocaleLowerCase("vi").includes(needle) || node.id.toLocaleLowerCase("vi").includes(needle));
    const ids = new Set(nodes.map((node) => node.id));
    return {
      nodes: nodes.map((node) => ({
        data: {
          ...node,
          kind: "paper",
          label: node.title,
          size: 22 + Math.min(26, (node.in_degree + node.out_degree) * 5),
        },
      })),
      edges: paperGraph.edges
        .filter((edge) => ids.has(edge.source) && ids.has(edge.target))
        .map((edge) => ({ data: { ...edge, kind: "citation" } })),
    };
  }, [snapshot, query, graphKind]);

  useEffect(() => {
    if (!containerRef.current || !snapshot) return;
    graphRef.current?.destroy();
    // Use the edges to position nodes in both views. Concentric arranged authors into
    // artificial rings unrelated to the coauthorship network.
    const isLargeGraph = visible.nodes.length > 400;
    const graph = cytoscape({
      container: containerRef.current,
      elements: [...visible.nodes, ...visible.edges],
      style: [
        {
          selector: "node[kind = 'author']",
          style: {
            "background-color": (element) => COMMUNITY_COLORS[Number(element.data("community") ?? 0) % COMMUNITY_COLORS.length],
            "border-color": "#ffffff",
            "border-width": 1.5,
            label: isLargeGraph ? "" : "data(label)",
            color: "#17324d",
            "font-size": 9,
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.86,
            "text-background-padding": "2px",
            "text-valign": "bottom",
            "text-margin-y": 6,
            width: "data(size)",
            height: "data(size)",
          },
        },
        {
          selector: "node[kind = 'paper']",
          style: {
            "background-color": "#18724b",
            "border-color": "#ffffff",
            "border-width": 1.5,
            label: isLargeGraph ? "" : "data(label)",
            color: "#17324d",
            "font-size": 8,
            "text-max-width": "150px",
            "text-wrap": "ellipsis",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.9,
            "text-background-padding": "2px",
            "text-valign": "bottom",
            "text-margin-y": 6,
            width: "data(size)",
            height: "data(size)",
          },
        },
        {
          selector: "edge[kind = 'coauthor']",
          style: {
            width: "mapData(shared_count, 1, 10, 1, 6)",
            "line-color": "#9aabba",
            opacity: 0.58,
            "curve-style": "haystack",
          },
        },
        {
          selector: "edge[kind = 'citation']",
          style: {
            width: 1.8,
            "line-color": "#7d91a5",
            "target-arrow-color": "#7d91a5",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.8,
            opacity: 0.72,
            "curve-style": "bezier",
          },
        },
        {
          selector: "node:selected",
          style: {
            "border-color": "#a16207",
            "border-width": 4,
            label: "data(label)",
            "font-size": 10,
            color: "#17324d",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.92,
            "text-background-padding": "2px",
            "text-valign": "bottom",
            "text-margin-y": 6,
          },
        },
      ],
      layout: graphKind === "papers"
        ? { name: "grid", animate: false, avoidOverlap: true, nodeDimensionsIncludeLabels: false, spacingFactor: 1.5, condense: false }
        : isLargeGraph
          ? ({
              name: "fcose",
              quality: "draft",
              animate: false,
              randomize: true,
              nodeSeparation: 110,
              nodeRepulsion: () => 9000,
              idealEdgeLength: () => 120,
              gravity: 0.16,
            } as fcose.FcoseLayoutOptions)
          : { name: "cose", animate: false, randomize: true, nodeRepulsion: () => 14000, idealEdgeLength: () => 130 },
      textureOnViewport: isLargeGraph,
      hideEdgesOnViewport: isLargeGraph,
      pixelRatio: isLargeGraph ? 1 : undefined,
      minZoom: 0.05,
      maxZoom: 3,
    });
    graph.on("tap", "node", (event) => setSelectedId(String(event.target.id())));
    graphRef.current = graph;
    return () => graph.destroy();
  }, [snapshot, visible]);

  const selectedAuthor: AtlasNode | null = graphKind === "authors"
    ? snapshot?.graph.nodes.find((node) => node.id === selectedId) ?? null
    : null;
  const selectedPaper: AtlasPaperNode | null = graphKind === "papers"
    ? snapshot?.paper_graph?.nodes.find((node) => node.id === selectedId) ?? null
    : null;

  if (error) return <section className="atlas-error" role="alert"><strong>Atlas không khả dụng.</strong><span>{error}</span></section>;
  if (!snapshot) return <section className="atlas-loading" aria-live="polite">Đang đọc snapshot phân tích thật…</section>;

  return (
    <section className="atlas-page" aria-label="Bảng phân tích mạng nghiên cứu">
      <header className="atlas-hero">
        <div>
          <span className="eyebrow"><ShieldCheck aria-hidden="true" /> REAL SNAPSHOT · {snapshot.scope_id}</span>
          <h1>Research graph explorer.</h1>
          <p>{snapshot.paper_graph
            ? "Khám phá trực tiếp mạng đồng tác giả và mạng trích dẫn bài báo trong corpus NLP 2023–2025."
            : "Khám phá trực tiếp mạng đồng tác giả trong corpus NLP 2023–2025."}</p>
        </div>
      </header>

      <div className="metric-grid metric-grid--compact">
        <article><Database /><span>Toàn knowledge graph</span><strong>{formatNumber(snapshot.counts.total_nodes)}</strong><small>{formatNumber(snapshot.counts.total_relationships)} quan hệ</small></article>
        <article><Users /><span>Mạng đồng tác giả</span><strong>{formatNumber(snapshot.network_stats.authors_total)}</strong><small>{formatNumber(snapshot.network_stats.edges)} cạnh</small></article>
        {snapshot.paper_graph && (
          <article><BookOpen /><span>Mạng trích dẫn bài báo</span><strong>{formatNumber(snapshot.paper_graph.stats.papers_total)}</strong><small>{formatNumber(snapshot.paper_graph.stats.citation_edges)} trích dẫn nội bộ</small></article>
        )}
      </div>

      <div className="atlas-layout">
        <article className="graph-card">
          <div className="section-heading">
            <div><span className="eyebrow">INTERACTIVE GRAPH</span><h2>{graphKind === "authors" ? "Co-authorship explorer" : "Paper citation explorer"}</h2></div>
            <span>{visible.nodes.length} node · {visible.edges.length} edge</span>
          </div>
          <div className="atlas-kind-switcher" role="group" aria-label="Chọn loại đồ thị">
            <button className={graphKind === "authors" ? "atlas-kind-switcher__active" : ""} onClick={() => setGraphKind("authors")}><Users />Tác giả</button>
            {snapshot.paper_graph && (
              <button className={graphKind === "papers" ? "atlas-kind-switcher__active" : ""} onClick={() => setGraphKind("papers")}><BookOpen />Bài báo</button>
            )}
          </div>
          <div className="atlas-filters">
            <label><Search aria-hidden="true" /><span className="sr-only">Tìm trong đồ thị</span><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={graphKind === "authors" ? "Tìm tác giả…" : "Tìm bài báo…"} /></label>
            <button onClick={() => graphRef.current?.fit(undefined, 36)}>Fit graph</button>
          </div>
          <div ref={containerRef} className="cytoscape-canvas" aria-label={graphKind === "authors" ? "Đồ thị đồng tác giả tương tác" : "Đồ thị trích dẫn bài báo tương tác"} />
          <p className="graph-note">{graphKind === "authors"
            ? `Vị trí được tính từ các cạnh đồng tác giả; dữ liệu không có tọa độ tự nhiên. Kích thước node phản ánh số đồng tác giả, độ dày cạnh phản ánh số bài viết chung. Đang hiển thị ${visible.nodes.length}/${snapshot.network_stats.authors_total} tác giả.`
            : `Corpus có ${Object.entries(snapshot.paper_graph.stats.papers_by_year).map(([year, count]) => `${year}: ${formatNumber(count)}`).join(" · ")} bài. Có ${formatNumber(snapshot.paper_graph.stats.isolates)} bài không có trích dẫn nội bộ; ${formatNumber(snapshot.paper_graph.stats.citation_edges)} mũi tên đi từ bài trích dẫn đến bài được trích dẫn. Đang hiển thị ${visible.nodes.length}/${snapshot.paper_graph.stats.papers_total} bài; corpus không đại diện cho toàn bộ OpenAlex.`}</p>
        </article>

        <aside className="atlas-inspector">
          {selectedAuthor ? (
            <>
              <span className="eyebrow">SELECTED AUTHOR</span><h2>{selectedAuthor.name}</h2>
              {openAlexUrl(selectedAuthor.id)
                ? <a className="atlas-id-link" href={openAlexUrl(selectedAuthor.id) ?? undefined} target="_blank" rel="noreferrer"><code>{selectedAuthor.id}</code><ExternalLink /></a>
                : <code>{selectedAuthor.id}</code>}
              <h3>Evidence papers ({selectedAuthor.papers.length})</h3>
              <ul className="paper-evidence-list">{selectedAuthor.papers.map((paper) => <li key={paper.paper_id}><a href={paper.source_url || openAlexUrl(paper.paper_id) || undefined} target="_blank" rel="noreferrer"><span>{paper.title}</span><small>{paper.year} · {paper.paper_id}</small></a></li>)}</ul>
              <button className="ask-button" onClick={() => onAsk(`Cho mình biết ${selectedAuthor.name} đã công bố những bài nào trong corpus này.`)}>Hỏi GraphRAG về tác giả</button>
            </>
          ) : selectedPaper ? (
            <>
              <span className="eyebrow">SELECTED PAPER</span><h2>{selectedPaper.title}</h2>
              <a className="atlas-id-link" href={selectedPaper.source_url || openAlexUrl(selectedPaper.id) || undefined} target="_blank" rel="noreferrer"><code>{selectedPaper.id}</code><ExternalLink /></a>
              <p className="paper-summary">Xuất bản năm {selectedPaper.year}. Trong snapshot này có {selectedPaper.in_degree} trích dẫn đi vào và {selectedPaper.out_degree} tài liệu tham khảo đi ra.</p>
              <button className="ask-button" onClick={() => onAsk(`Bài “${selectedPaper.title}” được trích dẫn bởi những bài nào trong corpus?`)}>Hỏi GraphRAG về bài báo</button>
            </>
          ) : <div className="inspector-empty"><CircleDot /><h2>Chọn một node</h2><p>Xem đầy đủ bằng chứng bài báo và mở đúng nguồn gốc của thực thể.</p></div>}
        </aside>
      </div>
    </section>
  );
}
