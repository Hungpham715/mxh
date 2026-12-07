import { useState } from "react";
import { Quote } from "lucide-react";
import type { Citation, EvidenceSpan } from "../lib/types";

interface ClaimItem {
  key: string;
  span: EvidenceSpan;
  source: Citation;
}

/** Flatten every citation's evidence into one list, numbered in display order. */
function collectClaims(sources: Citation[]): ClaimItem[] {
  const items: ClaimItem[] = [];
  for (const source of sources) {
    const spans = source.evidence ?? [];
    spans.forEach((span, index) => {
      items.push({ key: `${source.paper_id}-${index}`, span, source });
    });
  }
  return items;
}

/** Render the evidence sentence with the claim wrapped in <mark> when its offsets are known. */
function HighlightedSentence({ span }: { span: EvidenceSpan }) {
  if (span.start === null || span.end === null) {
    return <>{span.sentence}</>;
  }
  const before = span.sentence.slice(0, span.start);
  const claimText = span.sentence.slice(span.start, span.end);
  const after = span.sentence.slice(span.end);
  return (
    <>
      {before}
      <mark>{claimText}</mark>
      {after}
    </>
  );
}

/**
 * One chip per answer claim. Clicking a chip opens the abstract sentence that the
 * graph edge was extracted from, so the reader can check the claim against its source.
 */
export function ClaimEvidence({ sources }: { sources: Citation[] }) {
  const [openKey, setOpenKey] = useState<string | null>(null);
  const claims = collectClaims(sources);
  if (claims.length === 0) {
    return null;
  }

  const openClaim = claims.find((item) => item.key === openKey) ?? null;

  function toggle(key: string) {
    if (openKey === key) {
      setOpenKey(null);
    } else {
      setOpenKey(key);
    }
  }

  return (
    <div className="claim-evidence">
      <div className="claim-chips" aria-label="Bằng chứng theo từng ý">
        {claims.map((item, index) => (
          <button
            key={item.key}
            className={item.key === openKey ? "claim-chip claim-chip--active" : "claim-chip"}
            onClick={() => toggle(item.key)}
            aria-expanded={item.key === openKey}
          >
            <Quote aria-hidden="true" />
            <span>{index + 1}. {item.span.claim}</span>
          </button>
        ))}
      </div>
      {openClaim && (
        <blockquote className="claim-quote">
          <p>
            <HighlightedSentence span={openClaim.span} />
          </p>
          <footer>
            Trích nguyên văn từ tóm tắt của{" "}
            <a href={openClaim.source.url} target="_blank" rel="noreferrer">
              {openClaim.source.title}
            </a>
          </footer>
        </blockquote>
      )}
    </div>
  );
}
