import { useMemo, useState } from "react";
import { itemMatches, itemSubtitle, itemTitle } from "../items";
import type { DatasetResponse } from "../types";

interface SidebarProps {
  dataset: DatasetResponse;
  selected: number | null;
  onSelect: (index: number) => void;
  onSelectFile: (file: string) => void;
}

export function Sidebar({ dataset, selected, onSelect, onSelectFile }: SidebarProps) {
  const [query, setQuery] = useState("");

  const visible = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    return dataset.items
      .map((item, index) => ({ item, index }))
      .filter(({ item }) => itemMatches(item, normalized));
  }, [dataset.items, query]);

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <h1>Satyrn Dataset Viewer</h1>
        <p className="source-name" title={dataset.path}>
          {dataset.source}
        </p>
        <input
          className="search"
          type="search"
          placeholder="Filter items…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        <span className="count">
          {visible.length} / {dataset.count} items
        </span>
        {dataset.errors.length > 0 && (
          <p className="warning">{dataset.errors.length} malformed line(s) were skipped.</p>
        )}
      </div>
      <nav className="item-list">
        {visible.map(({ item, index }) => (
          <button
            key={index}
            type="button"
            className={index === selected ? "item-link active" : "item-link"}
            onClick={() => onSelect(index)}
          >
            <span className="item-link-title">{itemTitle(item, index)}</span>
            <span className="item-link-meta">{itemSubtitle(item)}</span>
            <span className="item-link-line">#{item._viewer?.line}</span>
          </button>
        ))}
      </nav>
      <div className="file-list-header">Dataset Files</div>
      <nav className="file-list" aria-label="Dataset files">
        {dataset.files.map((name) => (
          <button
            key={name}
            type="button"
            className={name === dataset.source ? "item-link active" : "item-link"}
            onClick={() => onSelectFile(name)}
          >
            <svg
              className="file-icon"
              width="14"
              height="14"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.4"
              aria-hidden="true"
            >
              <path d="M4 2h5.5L13 5.5V14H4z" />
              <path d="M9.5 2v3.5H13" />
            </svg>
            <span className="item-link-title">{name}</span>
          </button>
        ))}
      </nav>
    </aside>
  );
}
