import { useEffect, useRef, useState } from "react";
import { ItemView } from "./ItemView";
import { Sidebar } from "./Sidebar";
import type { DatasetResponse } from "../types";

interface ViewerProps {
  dataset: DatasetResponse;
  onSelectFile: (file: string) => void;
}

export function Viewer({ dataset, onSelectFile }: ViewerProps) {
  const [selected, setSelected] = useState<number | null>(dataset.items.length > 0 ? 0 : null);
  const contentRef = useRef<HTMLElement>(null);

  useEffect(() => {
    if (contentRef.current) contentRef.current.scrollTop = 0;
  }, [selected]);

  return (
    <div className="layout">
      <Sidebar dataset={dataset} selected={selected} onSelect={setSelected} onSelectFile={onSelectFile} />
      <main className="content" ref={contentRef}>
        {selected === null ? (
          <p className="empty">The dataset is empty.</p>
        ) : (
          <ItemView item={dataset.items[selected]} />
        )}
      </main>
    </div>
  );
}
