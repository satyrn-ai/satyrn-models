import { useEffect, useState } from "react";
import { Viewer } from "./components/Viewer";
import type { DatasetResponse } from "./types";

type LoadState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; dataset: DatasetResponse };

export function App() {
  const [file, setFile] = useState<string | null>(null);
  const [state, setState] = useState<LoadState>({ status: "loading" });

  useEffect(() => {
    let cancelled = false;
    setState({ status: "loading" });
    (async () => {
      try {
        const url = file ? `/api/dataset?file=${encodeURIComponent(file)}` : "/api/dataset";
        const response = await fetch(url);
        if (!response.ok) {
          throw new Error(`Request failed with status ${response.status}`);
        }
        const dataset = (await response.json()) as DatasetResponse;
        if (!cancelled) setState({ status: "ready", dataset });
      } catch (error) {
        if (!cancelled) setState({ status: "error", message: String(error) });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [file]);

  if (state.status === "loading") {
    return <p className="loading">Loading dataset…</p>;
  }
  if (state.status === "error") {
    return <p className="error">Failed to load dataset: {state.message}</p>;
  }
  return <Viewer key={state.dataset.path} dataset={state.dataset} onSelectFile={setFile} />;
}
