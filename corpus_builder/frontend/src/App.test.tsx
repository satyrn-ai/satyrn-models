// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { DatasetResponse } from "./types";

const dataset: DatasetResponse = {
  source: "test.jsonl",
  path: "/data/test.jsonl",
  files: ["test.jsonl", "other.jsonl"],
  count: 2,
  errors: [],
  items: [
    {
      prompt: [{ role: "user", content: "How do I use `Template`?" }],
      completion: [{ role: "assistant", content: "```\ndef f():\n    pass\n```" }],
      trace: "Thinking it through.",
      metadata: { entry_point: "first_item", pep: "PEP 750" },
      _viewer: { index: 0, line: 1 },
    },
    {
      prompt: "Write a parser.",
      solution: "def parse():\n    pass",
      test_cases: [{ name: "parses", input: "x", expected_output: "y" }],
      metadata: { entry_point: "second_item" },
      _viewer: { index: 1, line: 2 },
    },
  ],
};

function mockFetch(): void {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => new Response(JSON.stringify(dataset), { status: 200 })),
  );
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("App", () => {
  it("renders the first item's conversation with thinking and highlighted code", async () => {
    mockFetch();
    const { container } = render(<App />);

    expect(await screen.findByRole("heading", { level: 2, name: "first_item" })).toBeTruthy();
    expect(screen.getByText("2 / 2 items")).toBeTruthy();
    expect(screen.getByText("Thinking")).toBeTruthy();
    expect(container.querySelector(".message-user code")?.textContent).toBe("Template");
    expect(container.querySelector(".message-assistant .hljs-keyword")).not.toBeNull();
  });

  it("selects items from the sidebar and filters the list", async () => {
    mockFetch();
    const { container } = render(<App />);
    await screen.findByRole("heading", { level: 2, name: "first_item" });

    fireEvent.click(screen.getByRole("button", { name: /second_item/ }));
    expect(screen.getByRole("heading", { level: 2, name: "second_item" })).toBeTruthy();
    expect(screen.getByText("Test cases (1)")).toBeTruthy();
    expect(container.querySelector(".item-link.active")?.textContent).toContain("second_item");

    fireEvent.change(screen.getByPlaceholderText("Filter items…"), { target: { value: "parser" } });
    expect(screen.getByText("1 / 2 items")).toBeTruthy();
    expect(screen.queryByRole("button", { name: /first_item/ })).toBeNull();
  });

  it("reports a failed request", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("", { status: 500 })),
    );
    render(<App />);

    expect(await screen.findByText(/Failed to load dataset: .*500/)).toBeTruthy();
  });

  it("renders CPT text fields by filename extension", async () => {
    const cptDataset: DatasetResponse = {
      source: "cpt.jsonl",
      path: "/data/cpt.jsonl",
      files: ["cpt.jsonl"],
      count: 3,
      errors: [],
      items: [
        { filename: "repo/app.py", text: "def hello():\n    pass", _viewer: { index: 0, line: 1 } },
        { filename: "repo/README.md", text: "# Title\n\nBody", _viewer: { index: 1, line: 2 } },
        { filename: "docs/PEP750.rst", text: "# Raw", _viewer: { index: 2, line: 3 } },
      ],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify(cptDataset), { status: 200 })),
    );

    const { container } = render(<App />);
    await screen.findByRole("heading", { level: 2, name: "repo/app.py" });
    expect(container.querySelector("code.language-python .hljs-keyword")?.textContent).toBe("def");

    fireEvent.click(screen.getByRole("button", { name: /repo\/README\.md/ }));
    expect(container.querySelector(".markdown h1")?.textContent).toBe("Title");

    fireEvent.click(screen.getByRole("button", { name: /docs\/PEP750\.rst/ }));
    expect(container.querySelector(".markdown h1")?.textContent).toBe("Raw");
  });

  it("reloads the viewer when a different file is selected", async () => {
    const otherDataset: DatasetResponse = {
      source: "other.jsonl",
      path: "/data/other.jsonl",
      files: ["test.jsonl", "other.jsonl"],
      count: 1,
      errors: [],
      items: [{ prompt: "Second file", metadata: { entry_point: "other_item" }, _viewer: { index: 0, line: 1 } }],
    };
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const body = String(input).includes("file=other.jsonl") ? otherDataset : dataset;
        return new Response(JSON.stringify(body), { status: 200 });
      }),
    );

    render(<App />);
    await screen.findByRole("heading", { level: 2, name: "first_item" });

    fireEvent.click(screen.getByRole("button", { name: "other.jsonl" }));
    expect(await screen.findByRole("heading", { level: 2, name: "other_item" })).toBeTruthy();
  });
});
