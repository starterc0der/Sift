import { useState } from "react";
import { BarChart } from "./BarChart.jsx";
import { TrendChart } from "./TrendChart.jsx";
import { DataTable } from "./DataTable.jsx";
import { cls } from "./RagAtoms.jsx";

// A report answer now always carries both a table and a chart for the same data (see
// build_report_block) instead of the pipeline guessing which one a question wanted —
// this renders both under one card with a small icon toggle to switch views, matching
// the reference UX. `chart` is only ever missing when the data has no shared axis to
// plot at all (e.g. a single day's totals); `table` is missing only alongside `chart`,
// when there's no data at all — the caller already skips rendering in that case.
export function ChartTableToggle({ chart, table }) {
  const [view, setView] = useState("chart");
  if (!chart) return table ? <DataTable table={table} /> : null;
  if (!table) return chart.kind === "trend" ? <TrendChart chart={chart} /> : <BarChart chart={chart} />;

  return (
    <div className="rag-chart">
      <div className="rag-chart__head">
        {chart.title && <div className="rag-chart__title">{chart.title}</div>}
        <div className="rag-chart-toggle" role="group" aria-label="Switch between graph and table view">
          <button
            type="button"
            className={cls("rag-chart-toggle__btn", view === "chart" && "rag-chart-toggle__btn--active")}
            aria-pressed={view === "chart"}
            title="Graph view"
            onClick={() => setView("chart")}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
              <polyline points="2,12 6,7 9,9 14,3" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
          <button
            type="button"
            className={cls("rag-chart-toggle__btn", view === "table" && "rag-chart-toggle__btn--active")}
            aria-pressed={view === "table"}
            title="Table view"
            onClick={() => setView("table")}
          >
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
              <rect x="2" y="2" width="12" height="12" rx="1.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
              <line x1="2" y1="6.5" x2="14" y2="6.5" stroke="currentColor" strokeWidth="1.1" />
              <line x1="2" y1="10.5" x2="14" y2="10.5" stroke="currentColor" strokeWidth="1.1" />
              <line x1="7" y1="2" x2="7" y2="14" stroke="currentColor" strokeWidth="1.1" />
            </svg>
          </button>
        </div>
      </div>
      {view === "chart"
        ? (chart.kind === "trend" ? <TrendChart chart={chart} embedded /> : <BarChart chart={chart} embedded />)
        : <DataTable table={table} />}
    </div>
  );
}
