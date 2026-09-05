// Renders a {columns, rows} spec from the answer model's ```table block (see
// src/connectors/live_data.py's TableParser) — the live-data answer path's default
// format. Same "no library, plain elements" approach as BarChart.

export function DataTable({ table }) {
  const { columns, rows } = table;
  return (
    <div className="rag-data-table__scroll">
      <table className="rag-data-table">
        <thead>
          <tr>
            {columns.map((c, i) => (
              <th key={i}>{c}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, ri) => (
            <tr key={ri}>
              {row.map((cell, ci) => (
                // A plain object/array cell (e.g. a JSON/JSONB column the SQL agent
                // selected raw) must never reach String() — JS's default toString on a
                // plain object is the literal text "[object Object]", not an error, so
                // this was silently shipping unreadable cells. JSON.stringify at least
                // shows the real content.
                <td key={ci}>
                  {cell === "" ? "—" : cell === null ? "No data" : typeof cell === "object" ? JSON.stringify(cell) : String(cell)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
