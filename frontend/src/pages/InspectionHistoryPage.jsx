import React, { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  Loader2,
  RotateCcw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import DecisionBadge from "../components/DecisionBadge";
import { deleteInspection, fetchInspections } from "../api/client";

export default function InspectionHistoryPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const pageSize = 10;

  const [search, setSearch] = useState(() => searchParams.get("search") || "");
  const [decision, setDecision] = useState(() => searchParams.get("decision") || "");
  const [modelName, setModelName] = useState(() => searchParams.get("model_name") || "");
  const [dateFrom, setDateFrom] = useState(() => searchParams.get("date_from") || "");
  const [dateTo, setDateTo] = useState(() => searchParams.get("date_to") || "");
  const [sortBy, setSortBy] = useState("created_at");
  const [sortOrder, setSortOrder] = useState("desc");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState(null); // { type: 'success' | 'error', text: string }

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const params = {
        page,
        page_size: pageSize,
        sort_by: sortBy,
        sort_order: sortOrder,
      };
      if (search.trim()) params.search = search.trim();
      if (decision) params.decision = decision;
      if (modelName) params.model_name = modelName;
      if (dateFrom) params.date_from = `${dateFrom}T00:00:00Z`;
      if (dateTo) params.date_to = `${dateTo}T23:59:59Z`;

      const data = await fetchInspections(params);
      setItems(data.items || []);
      setTotal(data.total || 0);
    } catch (err) {
      setError(err.response?.data?.detail || "Failed to load inspection history.");
    } finally {
      setLoading(false);
    }
  }, [page, search, decision, modelName, dateFrom, dateTo, sortBy, sortOrder]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const hasFilters = Boolean(search.trim() || decision || modelName || dateFrom || dateTo);

  const handleResetFilters = () => {
    setPage(1);
    setSearch("");
    setDecision("");
    setModelName("");
    setDateFrom("");
    setDateTo("");
    setSearchParams({});
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    setNotice(null);
    try {
      await deleteInspection(deleteTarget.id);
      const deletedId = deleteTarget.id;
      setDeleteTarget(null);
      setNotice({
        type: "success",
        text: `Inspection ${deletedId} and its associated artifacts were permanently deleted.`,
      });
      if (items.length === 1 && page > 1) {
        setPage((p) => p - 1);
      } else {
        await loadHistory();
      }
    } catch (err) {
      setNotice({
        type: "error",
        text: err.response?.data?.detail || "Failed to delete inspection record.",
      });
      setDeleteTarget(null);
    } finally {
      setDeleting(false);
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-[#0F172A]">Inspection History</h1>
          <p className="text-sm text-[#64748B] mt-1">
            Search, filter, review, or remove past inspection records.
          </p>
        </div>
        {hasFilters && (
          <button
            type="button"
            onClick={handleResetFilters}
            className="vi-btn-secondary inline-flex items-center gap-1.5 px-3 py-2 text-xs self-start"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Filters
          </button>
        )}
      </div>

      {notice && (
        <div
          className={`rounded-xl border p-4 flex items-center justify-between gap-3 text-sm ${
            notice.type === "success"
              ? "bg-[#ECFDF5] border-[#A7F3D0] text-[#059669]"
              : "bg-[#FEF2F2] border-[#FECACA] text-[#DC2626]"
          }`}
        >
          <div className="flex items-center gap-2.5">
            {notice.type === "success" ? (
              <CheckCircle2 className="h-4 w-4 shrink-0" />
            ) : (
              <AlertCircle className="h-4 w-4 shrink-0" />
            )}
            <span>{notice.text}</span>
          </div>
          <button
            type="button"
            onClick={() => setNotice(null)}
            className="p-1 rounded hover:bg-black/5"
            aria-label="Dismiss notification"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Filters */}
      <div className="vi-card p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
        <div className="relative lg:col-span-2">
          <Search className="h-4 w-4 text-[#94A3B8] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setPage(1);
              setSearch(e.target.value);
            }}
            placeholder="Search by ID or filename..."
            className="vi-input w-full pl-9 pr-3 py-2 text-sm"
          />
        </div>

        <select
          value={decision}
          onChange={(e) => {
            setPage(1);
            setDecision(e.target.value);
          }}
          className="vi-input px-3 py-2 text-sm"
          aria-label="Filter by decision"
        >
          <option value="">All Decisions</option>
          <option value="PASS">PASS</option>
          <option value="REVIEW">REVIEW</option>
          <option value="REWORK">REWORK</option>
          <option value="REJECT">REJECT</option>
        </select>

        <select
          value={modelName}
          onChange={(e) => {
            setPage(1);
            setModelName(e.target.value);
          }}
          className="vi-input px-3 py-2 text-sm"
          aria-label="Filter by model"
        >
          <option value="">All Models</option>
          <option value="patchcore">PatchCore</option>
          <option value="unet">U-Net</option>
        </select>

        <input
          type="date"
          value={dateFrom}
          onChange={(e) => {
            setPage(1);
            setDateFrom(e.target.value);
          }}
          className="vi-input px-3 py-2 text-sm"
          aria-label="Filter from date"
        />

        <select
          value={`${sortBy}:${sortOrder}`}
          onChange={(e) => {
            const [col, ord] = e.target.value.split(":");
            setSortBy(col);
            setSortOrder(ord);
          }}
          className="vi-input px-3 py-2 text-sm"
          aria-label="Sort inspections"
        >
          <option value="created_at:desc">Newest First</option>
          <option value="created_at:asc">Oldest First</option>
          <option value="anomaly_score:desc">Highest Score</option>
          <option value="defect_area_px:desc">Largest Defect Area</option>
        </select>
      </div>

      {error && (
        <div className="rounded-xl bg-[#FEF2F2] border border-[#FECACA] p-4 text-sm text-[#DC2626]">
          {error}
        </div>
      )}

      {/* Table */}
      <div className="vi-card overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-[#F8FAFC] border-b border-[#E2E8F0] text-xs font-semibold text-[#64748B] uppercase">
              <tr>
                <th className="px-4 py-3">Inspection ID</th>
                <th className="px-4 py-3">Date & Time</th>
                <th className="px-4 py-3">Category</th>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Score</th>
                <th className="px-4 py-3">Defect Area</th>
                <th className="px-4 py-3">Decision</th>
                <th className="px-4 py-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F1F5F9]">
              {loading ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-[#64748B]">
                    Loading records...
                  </td>
                </tr>
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-10 text-center text-[#64748B]">
                    No inspection records match your filters.
                  </td>
                </tr>
              ) : (
                items.map((row) => (
                  <tr key={row.id} className="hover:bg-[#F1F5F9]/70 transition-colors">
                    <td className="px-4 py-3 font-mono text-xs text-[#1E293B]">
                      {row.id}
                    </td>
                    <td className="px-4 py-3 text-[#64748B]">
                      {new Date(row.created_at).toLocaleString()}
                    </td>
                    <td className="px-4 py-3 capitalize text-[#1E293B]">{row.category}</td>
                    <td className="px-4 py-3 uppercase text-xs font-semibold text-[#1E293B]">
                      {row.model_name}
                    </td>
                    <td className="px-4 py-3 font-mono text-[#1E293B]">
                      {row.anomaly_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-3 text-[#1E293B]">
                      {row.defect_area_px} px ({row.defect_area_pct.toFixed(2)}%)
                    </td>
                    <td className="px-4 py-3">
                      <DecisionBadge decision={row.decision} />
                    </td>
                    <td className="px-4 py-3 text-right">
                      <div className="inline-flex items-center justify-end gap-2">
                        <Link
                          to={`/results/${row.id}`}
                          className="inline-flex items-center gap-1 rounded-lg bg-[#E0F2FE] hover:bg-[#BAE6FD] text-[#0369A1] px-2.5 py-1.5 text-xs font-semibold transition-colors"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          View
                        </Link>
                        <button
                          type="button"
                          onClick={() => setDeleteTarget(row)}
                          className="inline-flex items-center gap-1 rounded-lg bg-[#FEF2F2] hover:bg-[#FEE2E2] border border-[#FECACA] text-[#DC2626] px-2.5 py-1.5 text-xs font-semibold transition-colors"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="px-4 py-3 border-t border-[#E2E8F0] flex items-center justify-between text-xs text-[#64748B]">
          <span>
            Showing page {page} of {totalPages} ({total} total)
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-lg border border-[#E2E8F0] bg-[#FFFFFF] px-2.5 py-1 disabled:opacity-40 hover:bg-[#F1F5F9]"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded-lg border border-[#E2E8F0] bg-[#FFFFFF] px-2.5 py-1 disabled:opacity-40 hover:bg-[#F1F5F9]"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Confirmation Dialog */}
      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-[1px] p-4"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-dialog-title"
        >
          <div className="vi-card w-full max-w-md p-6 space-y-4 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="p-2.5 rounded-xl bg-[#FEF2F2] text-[#DC2626] shrink-0">
                <Trash2 className="h-5 w-5" />
              </div>
              <div>
                <h2 id="delete-dialog-title" className="text-lg font-bold text-[#0F172A]">
                  Delete Inspection Record?
                </h2>
                <p className="text-sm text-[#64748B] mt-1">
                  This will permanently remove inspection{" "}
                  <span className="font-mono font-semibold text-[#0F172A]">
                    {deleteTarget.id}
                  </span>{" "}
                  {deleteTarget.original_filename
                    ? `(${deleteTarget.original_filename})`
                    : ""}{" "}
                  and its associated uploaded image, mask, heatmap, and overlay
                  files. This action cannot be undone.
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-2.5 pt-2">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                className="vi-btn-outline px-4 py-2 text-xs"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={handleConfirmDelete}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#DC2626] hover:bg-[#B91C1C] disabled:opacity-60 text-white px-4 py-2 text-xs font-semibold transition-colors"
              >
                {deleting ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Deleting...
                  </>
                ) : (
                  <>
                    <Trash2 className="h-3.5 w-3.5" />
                    Delete Permanently
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
