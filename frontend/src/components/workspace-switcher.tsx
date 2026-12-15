"use client";

import * as React from "react";
import { Check, ChevronDown, FolderClosed, FolderOpen, Plus, X } from "lucide-react";
import { Button, Spinner } from "@/components/ui/primitives";
import { PolyDocError } from "@/lib/api";
import { useAuth } from "@/lib/auth";
import type { Workspace } from "@/lib/types";
import { cn } from "@/lib/utils";

function nameOf(workspace: Workspace | undefined, index: number): string {
  return workspace?.label || `Workspace ${index + 1}`;
}

function docsLabel(count: number): string {
  return `${count} document${count === 1 ? "" : "s"}`;
}

function lastUsed(iso: string | null): string | null {
  if (!iso) return null;
  // The API sends naive UTC timestamps from SQLite; treat them as UTC.
  const then = new Date(/[zZ]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`).getTime();
  const minutes = Math.round((Date.now() - then) / 60_000);
  if (Number.isNaN(minutes)) return null;
  if (minutes < 2) return "active now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.round(hours / 24);
  return days === 1 ? "yesterday" : `${days} days ago`;
}

type Mode = "closed" | "list" | "create";

/**
 * Workspaces are separate document sets inside one account (say, "Tax papers"
 * and "Scheme circulars"); each sees only its own documents.
 *
 * One popover serves both jobs — switching, and naming a new workspace — so the
 * "+" button and the "New workspace" row lead to the same inline form instead
 * of a browser `prompt()`.
 */
export function WorkspaceSwitcher({ onChange }: { onChange: () => void }) {
  const auth = useAuth();
  const [mode, setMode] = React.useState<Mode>("closed");
  const [name, setName] = React.useState("");
  const [error, setError] = React.useState<string | null>(null);
  const [creating, setCreating] = React.useState(false);

  const rootRef = React.useRef<HTMLDivElement>(null);
  const triggerRef = React.useRef<HTMLButtonElement>(null);
  const listRef = React.useRef<HTMLDivElement>(null);
  const inputRef = React.useRef<HTMLInputElement>(null);
  const listId = React.useId();

  const activeIndex = Math.max(
    0,
    auth.workspaces.findIndex((w) => w.session_id === auth.workspaceId),
  );
  const active = auth.workspaces[activeIndex];

  const close = React.useCallback((restoreFocus = true) => {
    setMode("closed");
    setError(null);
    if (restoreFocus) triggerRef.current?.focus();
  }, []);

  const openList = () => setMode((m) => (m === "list" ? "closed" : "list"));
  const openCreate = () => {
    setName("");
    setError(null);
    setMode("create");
  };

  // Close on a click outside, and on Escape from anywhere inside.
  React.useEffect(() => {
    if (mode === "closed") return;
    const onPointer = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) close(false);
    };
    document.addEventListener("pointerdown", onPointer);
    return () => document.removeEventListener("pointerdown", onPointer);
  }, [mode, close]);

  // Move focus into the panel when it opens: the current workspace, or the
  // name field.
  React.useEffect(() => {
    if (mode === "create") inputRef.current?.focus();
    if (mode === "list") {
      listRef.current
        ?.querySelector<HTMLElement>('[aria-selected="true"]')
        ?.focus();
    }
  }, [mode]);

  function choose(id: string) {
    if (id !== auth.workspaceId) {
      onChange();
      auth.selectWorkspace(id);
    }
    close();
  }

  function onListKeyDown(event: React.KeyboardEvent) {
    const items = Array.from(
      listRef.current?.querySelectorAll<HTMLElement>("[data-item]") ?? [],
    );
    const at = items.indexOf(document.activeElement as HTMLElement);
    const move = (to: number) => items[(to + items.length) % items.length]?.focus();
    if (event.key === "ArrowDown") move(at + 1);
    else if (event.key === "ArrowUp") move(at - 1);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(items.length - 1);
    else return;
    event.preventDefault();
  }

  async function onCreate(event: React.FormEvent) {
    event.preventDefault();
    setCreating(true);
    setError(null);
    try {
      onChange();
      await auth.createWorkspace(name.trim() || undefined);
      close();
    } catch (cause) {
      setError(cause instanceof PolyDocError ? cause.message : "Could not create the workspace.");
    } finally {
      setCreating(false);
    }
  }

  const open = mode !== "closed";

  return (
    <div
      ref={rootRef}
      className="relative flex items-center gap-1"
      onKeyDown={(event) => {
        if (event.key === "Escape" && open) {
          event.stopPropagation();
          close();
        }
      }}
    >
      <button
        ref={triggerRef}
        type="button"
        onClick={openList}
        aria-haspopup="listbox"
        aria-expanded={mode === "list"}
        aria-controls={mode === "list" ? listId : undefined}
        title="Switch workspace — each one has its own documents"
        className={cn(
          "group flex h-8 max-w-[240px] items-center gap-2 rounded-lg border px-2.5 text-[12.5px] transition-colors",
          "border-border bg-surface text-ink hover:border-border-strong hover:bg-surface-2",
          open && "border-accent ring-2 ring-accent/15",
        )}
      >
        <FolderOpen className="h-3.5 w-3.5 shrink-0 text-accent" aria-hidden />
        <span className="truncate font-medium">{nameOf(active, activeIndex)}</span>
        <span className="shrink-0 rounded-full bg-surface-2 px-1.5 py-px text-[10.5px] font-medium tabular-nums text-ink-muted group-hover:bg-surface">
          {active?.document_count ?? 0}
        </span>
        <ChevronDown
          className={cn(
            "h-3.5 w-3.5 shrink-0 text-ink-faint transition-transform",
            mode === "list" && "rotate-180",
          )}
          aria-hidden
        />
      </button>

      <Button
        variant="ghost"
        size="icon"
        onClick={() => (mode === "create" ? close() : openCreate())}
        title="New workspace"
        aria-label="Create a new workspace"
        aria-expanded={mode === "create"}
      >
        <Plus className="h-4 w-4" />
      </Button>

      {open ? (
        <div
          className={cn(
            "animate-rise absolute right-0 top-[calc(100%+6px)] z-50 w-[300px] overflow-hidden",
            "rounded-xl border border-border bg-surface shadow-[0_12px_32px_-8px_rgb(0_0_0/0.25),0_2px_6px_-2px_rgb(0_0_0/0.08)]",
          )}
        >
          {mode === "list" ? (
            <>
              <p className="px-3 pb-1 pt-2.5 text-[10.5px] font-semibold uppercase tracking-wider text-ink-faint">
                Workspaces
              </p>
              <div
                ref={listRef}
                id={listId}
                role="listbox"
                aria-label="Workspaces"
                onKeyDown={onListKeyDown}
                className="max-h-[300px] overflow-y-auto px-1.5 pb-1.5"
              >
                {auth.workspaces.map((workspace, index) => {
                  const selected = workspace.session_id === auth.workspaceId;
                  const seen = lastUsed(workspace.last_seen_at);
                  return (
                    <button
                      key={workspace.session_id}
                      type="button"
                      role="option"
                      aria-selected={selected}
                      data-item
                      onClick={() => choose(workspace.session_id)}
                      className={cn(
                        "flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-left outline-none transition-colors",
                        "hover:bg-surface-2 focus-visible:bg-surface-2",
                        selected && "bg-accent-soft hover:bg-accent-soft focus-visible:bg-accent-soft",
                      )}
                    >
                      <span
                        className={cn(
                          "flex h-7 w-7 shrink-0 items-center justify-center rounded-md",
                          selected ? "bg-accent text-white" : "bg-surface-2 text-ink-muted",
                        )}
                      >
                        <FolderClosed className="h-3.5 w-3.5" aria-hidden />
                      </span>
                      <span className="min-w-0 flex-1">
                        <span
                          className={cn(
                            "block truncate text-[13px] font-medium",
                            selected ? "text-accent-ink" : "text-ink",
                          )}
                        >
                          {nameOf(workspace, index)}
                        </span>
                        <span className="block truncate text-[11.5px] text-ink-faint">
                          {docsLabel(workspace.document_count)}
                          {seen ? ` · ${seen}` : ""}
                        </span>
                      </span>
                      {selected ? (
                        <Check className="h-4 w-4 shrink-0 text-accent" aria-hidden />
                      ) : null}
                    </button>
                  );
                })}
              </div>
              <div className="border-t border-border p-1.5">
                <button
                  type="button"
                  data-item
                  onClick={openCreate}
                  onKeyDown={onListKeyDown}
                  className="flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-left text-[13px] font-medium text-ink-muted outline-none transition-colors hover:bg-surface-2 hover:text-ink focus-visible:bg-surface-2"
                >
                  <span className="flex h-7 w-7 items-center justify-center rounded-md border border-dashed border-border-strong">
                    <Plus className="h-3.5 w-3.5" aria-hidden />
                  </span>
                  New workspace
                </button>
              </div>
            </>
          ) : (
            <form onSubmit={onCreate} className="p-3.5">
              <div className="mb-3 flex items-start justify-between gap-2">
                <div>
                  <h2 className="text-[13.5px] font-semibold text-ink">New workspace</h2>
                  <p className="mt-0.5 text-[11.5px] leading-snug text-ink-faint">
                    Starts empty. Your other workspaces keep their documents.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => close()}
                  aria-label="Cancel"
                  className="-mr-1 -mt-1 rounded-md p-1 text-ink-faint hover:bg-surface-2 hover:text-ink"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <label className="block">
                <span className="sr-only">Workspace name</span>
                <input
                  ref={inputRef}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g. Tax papers, Scheme circulars"
                  maxLength={255}
                  className="script-auto h-9 w-full rounded-lg border border-border bg-surface px-3 text-[13px] text-ink outline-none transition-shadow placeholder:text-ink-faint focus:border-accent focus:ring-2 focus:ring-accent/15"
                />
              </label>

              {error ? (
                <p role="alert" className="mt-2 text-[12px] text-danger">
                  {error}
                </p>
              ) : null}

              <div className="mt-3 flex justify-end gap-2">
                <Button type="button" variant="ghost" size="sm" onClick={() => close()}>
                  Cancel
                </Button>
                <Button type="submit" size="sm" disabled={creating}>
                  {creating ? <Spinner className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                  Create
                </Button>
              </div>
            </form>
          )}
        </div>
      ) : null}
    </div>
  );
}
