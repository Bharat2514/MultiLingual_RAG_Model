"use client";

import * as React from "react";
import { api, UNAUTHORIZED_EVENT } from "./api";
import type { MeResponse, User, Workspace } from "./types";

/**
 * Who is logged in, and which of their workspaces is open.
 *
 * The login itself lives in an httpOnly cookie the browser sends with every
 * API call; this context only mirrors what `/auth/me` says about it. The
 * workspace id sent as `X-Session-ID` is a *choice* among the user's own
 * workspaces — the server rejects one that belongs to anybody else.
 */

type Status = "loading" | "authenticated" | "anonymous";

interface AuthState {
  status: Status;
  user: User | null;
  workspaces: Workspace[];
  /** The open workspace; "" until known, which keeps data hooks idle. */
  workspaceId: string;
  login(email: string, password: string): Promise<void>;
  signup(email: string, password: string, displayName?: string): Promise<void>;
  logout(): Promise<void>;
  selectWorkspace(id: string): void;
  createWorkspace(label?: string): Promise<void>;
  refresh(): Promise<void>;
}

const AuthContext = React.createContext<AuthState | null>(null);

/** The pre-accounts browser key (see the old `session.ts`). */
const LEGACY_KEY = "polydoc.session_id";
const workspaceKey = (userId: string) => `polydoc.workspace.${userId}`;

function pickWorkspace(me: MeResponse, preferred?: string): string {
  const ids = new Set(me.workspaces.map((w) => w.session_id));
  if (preferred && ids.has(preferred)) return preferred;
  const stored = window.localStorage.getItem(workspaceKey(me.user.user_id));
  if (stored && ids.has(stored)) return stored;
  return me.workspaces[0]?.session_id ?? "";
}

/**
 * Documents uploaded before accounts existed sit in an unowned workspace keyed
 * by this browser. The first account to use that key adopts it, so they are
 * not lost on sign-up. Best effort: an unknown key, or one another account
 * already owns, gets a 404 and is simply dropped.
 */
async function adoptLegacyWorkspace(): Promise<string | undefined> {
  const legacy = window.localStorage.getItem(LEGACY_KEY);
  if (!legacy) return undefined;
  window.localStorage.removeItem(LEGACY_KEY);
  try {
    const claimed = await api.claimWorkspace(legacy);
    return claimed.document_count > 0 ? claimed.session_id : undefined;
  } catch {
    return undefined;
  }
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [status, setStatus] = React.useState<Status>("loading");
  const [me, setMe] = React.useState<MeResponse | null>(null);
  const [workspaceId, setWorkspaceId] = React.useState("");

  const apply = React.useCallback((next: MeResponse, preferred?: string) => {
    const id = pickWorkspace(next, preferred);
    setMe(next);
    setWorkspaceId(id);
    setStatus("authenticated");
    if (id) window.localStorage.setItem(workspaceKey(next.user.user_id), id);
  }, []);

  // Read through a ref so `refresh` keeps one identity and callers can list it
  // as an effect dependency without re-running on every workspace change.
  const workspaceRef = React.useRef(workspaceId);
  React.useEffect(() => {
    workspaceRef.current = workspaceId;
  }, [workspaceId]);

  const refresh = React.useCallback(async () => {
    apply(await api.me(), workspaceRef.current);
  }, [apply]);

  const signOutLocally = React.useCallback(() => {
    setMe(null);
    setWorkspaceId("");
    setStatus("anonymous");
  }, []);

  // Resolve the login once on load.
  React.useEffect(() => {
    const controller = new AbortController();
    api
      .me(controller.signal)
      .then((next) => apply(next))
      .catch((cause) => {
        if ((cause as Error)?.name !== "AbortError") signOutLocally();
      });
    return () => controller.abort();
  }, [apply, signOutLocally]);

  // Any request that finds the login gone (expired, logged out in another tab)
  // sends the user back to the login page.
  React.useEffect(() => {
    window.addEventListener(UNAUTHORIZED_EVENT, signOutLocally);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, signOutLocally);
  }, [signOutLocally]);

  const afterLogin = React.useCallback(
    async (initial: MeResponse) => {
      const adopted = await adoptLegacyWorkspace();
      apply(adopted ? await api.me() : initial, adopted);
    },
    [apply],
  );

  const value = React.useMemo<AuthState>(
    () => ({
      status,
      user: me?.user ?? null,
      workspaces: me?.workspaces ?? [],
      workspaceId,

      async login(email, password) {
        await afterLogin(await api.login(email, password));
      },

      async signup(email, password, displayName) {
        await afterLogin(await api.signup(email, password, displayName));
      },

      async logout() {
        try {
          await api.logout();
        } finally {
          signOutLocally();
        }
      },

      selectWorkspace(id) {
        if (!me) return;
        setWorkspaceId(id);
        window.localStorage.setItem(workspaceKey(me.user.user_id), id);
      },

      async createWorkspace(label) {
        const created = await api.createWorkspace(label);
        apply(await api.me(), created.session_id);
      },

      refresh,
    }),
    [status, me, workspaceId, afterLogin, apply, signOutLocally, refresh],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const context = React.useContext(AuthContext);
  if (!context) throw new Error("useAuth must be used inside <AuthProvider>");
  return context;
}
