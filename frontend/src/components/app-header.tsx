"use client";

import { Languages, LogOut, Moon, Sun } from "lucide-react";
import { Button } from "@/components/ui/primitives";
import { WorkspaceSwitcher } from "@/components/workspace-switcher";
import { useAuth } from "@/lib/auth";
import { setTheme, useTheme } from "@/lib/theme";

function ThemeToggle() {
  const theme = useTheme();
  const isDark = theme === "dark";

  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={() => setTheme(isDark ? "light" : "dark")}
      title={isDark ? "Switch to light theme" : "Switch to dark theme"}
      aria-label="Toggle colour theme"
    >
      {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </Button>
  );
}

export function AppHeader({ onWorkspaceChange }: { onWorkspaceChange: () => void }) {
  const auth = useAuth();
  const who = auth.user?.display_name || auth.user?.email || "";

  return (
    <header className="flex items-center gap-3 border-b border-border bg-surface/80 px-4 py-3 backdrop-blur">
      <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-white">
        <Languages className="h-4 w-4" aria-hidden />
      </div>

      <div className="min-w-0">
        <h1 className="text-[15px] font-semibold leading-tight text-ink">PolyDoc</h1>
        <p className="text-[11px] leading-tight text-ink-faint">
          Hindi · English · Hinglish document assistant
        </p>
      </div>

      <div className="ml-auto flex items-center gap-1">
        <WorkspaceSwitcher onChange={onWorkspaceChange} />
        <span
          className="hidden max-w-[180px] truncate px-1 text-[12px] text-ink-muted md:inline"
          title={auth.user?.email}
        >
          {who}
        </span>
        <ThemeToggle />
        <Button
          variant="ghost"
          size="icon"
          onClick={() => {
            onWorkspaceChange();
            void auth.logout();
          }}
          title="Log out"
          aria-label="Log out"
        >
          <LogOut className="h-4 w-4" />
        </Button>
      </div>
    </header>
  );
}
