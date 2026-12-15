"use client";

import * as React from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Languages } from "lucide-react";
import { Button, Card, Spinner } from "@/components/ui/primitives";
import { PolyDocError } from "@/lib/api";
import { useAuth } from "@/lib/auth";

const inputClass =
  "h-10 w-full rounded-lg border border-border bg-surface px-3 text-sm text-ink outline-none focus:border-accent";

const MIN_PASSWORD = 8;

/** The validation envelope nests pydantic's messages; show the first one. */
function messageFor(cause: unknown): string {
  if (!(cause instanceof PolyDocError)) return "Something went wrong. Please try again.";
  const errors = cause.details?.errors as { msg?: string }[] | undefined;
  const first = errors?.[0]?.msg?.replace(/^Value error, /, "");
  return first ?? cause.message;
}

export function AuthForm({ mode }: { mode: "login" | "signup" }) {
  const auth = useAuth();
  const router = useRouter();
  const [email, setEmail] = React.useState("");
  const [password, setPassword] = React.useState("");
  const [name, setName] = React.useState("");
  const [error, setError] = React.useState<string | null>(null);
  const [busy, setBusy] = React.useState(false);

  // Already logged in (or just became so): go to the app.
  React.useEffect(() => {
    if (auth.status === "authenticated") router.replace("/");
  }, [auth.status, router]);

  const isSignup = mode === "signup";

  async function onSubmit(event: React.FormEvent) {
    event.preventDefault();
    setError(null);
    if (isSignup && password.length < MIN_PASSWORD) {
      setError(`Password must be at least ${MIN_PASSWORD} characters.`);
      return;
    }
    setBusy(true);
    try {
      if (isSignup) await auth.signup(email, password, name);
      else await auth.login(email, password);
    } catch (cause) {
      setError(messageFor(cause));
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="flex min-h-dvh items-center justify-center bg-canvas px-4">
      <Card className="w-full max-w-sm p-6">
        <div className="mb-5 flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-accent text-white">
            <Languages className="h-4 w-4" aria-hidden />
          </div>
          <div>
            <h1 className="text-[16px] font-semibold text-ink">
              {isSignup ? "Create your PolyDoc account" : "Log in to PolyDoc"}
            </h1>
            <p className="text-[12px] text-ink-faint">
              Your documents stay private to your account.
            </p>
          </div>
        </div>

        <form onSubmit={onSubmit} className="space-y-3" noValidate>
          {isSignup ? (
            <label className="block space-y-1">
              <span className="text-[12.5px] font-medium text-ink-muted">Name (optional)</span>
              <input
                className={inputClass}
                value={name}
                onChange={(e) => setName(e.target.value)}
                autoComplete="name"
                maxLength={255}
              />
            </label>
          ) : null}

          <label className="block space-y-1">
            <span className="text-[12.5px] font-medium text-ink-muted">Email</span>
            <input
              className={inputClass}
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              autoComplete="email"
              required
              autoFocus
            />
          </label>

          <label className="block space-y-1">
            <span className="text-[12.5px] font-medium text-ink-muted">Password</span>
            <input
              className={inputClass}
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete={isSignup ? "new-password" : "current-password"}
              required
              minLength={isSignup ? MIN_PASSWORD : undefined}
            />
            {isSignup ? (
              <span className="text-[11.5px] text-ink-faint">
                At least {MIN_PASSWORD} characters.
              </span>
            ) : null}
          </label>

          {error ? (
            <p role="alert" className="rounded-lg bg-danger-soft px-3 py-2 text-[12.5px] text-danger">
              {error}
            </p>
          ) : null}

          <Button type="submit" className="w-full" disabled={busy || !email || !password}>
            {busy ? <Spinner className="h-4 w-4" /> : null}
            {isSignup ? "Create account" : "Log in"}
          </Button>
        </form>

        <p className="mt-4 text-center text-[12.5px] text-ink-muted">
          {isSignup ? "Already have an account? " : "New to PolyDoc? "}
          <Link
            href={isSignup ? "/login" : "/signup"}
            className="font-medium text-accent hover:underline"
          >
            {isSignup ? "Log in" : "Create an account"}
          </Link>
        </p>
      </Card>
    </main>
  );
}
