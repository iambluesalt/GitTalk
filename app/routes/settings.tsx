import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { createPortal } from "react-dom";
import {
  RefreshCw,
  Brain,
  Cloud,
  Database,
  Server,
  CircleCheck,
  CircleX,
  CircleDot,
  GitBranch,
  Cpu,
  HardDrive,
  Layers,
  Search,
  Key,
  Timer,
  AlertTriangle,
  Save,
  RotateCcw,
  Eye,
  EyeOff,
  Trash2,
  CheckCircle2,
  XCircle,
  ChevronDown,
  Info,
  X,
  ListOrdered,
  Sparkles,
  Zap,
  SlidersHorizontal,
  Lock,
  FolderGit2,
} from "lucide-react";
import type { Route } from "./+types/settings";
import type { HealthResponse, AppConfig, ConfigUpdate } from "~/lib/types";
import { getHealth, getConfig, updateConfig } from "~/lib/api";
import { cn } from "~/lib/utils";

export function meta({}: Route.MetaArgs) {
  return [{ title: "Settings — GitTalk" }];
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface FormData {
  llm_provider: string;
  llm_route: string;
  google_api_key: string;
  gemini_model: string;
  cloud_api_key: string;
  cloud_model: string;
  ollama_base_url: string;
  ollama_model: string;
  ollama_timeout: number;
  github_token: string;
  max_repo_size_mb: number;
  indexing_workers: number;
  max_search_results: number;
  retrieval_candidates: number;
  min_relevance_score: number;
  max_context_tokens: number;
}

const SECRET_KEYS = ["google_api_key", "cloud_api_key", "github_token"] as const;

const ROUTE_LABELS: Record<string, string> = {
  "gemini,groq": "Gemini, then Groq",
  "groq,gemini": "Groq, then Gemini",
  gemini: "Gemini only",
  groq: "Groq only",
};

/** "Gemini , groq" -> "gemini,groq", matching the backend's normalisation */
function normaliseRoute(route: string): string {
  return route
    .split(",")
    .map((n) => n.trim().toLowerCase())
    .filter(Boolean)
    .join(",");
}

function configToForm(c: AppConfig): FormData {
  return {
    llm_provider: c.llm_provider,
    llm_route: normaliseRoute(c.llm_route || "groq"),
    google_api_key: "",
    gemini_model: c.gemini_model || "",
    cloud_api_key: "",
    cloud_model: c.cloud_model || "",
    ollama_base_url: c.ollama_base_url,
    ollama_model: c.ollama_model,
    ollama_timeout: c.ollama_timeout,
    github_token: "",
    max_repo_size_mb: c.max_repo_size_mb,
    indexing_workers: c.indexing_workers,
    max_search_results: c.max_search_results,
    retrieval_candidates: c.retrieval_candidates,
    min_relevance_score: c.min_relevance_score,
    max_context_tokens: c.max_context_tokens,
  };
}

// ---------------------------------------------------------------------------
// Service health metadata
// ---------------------------------------------------------------------------

const SERVICE_INFO: Record<
  string,
  {
    label: string;
    icon: typeof Server;
    critical: boolean;
    description: string;
    offlineHelp: string;
  }
> = {
  metadata_db: {
    label: "SQLite Database",
    icon: Database,
    critical: true,
    description: "Stores project metadata, conversations, and messages.",
    offlineHelp:
      "The database file may be corrupted or missing. Restart the backend.",
  },
  vector_db: {
    label: "LanceDB Vector Store",
    icon: HardDrive,
    critical: true,
    description: "Stores code embeddings for hybrid search (BM25 + vector).",
    offlineHelp: "Check that the data/lancedb/ directory exists and is writable.",
  },
  cloud_api: {
    label: "Cloud LLM (Gemini / Groq)",
    icon: Cloud,
    critical: false,
    description: "Cloud models that answer questions, in the provider order set below.",
    offlineHelp:
      "Add a Gemini or Groq API key in LLM Configuration below, then save.",
  },
  ollama: {
    label: "Ollama (local LLM)",
    icon: Brain,
    critical: false,
    description: "Local models, used only in Hybrid or Local-only mode.",
    offlineHelp:
      "Only needed for Hybrid or Local only. Run `ollama serve`, then `ollama pull qwen2.5-coder:7b`.",
  },
  embedding: {
    label: "Embedding Model",
    icon: Layers,
    critical: false,
    description: "Converts code chunks into vector embeddings for search.",
    offlineHelp:
      "Default (fastembed) downloads the model on first use; check network or the data/models cache. With EMBEDDING_PROVIDER=ollama, run `ollama pull nomic-embed-text`.",
  },
};

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export default function SettingsPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [backendDown, setBackendDown] = useState(false);

  // Form state
  const [form, setForm] = useState<FormData | null>(null);
  const [original, setOriginal] = useState<FormData | null>(null);
  const [secretsCleared, setSecretsCleared] = useState<Set<string>>(new Set());
  const [showAdvanced, setShowAdvanced] = useState(false);

  // Save state
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<{
    type: "success" | "error";
    message: string;
  } | null>(null);

  // ------ data loading ------
  const load = useCallback(async () => {
    try {
      const h = await getHealth();
      setHealth(h);
      setBackendDown(false);
      try {
        const c = await getConfig();
        setConfig(c);
        const f = configToForm(c);
        setForm(f);
        setOriginal(f);
        setSecretsCleared(new Set());
      } catch {
        setConfig(null);
      }
    } catch {
      setBackendDown(true);
      setHealth(null);
      setConfig(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleRefresh = async () => {
    setRefreshing(true);
    await load();
    setRefreshing(false);
  };

  // ------ form helpers ------
  const set = <K extends keyof FormData>(key: K, value: FormData[K]) => {
    setForm((prev) => (prev ? { ...prev, [key]: value } : null));
    // If user types in a secret field, remove the "clear" flag
    if ((SECRET_KEYS as readonly string[]).includes(key)) {
      setSecretsCleared((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      });
    }
  };

  const clearSecret = (key: string) => {
    setForm((prev) => (prev ? { ...prev, [key]: "" } : null));
    setSecretsCleared((prev) => new Set(prev).add(key));
  };

  // ------ change detection ------
  const hasChanges = useMemo(() => {
    if (!form || !original) return false;
    if (secretsCleared.size > 0) return true;
    return JSON.stringify(form) !== JSON.stringify(original);
  }, [form, original, secretsCleared]);

  // ------ save / discard ------
  const handleDiscard = () => {
    if (original) setForm({ ...original });
    setSecretsCleared(new Set());
  };

  const handleSave = async () => {
    if (!form || !original || !config) return;
    setSaving(true);
    setToast(null);

    // Build partial update: only changed fields
    const payload: Record<string, unknown> = {};
    const orig = original as unknown as Record<string, unknown>;
    for (const [key, value] of Object.entries(form)) {
      if ((SECRET_KEYS as readonly string[]).includes(key)) {
        if (value !== "") payload[key] = value;
      } else if (value !== orig[key]) {
        payload[key] = value;
      }
    }

    // Cleared secrets → send null to remove from .env
    for (const key of secretsCleared) {
      payload[key] = null;
    }

    if (Object.keys(payload).length === 0) {
      setSaving(false);
      return;
    }

    try {
      const updated = await updateConfig(payload as ConfigUpdate);
      setConfig(updated);
      const f = configToForm(updated);
      setForm(f);
      setOriginal(f);
      setSecretsCleared(new Set());
      setToast({ type: "success", message: "Settings saved and applied" });
      // Refresh health since config changes might affect service status
      try {
        const h = await getHealth();
        setHealth(h);
      } catch { /* ignore */ }
    } catch (e: unknown) {
      setToast({
        type: "error",
        message: e instanceof Error ? e.message : "Failed to save settings",
      });
    } finally {
      setSaving(false);
    }
  };

  // Auto-dismiss toast
  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(t);
  }, [toast]);

  // ------ derived ------
  const services = health?.services || {};
  const llmAvailable = services.ollama === true || services.cloud_api === true;
  const canChat =
    llmAvailable &&
    services.metadata_db === true &&
    services.vector_db === true;
  const canIndex =
    services.metadata_db === true &&
    services.vector_db === true &&
    (services.embedding === true || services.embedding === null);

  // LLM section: which rows apply to the chosen mode and provider order
  const usesCloud = form?.llm_provider !== "ollama";
  const usesOllama = form?.llm_provider !== "cloud";
  const routeProviders = form ? form.llm_route.split(",") : [];
  const routeOptions = useMemo(() => {
    const options = Object.entries(ROUTE_LABELS).map(([value, label]) => ({ value, label }));
    const current = form?.llm_route;
    if (current && !(current in ROUTE_LABELS)) options.unshift({ value: current, label: current });
    return options;
  }, [form?.llm_route]);
  const hasKey = (provider: string) => {
    if (!form || !config) return false;
    const [field, configured] =
      provider === "gemini"
        ? (["google_api_key", config.gemini_configured] as const)
        : (["cloud_api_key", config.cloud_api_configured] as const);
    return form[field] !== "" || (configured && !secretsCleared.has(field));
  };
  const cloudKeyReady = routeProviders.some(hasKey);

  // ------ render ------
  return (
    <div className="h-full overflow-y-auto">
      <div
        className={cn("max-w-3xl mx-auto px-6 py-8", hasChanges && "pb-28")}
      >
        {/* Header */}
        <div className="flex items-center justify-between mb-8 animate-fade-in">
          <div>
            <h1 className="font-display font-800 text-2xl text-text-primary">
              Settings
            </h1>
            <p className="text-sm text-text-secondary mt-1">
              Service health, configuration, and diagnostics
            </p>
          </div>
          <button
            onClick={handleRefresh}
            disabled={refreshing}
            className="flex items-center gap-2 px-3 py-2 rounded-lg bg-surface border border-border-default text-text-secondary text-sm hover:bg-hover transition-colors disabled:opacity-50"
          >
            <RefreshCw
              className={cn("w-4 h-4", refreshing && "animate-spin")}
            />
            Refresh
          </button>
        </div>

        {/* Toast */}
        {toast && (
          <div
            className={cn(
              "mb-6 px-4 py-3 rounded-xl border flex items-center gap-3 animate-fade-in",
              toast.type === "success" &&
                "border-green/20 bg-green/5 text-green",
              toast.type === "error" && "border-rose/20 bg-rose/5 text-rose"
            )}
          >
            {toast.type === "success" ? (
              <CheckCircle2 className="w-4 h-4 shrink-0" />
            ) : (
              <XCircle className="w-4 h-4 shrink-0" />
            )}
            <span className="text-sm">{toast.message}</span>
          </div>
        )}

        {/* Backend down banner */}
        {backendDown && (
          <div className="mb-6 p-4 rounded-xl border border-rose/20 bg-rose/5 animate-fade-in">
            <div className="flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-rose shrink-0 mt-0.5" />
              <div>
                <p className="text-sm font-medium text-text-primary">
                  Backend server is not running
                </p>
                <p className="text-xs text-text-secondary mt-1 leading-relaxed">
                  Cannot connect to the GitTalk backend at{" "}
                  <code className="font-mono text-rose/80 bg-rose/5 px-1 rounded">
                    localhost:8000
                  </code>
                  . Start it with:
                </p>
                <pre className="mt-2 text-xs font-mono bg-base border border-border-subtle rounded-lg px-3 py-2 text-text-secondary">
                  cd app/backend && python main.py
                </pre>
              </div>
            </div>
          </div>
        )}

        {/* ============================================================== */}
        {/*  Service Health  (read-only)                                    */}
        {/* ============================================================== */}
        <section className="mb-8 animate-fade-in stagger-1">
          <h2 className="font-display font-700 text-base text-text-primary mb-4 flex items-center gap-2">
            <Server className="w-4 h-4 text-text-muted" />
            Service Health
          </h2>

          <div className="space-y-2">
            {Object.entries(SERVICE_INFO).map(
              ([
                key,
                { label, icon: Icon, critical, description, offlineHelp },
              ]) => {
                const value = services[key];
                const isOnline = value === true;
                const isOffline = value === false;
                const isNA = value === null || value === undefined;

                return (
                  <div
                    key={key}
                    className={cn(
                      "flex items-start gap-3 p-3.5 rounded-xl border transition-colors",
                      isOnline && "border-border-subtle bg-surface",
                      isOffline &&
                        critical &&
                        "border-rose/20 bg-rose/5",
                      isOffline &&
                        !critical &&
                        "border-amber/20 bg-amber/5",
                      isNA && "border-border-subtle bg-surface/50"
                    )}
                  >
                    <div
                      className={cn(
                        "flex items-center justify-center w-8 h-8 rounded-lg shrink-0 mt-0.5",
                        isOnline && "bg-green/10",
                        isOffline && "bg-rose/10",
                        isNA && "bg-elevated"
                      )}
                    >
                      <Icon
                        className={cn(
                          "w-4 h-4",
                          isOnline && "text-green",
                          isOffline && "text-rose",
                          isNA && "text-text-ghost"
                        )}
                      />
                    </div>

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-medium text-text-primary">
                          {label}
                        </span>
                        {critical && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-rose/10 text-rose/70 font-medium">
                            required
                          </span>
                        )}
                        <span className="ml-auto flex items-center gap-1.5">
                          {isOnline && (
                            <>
                              <CircleCheck className="w-3.5 h-3.5 text-green" />
                              <span className="text-xs font-mono text-green">
                                online
                              </span>
                            </>
                          )}
                          {isOffline && (
                            <>
                              <CircleX className="w-3.5 h-3.5 text-rose" />
                              <span className="text-xs font-mono text-rose">
                                offline
                              </span>
                            </>
                          )}
                          {isNA && (
                            <>
                              <CircleDot className="w-3.5 h-3.5 text-text-ghost" />
                              <span className="text-xs font-mono text-text-ghost">
                                n/a
                              </span>
                            </>
                          )}
                        </span>
                      </div>
                      <p className="text-xs text-text-muted mt-0.5">
                        {description}
                      </p>
                      {isOffline && (
                        <div className="mt-2 p-2 rounded-lg bg-base border border-border-subtle">
                          <p className="text-xs text-text-secondary leading-relaxed">
                            <span className="font-medium text-amber">
                              Fix:{" "}
                            </span>
                            {offlineHelp}
                          </p>
                        </div>
                      )}
                    </div>
                  </div>
                );
              }
            )}
          </div>

          {/* Capabilities summary */}
          <div className="mt-4 grid grid-cols-3 gap-3">
            <CapabilityCard
              label="Chat"
              ready={canChat}
              requirement="LLM + DB"
            />
            <CapabilityCard
              label="Clone"
              ready={services.metadata_db === true}
              requirement="Database"
            />
            <CapabilityCard
              label="Index"
              ready={canIndex}
              requirement="DB + Embeddings"
            />
          </div>
        </section>

        {/* ============================================================== */}
        {/*  LLM Configuration  (editable)                                 */}
        {/* ============================================================== */}
        {config && form && (
          <section className="mb-8 animate-fade-in stagger-2">
            <h2 className="font-display font-700 text-base text-text-primary mb-4 flex items-center gap-2">
              <Brain className="w-4 h-4 text-text-muted" />
              LLM Configuration
            </h2>
            <div className="rounded-xl border border-border-subtle bg-surface overflow-hidden divide-y divide-border-subtle">
              {/* Provider mode */}
              <FormRow label="Provider Mode" icon={Cpu} hint="Cloud: your cloud providers answer, in the order below. Hybrid: the same, with local Ollama as the last resort. Local only: everything runs on your machine through Ollama.">
                <div className="relative">
                  <select
                    value={form.llm_provider}
                    onChange={(e) => set("llm_provider", e.target.value)}
                    className={cn(selectCls)}
                  >
                    <option value="cloud">Cloud (Gemini / Groq)</option>
                    <option value="hybrid">Hybrid (cloud, then local Ollama)</option>
                    <option value="ollama">Local only (Ollama)</option>
                  </select>
                  <ChevronDown className="absolute right-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-text-ghost pointer-events-none" />
                </div>
              </FormRow>

              {usesCloud && (
                <>
                  {/* Provider order */}
                  <FormRow label="Provider Order" icon={ListOrdered} hint="The first provider answers. If it fails or hits its rate limit, the next one takes over, and a rate-limited provider is skipped for a minute.">
                    <div className="relative">
                      <select
                        value={form.llm_route}
                        onChange={(e) => set("llm_route", e.target.value)}
                        className={cn(selectCls)}
                      >
                        {routeOptions.map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                      <ChevronDown className="absolute right-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-text-ghost pointer-events-none" />
                    </div>
                  </FormRow>

                  {routeProviders.includes("gemini") && (
                    <>
                      <FormRow label="Gemini API Key" icon={Key} hint="Free key from aistudio.google.com/apikey">
                        <SecretInput
                          value={form.google_api_key}
                          onChange={(v) => set("google_api_key", v)}
                          configured={config.gemini_configured}
                          cleared={secretsCleared.has("google_api_key")}
                          onClear={() => clearSecret("google_api_key")}
                          placeholder="AIza..."
                        />
                      </FormRow>
                      <FormRow label="Gemini Model" icon={Sparkles}>
                        <input
                          type="text"
                          value={form.gemini_model}
                          onChange={(e) => set("gemini_model", e.target.value)}
                          placeholder="gemini-3.5-flash-lite"
                          className={monoCls}
                        />
                      </FormRow>
                    </>
                  )}

                  {routeProviders.includes("groq") && (
                    <>
                      <FormRow label="Groq API Key" icon={Key} hint="Free key from console.groq.com/keys">
                        <SecretInput
                          value={form.cloud_api_key}
                          onChange={(v) => set("cloud_api_key", v)}
                          configured={config.cloud_api_configured}
                          cleared={secretsCleared.has("cloud_api_key")}
                          onClear={() => clearSecret("cloud_api_key")}
                          placeholder="gsk_..."
                        />
                      </FormRow>
                      <FormRow label="Groq Model" icon={Zap}>
                        <input
                          type="text"
                          value={form.cloud_model}
                          onChange={(e) => set("cloud_model", e.target.value)}
                          placeholder="openai/gpt-oss-120b"
                          className={monoCls}
                        />
                      </FormRow>
                    </>
                  )}
                </>
              )}

              {usesOllama && (
                <>
                  <FormRow label="Ollama URL" icon={Server}>
                    <input
                      type="text"
                      value={form.ollama_base_url}
                      onChange={(e) => set("ollama_base_url", e.target.value)}
                      placeholder="http://localhost:11434"
                      className={monoCls}
                    />
                  </FormRow>
                  <FormRow label="Ollama Model" icon={Brain} hint={form.llm_provider === "hybrid" ? "Local model used only when every cloud provider fails." : "Local model that answers every question."}>
                    <input
                      type="text"
                      value={form.ollama_model}
                      onChange={(e) => set("ollama_model", e.target.value)}
                      placeholder="qwen2.5-coder:7b"
                      className={monoCls}
                    />
                  </FormRow>
                  <FormRow label="Ollama Timeout" icon={Timer} hint="Small models: 30s · 7B models: 120s · Large models: 300s">
                    <div className="flex items-center gap-2">
                      <input
                        type="number"
                        value={form.ollama_timeout}
                        onChange={(e) =>
                          set("ollama_timeout", parseInt(e.target.value) || 0)
                        }
                        min={10}
                        max={600}
                        className={cn(inputCls, "w-24 font-mono text-xs")}
                      />
                      <span className="text-xs text-text-ghost">seconds</span>
                    </div>
                  </FormRow>
                </>
              )}
            </div>

            {usesCloud && !cloudKeyReady && (
              <div className="mt-2 flex items-start gap-2 px-3 py-2 rounded-lg border border-amber/20 bg-amber/5">
                <AlertTriangle className="w-3.5 h-3.5 text-amber shrink-0 mt-0.5" />
                <p className="text-xs text-text-secondary">
                  None of the providers in the order above has an API key yet, so
                  {form.llm_provider === "hybrid" ? " every answer will come from Ollama" : " chat won't work"} until you add one.
                </p>
              </div>
            )}
          </section>
        )}

        {/* ============================================================== */}
        {/*  Repositories & Indexing  (editable)                           */}
        {/* ============================================================== */}
        {config && form && (
          <section className="mb-8 animate-fade-in stagger-3">
            <h2 className="font-display font-700 text-base text-text-primary mb-4 flex items-center gap-2">
              <FolderGit2 className="w-4 h-4 text-text-muted" />
              Repositories & Indexing
            </h2>
            <div className="rounded-xl border border-border-subtle bg-surface overflow-hidden divide-y divide-border-subtle">
              <FormRow label="GitHub Token" icon={Key} hint="Only needed for private repositories or to avoid GitHub's anonymous rate limit.">
                <SecretInput
                  value={form.github_token}
                  onChange={(v) => set("github_token", v)}
                  configured={config.github_token_configured}
                  cleared={secretsCleared.has("github_token")}
                  onClear={() => clearSecret("github_token")}
                  placeholder="ghp_... (enables private repos)"
                />
              </FormRow>

              <FormRow label="Max Repo Size" icon={GitBranch} hint="Clones larger than this are refused. Small: 50MB · Typical: 200MB · Large: 1000MB">
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    value={form.max_repo_size_mb}
                    onChange={(e) =>
                      set("max_repo_size_mb", parseInt(e.target.value) || 0)
                    }
                    min={10}
                    max={5000}
                    className={cn(inputCls, "w-24 font-mono text-xs")}
                  />
                  <span className="text-xs text-text-ghost">MB</span>
                </div>
              </FormRow>

              <FormRow label="Indexing Workers" icon={Server} hint="Parallel processes for parsing files while indexing. 1: lightest on CPU · 4: balanced · 8+: fastest">
                <input
                  type="number"
                  value={form.indexing_workers}
                  onChange={(e) =>
                    set("indexing_workers", parseInt(e.target.value) || 0)
                  }
                  min={1}
                  max={32}
                  className={cn(inputCls, "w-20 font-mono text-xs")}
                />
              </FormRow>
            </div>
          </section>
        )}

        {/* ============================================================== */}
        {/*  Search & RAG  (editable)                                      */}
        {/* ============================================================== */}
        {config && form && (
          <section className="mb-8 animate-fade-in stagger-3">
            <h2 className="font-display font-700 text-base text-text-primary mb-4 flex items-center gap-2">
              <Search className="w-4 h-4 text-text-muted" />
              Search & RAG
            </h2>
            <div className="rounded-xl border border-border-subtle bg-surface overflow-hidden divide-y divide-border-subtle">
              {/* Search Results */}
              <FormRow label="Search Results" icon={Search} hint="How many code chunks each search hands the agent, picked from a larger pool of candidates ranked by hybrid (keyword + semantic) search.">
                <div className="flex items-center gap-2">
                  <span className="text-xs text-text-ghost">Top</span>
                  <input
                    type="number"
                    value={form.max_search_results}
                    onChange={(e) =>
                      set("max_search_results", parseInt(e.target.value) || 0)
                    }
                    min={1}
                    max={50}
                    className={cn(inputCls, "w-20 font-mono text-xs")}
                  />
                  <span className="text-xs text-text-ghost">from</span>
                  <input
                    type="number"
                    value={form.retrieval_candidates}
                    onChange={(e) =>
                      set("retrieval_candidates", parseInt(e.target.value) || 0)
                    }
                    min={5}
                    max={200}
                    className={cn(inputCls, "w-20 font-mono text-xs")}
                  />
                  <span className="text-xs text-text-ghost">candidates</span>
                </div>
              </FormRow>

              {/* Min Relevance Score */}
              <FormRow label="Min Relevance" icon={Search} hint="Scores are relative within each search: the best match is 1, the weakest 0. 0 keeps everything; 0.1–0.2 drops the weakest tail.">
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    value={form.min_relevance_score}
                    onChange={(e) =>
                      set("min_relevance_score", parseFloat(e.target.value) || 0)
                    }
                    min={0}
                    max={1}
                    step={0.05}
                    className={cn(inputCls, "w-24 font-mono text-xs")}
                  />
                  <span className="text-xs text-text-ghost">threshold (0–1)</span>
                </div>
              </FormRow>

              {/* Embeddings — read-only */}
              <FormRow label="Embeddings" icon={Layers} hint="Set in .env (EMBEDDING_PROVIDER, FASTEMBED_MODEL, EMBEDDING_DIMENSIONS). Changing the embedding model means re-indexing every project, so it isn't editable here.">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-mono text-xs text-text-secondary truncate">
                    {config.embedding_model}
                  </span>
                  <span className="text-[10px] font-mono text-text-ghost shrink-0">
                    {config.embedding_provider} · {config.embedding_dimensions} dims
                  </span>
                  <Lock className="w-3 h-3 text-text-ghost shrink-0 ml-auto" />
                </div>
              </FormRow>

              {/* Advanced */}
              <button
                type="button"
                onClick={() => setShowAdvanced((v) => !v)}
                aria-expanded={showAdvanced}
                className="w-full flex items-center gap-3 px-4 py-2.5 text-xs text-text-muted hover:text-text-secondary hover:bg-elevated/30 transition-colors"
              >
                <SlidersHorizontal className="w-3.5 h-3.5 text-text-ghost" />
                Advanced
                <ChevronDown
                  className={cn(
                    "w-3 h-3 ml-auto transition-transform",
                    showAdvanced && "rotate-180"
                  )}
                />
              </button>

              {showAdvanced && (
                <FormRow label="Context Window" icon={Layers} hint="Token budget for the system prompt, repository map and chat history; what's left goes to search results. Keep it at or below your model's context window.">
                  <div className="flex items-center gap-2">
                    <input
                      type="number"
                      value={form.max_context_tokens}
                      onChange={(e) =>
                        set("max_context_tokens", parseInt(e.target.value) || 0)
                      }
                      min={1024}
                      max={65536}
                      step={1024}
                      className={cn(inputCls, "w-28 font-mono text-xs")}
                    />
                    <span className="text-xs text-text-ghost">tokens</span>
                  </div>
                </FormRow>
              )}
            </div>
          </section>
        )}

        {/* ============================================================== */}
        {/*  Help                                                           */}
        {/* ============================================================== */}
        <section className="mb-8 animate-fade-in stagger-4">
          <h2 className="font-display font-700 text-base text-text-primary mb-4">
            Quick Start
          </h2>
          <div className="glass-card rounded-xl p-5 space-y-4">
            <p className="text-sm text-text-secondary leading-relaxed">
              Changes are saved to{" "}
              <code className="font-mono text-accent/80 bg-accent/5 px-1.5 py-0.5 rounded">
                .env
              </code>{" "}
              and applied immediately. No restart needed for most settings.
            </p>

            <div className="space-y-3">
              <HelpStep
                step="1"
                title="Add a cloud API key"
                code="Gemini: aistudio.google.com/apikey   ·   Groq: console.groq.com/keys"
                description="Paste it into LLM Configuration above and save. Both have free tiers; adding both gives you a fallback when one hits its rate limit."
              />
              <HelpStep
                step="2"
                title="Clone and index a repository"
                code="Home → paste a GitHub URL → Index"
                description="Embeddings are computed locally with fastembed. The model downloads once, on first use."
              />
              <HelpStep
                step="3"
                title="(Optional) Run models locally"
                code="ollama serve && ollama pull qwen2.5-coder:7b"
                description="Then set Provider Mode to Hybrid (local as a last resort) or Local only."
              />
            </div>
          </div>
        </section>
      </div>

      {/* ================================================================ */}
      {/*  Floating save bar                                                */}
      {/* ================================================================ */}
      {hasChanges && (
        <div className="fixed bottom-0 inset-x-0 z-50 border-t border-border-default bg-surface/95 backdrop-blur-sm animate-fade-in">
          <div className="max-w-3xl mx-auto px-6 py-3 flex items-center justify-between">
            <span className="text-sm text-text-secondary flex items-center gap-2">
              <CircleDot className="w-3.5 h-3.5 text-amber" />
              Unsaved changes
            </span>
            <div className="flex items-center gap-2">
              <button
                onClick={handleDiscard}
                disabled={saving}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border-default text-text-secondary text-sm hover:bg-hover transition-colors disabled:opacity-50"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Discard
              </button>
              <button
                onClick={handleSave}
                disabled={saving}
                className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent/90 transition-colors disabled:opacity-50"
              >
                {saving ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Save className="w-3.5 h-3.5" />
                )}
                {saving ? "Saving..." : "Save Changes"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Shared styles
// ---------------------------------------------------------------------------

const inputCls =
  "bg-base border border-border-subtle rounded-lg px-3 py-1.5 text-sm text-text-primary focus:border-accent focus:outline-none focus:ring-1 focus:ring-accent/30 transition-colors";

const monoCls = cn(inputCls, "w-full font-mono text-xs");

const selectCls = cn(
  inputCls,
  "w-full appearance-none cursor-pointer pr-8 font-mono text-xs"
);

// ---------------------------------------------------------------------------
// Sub-components
// ---------------------------------------------------------------------------

function FormRow({
  label,
  icon: Icon,
  children,
  hint,
}: {
  label: string;
  icon: typeof Server;
  children: React.ReactNode;
  hint?: string;
}) {
  // Rows sit in a `divide-y` container, which draws the separators
  return (
    <div className="flex items-center gap-3 px-4 py-3">
      <Icon className="w-3.5 h-3.5 text-text-ghost shrink-0" />
      <span className="text-xs text-text-muted w-32 shrink-0 flex items-center gap-1.5">
        {label}
        {hint && <InfoTip text={hint} />}
      </span>
      <div className="flex-1 min-w-0">{children}</div>
    </div>
  );
}

function InfoTip({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState({ top: 0, left: 0, above: false });
  const btnRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);

  // Close on click outside
  useEffect(() => {
    if (!open) return;
    const handler = (e: MouseEvent) => {
      if (
        btnRef.current?.contains(e.target as Node) ||
        popRef.current?.contains(e.target as Node)
      )
        return;
      setOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  // Reposition on scroll/resize so popover tracks the icon
  useEffect(() => {
    if (!open || !btnRef.current) return;
    const reposition = () => {
      if (!btnRef.current) return;
      const rect = btnRef.current.getBoundingClientRect();
      const above = window.innerHeight - rect.bottom < 120;
      setPos({
        left: rect.left,
        top: above ? rect.top - 10 : rect.bottom + 10,
        above,
      });
    };
    const scroller = btnRef.current.closest(".overflow-y-auto") || window;
    scroller.addEventListener("scroll", reposition, { passive: true });
    window.addEventListener("resize", reposition, { passive: true });
    return () => {
      scroller.removeEventListener("scroll", reposition);
      window.removeEventListener("resize", reposition);
    };
  }, [open]);

  const handleToggle = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!open && btnRef.current) {
      const rect = btnRef.current.getBoundingClientRect();
      const above = window.innerHeight - rect.bottom < 120;
      setPos({
        left: rect.left,
        top: above ? rect.top - 10 : rect.bottom + 10,
        above,
      });
    }
    setOpen((v) => !v);
  };

  // Split on " — " to separate range values from description
  const sep = text.indexOf(" — ");
  const ranges = sep !== -1 ? text.slice(0, sep) : text;
  const description = sep !== -1 ? text.slice(sep + 3) : null;

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        onClick={handleToggle}
        className={cn(
          "rounded-full transition-colors inline-flex",
          open
            ? "text-accent"
            : "text-text-ghost/40 hover:text-accent/70"
        )}
      >
        <Info className="w-3 h-3" />
      </button>
      {open &&
        createPortal(
          <div
            ref={popRef}
            style={{
              position: "fixed",
              top: pos.above ? undefined : pos.top,
              bottom: pos.above
                ? window.innerHeight - pos.top
                : undefined,
              left: pos.left,
            }}
            className="z-[9999] w-64 max-w-[calc(100vw-2rem)] rounded-xl border border-border-default bg-elevated shadow-xl animate-fade-in"
          >
            {/* Arrow */}
            <div
              className={cn(
                "absolute left-3 w-3 h-3 rotate-45 border-border-default bg-elevated",
                pos.above
                  ? "-bottom-1.5 border-r border-b"
                  : "-top-1.5 border-l border-t"
              )}
            />
            <div className="relative p-3 space-y-2">
              <div className="flex items-start justify-between gap-2">
                <p className="text-[11px] font-medium text-text-primary leading-snug">
                  {ranges}
                </p>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  className="text-text-ghost hover:text-text-secondary transition-colors shrink-0 mt-px"
                >
                  <X className="w-3 h-3" />
                </button>
              </div>
              {description && (
                <p className="text-[10px] text-text-muted leading-relaxed">
                  {description}
                </p>
              )}
            </div>
          </div>,
          document.body
        )}
    </>
  );
}

function SecretInput({
  value,
  onChange,
  configured,
  cleared,
  onClear,
  placeholder,
}: {
  value: string;
  onChange: (v: string) => void;
  configured: boolean;
  cleared: boolean;
  onClear: () => void;
  placeholder: string;
}) {
  const [visible, setVisible] = useState(false);

  return (
    <div className="flex items-center gap-2">
      <div className="relative flex-1">
        <input
          type={visible ? "text" : "password"}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={
            cleared
              ? "Will be cleared on save"
              : configured
                ? "Configured — enter new value to replace"
                : placeholder
          }
          className={cn(
            monoCls,
            "pr-8",
            cleared && "border-rose/30 bg-rose/5 placeholder:text-rose/50"
          )}
        />
        {value && (
          <button
            type="button"
            onClick={() => setVisible(!visible)}
            className="absolute right-2 top-1/2 -translate-y-1/2 text-text-ghost hover:text-text-secondary transition-colors"
          >
            {visible ? (
              <EyeOff className="w-3.5 h-3.5" />
            ) : (
              <Eye className="w-3.5 h-3.5" />
            )}
          </button>
        )}
      </div>
      {configured && !cleared && (
        <button
          type="button"
          onClick={onClear}
          className="flex items-center gap-1 px-2 py-1 rounded-md text-xs text-rose/70 hover:text-rose hover:bg-rose/5 transition-colors whitespace-nowrap"
        >
          <Trash2 className="w-3 h-3" />
          Clear
        </button>
      )}
      {configured && !cleared && !value && (
        <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-green/10 text-green/70 font-medium whitespace-nowrap">
          set
        </span>
      )}
    </div>
  );
}

function CapabilityCard({
  label,
  ready,
  requirement,
}: {
  label: string;
  ready: boolean;
  requirement: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-col items-center gap-1.5 p-3 rounded-xl border",
        ready ? "border-green/15 bg-green/5" : "border-rose/15 bg-rose/5"
      )}
    >
      {ready ? (
        <CircleCheck className="w-5 h-5 text-green" />
      ) : (
        <CircleX className="w-5 h-5 text-rose/60" />
      )}
      <span className="text-sm font-medium text-text-primary">{label}</span>
      <span className="text-[10px] text-text-muted">
        {ready ? "Ready" : `Needs: ${requirement}`}
      </span>
    </div>
  );
}

function HelpStep({
  step,
  title,
  code,
  description,
}: {
  step: string;
  title: string;
  code: string;
  description: string;
}) {
  return (
    <div className="flex gap-3">
      <span className="flex items-center justify-center w-6 h-6 rounded-full bg-accent/10 text-accent text-xs font-mono font-700 shrink-0 mt-0.5">
        {step}
      </span>
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-text-primary">{title}</p>
        <p className="text-xs text-text-muted mt-0.5">{description}</p>
        <pre className="mt-1.5 text-xs font-mono bg-base border border-border-subtle rounded-lg px-3 py-2 text-accent/80 overflow-x-auto whitespace-pre-wrap">
          {code}
        </pre>
      </div>
    </div>
  );
}
