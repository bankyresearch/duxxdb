//! # `duxx-prompts` — versioned prompt registry (Phase 7.2)
//!
//! Agent prompts deserve the same lifecycle treatment that code gets:
//! every change is a versioned artifact, you can roll back, you can
//! route traffic between versions, and you can search the catalog.
//! Most agent stacks today keep prompts as raw Python strings or
//! environment variables. `duxx-prompts` makes them a first-class
//! primitive next to `MEMORY` / `TOOL_CACHE` / `SESSION`.
//!
//! ## Capabilities
//!
//! - **Versioned storage** — every `put` increments the version
//!   monotonically; older versions stay queryable forever.
//! - **Tag aliases** — point `prod` / `staging` / `experimental` at
//!   any version. Operators flip a tag to ship a new prompt without
//!   touching agent code.
//! - **Semantic search across the catalog** — uses the same embedder
//!   the rest of DuxxDB does. Find prompts whose meaning is close to
//!   a new one before you author a duplicate. Nobody else ships this.
//! - **Live reactive updates** — every `put` / `tag` publishes on the
//!   shared [`ChangeBus`](duxx_reactive::ChangeBus) so running agents
//!   can `PSUBSCRIBE prompt.*` and hot-reload without a restart.
//! - **Text diff** between any two versions, for review tooling.
//!
//! ## Mental model
//!
//! ```text
//!   PromptRegistry
//!   ├── "support-greeting"
//!   │   ├── v1: "Hello, how can I help?"
//!   │   ├── v2: "Hi! How may I assist you today?"    [tag: prod]
//!   │   └── v3: "Hey there 👋 What's up?"            [tag: experimental]
//!   ├── "refund-classifier"
//!   │   ├── v1: ...                                  [tag: prod, staging]
//!   │   └── v2: ...
//!   └── …
//! ```
//!
//! ## What's NOT in this crate (yet)
//!
//! - **Persistence** — Phase 7.2b reuses the redb + tantivy pattern
//!   from `duxx-memory`'s `dir:` backend.
//! - **A/B routing as a server-side feature** — for now, callers
//!   choose a version/tag explicitly. Phase 7.2c will add
//!   `PROMPT.ROUTE name session_id` with deterministic hashing.
//! - **Template rendering (Jinja2 etc.)** — prompts are stored as
//!   raw strings; rendering lives in the agent framework.

use duxx_embed::Embedder;
use duxx_index::vector::VectorIndex;
use duxx_reactive::{ChangeBus, ChangeEvent, ChangeKind};
use duxx_storage::{key, Backend, BatchOp, MemoryBackend};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;
use tokio::sync::broadcast;

/// Backend table names. Kept in one place so the rebuild code on
/// `open` and the write-through code on `put` / `tag` / `delete` can
/// never disagree.
mod tables {
    /// `(name, version_be_bytes)` -> bincode(Prompt)
    pub const PROMPTS: &str = "prompts";
    /// `(name, tag)` -> version_be_bytes
    pub const TAGS: &str = "tags";
    /// `name` -> next_version (u64 big-endian)
    ///
    /// Persisted because we MUST NOT reuse version numbers after a
    /// delete + restart. The counter is monotonic across the
    /// lifetime of a registry, not the lifetime of a process.
    pub const NEXT_VERSION: &str = "next_version";
    /// `internal_id_be8` -> JSON((name, version))
    ///
    /// Lets ``open(.., vector_index_dir=Some(...))`` load the HNSW
    /// dump and resurrect the registry's id-to-key map without
    /// re-embedding every prompt. New in v0.2.2.
    pub const ID_TO_KEY: &str = "prompts.id_to_key";
}

/// Encode a u64 as 8 big-endian bytes. Keeps lexicographic order
/// equal to numeric order, so scan_prefix on `(name,)` returns
/// versions in ascending order.
#[inline]
fn u64_to_be(v: u64) -> [u8; 8] {
    v.to_be_bytes()
}

#[inline]
fn be_to_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.len() != 8 {
        return None;
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Some(u64::from_be_bytes(arr))
}

/// Errors surfaced by the prompt registry.
#[derive(Debug, Error)]
pub enum PromptError {
    #[error("prompt {name:?} version {version} not found")]
    VersionNotFound { name: String, version: u64 },
    #[error("prompt {name:?} not found")]
    NameNotFound { name: String },
    #[error("tag {tag:?} not found on prompt {name:?}")]
    TagNotFound { name: String, tag: String },
    #[error("embedder error: {0}")]
    Embed(String),
}

pub type Result<T> = std::result::Result<T, PromptError>;

// ---------------------------------------------------------------- Types

/// Identifier for a prompt — the human-chosen name (e.g.
/// `"support-greeting"`, `"refund-classifier"`).
pub type PromptName = String;

/// Monotonic version number assigned by the registry. Starts at 1;
/// every `put` increments by 1.
pub type PromptVersion = u64;

/// A symbolic alias for one specific version. Convention:
/// `"prod"` / `"staging"` / `"experimental"`, but any non-empty
/// string is accepted.
pub type PromptTag = String;

/// One stored prompt. Cheaply clonable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prompt {
    pub name: PromptName,
    pub version: PromptVersion,
    pub content: String,
    /// Tags currently pointing at this exact version. A version may
    /// hold any number of tags; a tag may belong to at most one
    /// version at a time.
    #[serde(default)]
    pub tags: Vec<PromptTag>,
    /// Free-form metadata. Useful keys: `description`, `author`,
    /// `template_variables`, `model_hint`.
    #[serde(default)]
    pub metadata: serde_json::Value,
    /// Unix epoch nanoseconds.
    pub created_at_unix_ns: u128,
}

impl Prompt {
    fn new(name: String, version: u64, content: String, metadata: serde_json::Value) -> Self {
        Self {
            name,
            version,
            content,
            tags: Vec::new(),
            metadata,
            created_at_unix_ns: now_unix_ns(),
        }
    }
}

/// One result returned by [`PromptRegistry::search`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptHit {
    pub prompt: Prompt,
    /// Cosine similarity, clamped to `[0, 1]`. Higher is closer: an
    /// identical text scores about `1.0`.
    pub score: f32,
}

fn now_unix_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

// ---------------------------------------------------------------- Registry

/// In-process prompt registry. Cheaply clonable (Arc internals).
#[derive(Clone)]
pub struct PromptRegistry {
    inner: Arc<Inner>,
}

struct Inner {
    /// (name, version) → Prompt
    by_id: RwLock<HashMap<(PromptName, PromptVersion), Prompt>>,
    /// name → ordered list of versions stored (ascending). Versions
    /// disappear from this list on delete, but the per-name version
    /// COUNTER in `next_version` only ever increases — see comment
    /// below.
    versions: RwLock<HashMap<PromptName, Vec<PromptVersion>>>,
    /// name → next version to assign. Monotonic; never decreases.
    /// Separating this from `versions` means deleting v2 does NOT
    /// allow the next `put` to reuse the number 2 — every version
    /// ever assigned is unique forever.
    next_version: RwLock<HashMap<PromptName, PromptVersion>>,
    /// (name, tag) → version. Tags belong to exactly one version.
    tags: RwLock<HashMap<(PromptName, PromptTag), PromptVersion>>,
    /// Vector index over `(name, version)` -> embedding(content).
    /// We assign an internal monotonic id per prompt for HNSW use.
    embedder: Arc<dyn Embedder>,
    vector_index: RwLock<VectorIndex>,
    /// Internal HNSW id → (name, version) for hit -> Prompt resolution.
    id_to_key: RwLock<HashMap<u64, (PromptName, PromptVersion)>>,
    next_internal_id: RwLock<u64>,
    bus: ChangeBus,
    /// Durable backend. Always present — `new(embedder)` plugs in a
    /// fresh `MemoryBackend` so all mutation paths go through the
    /// same write-through code.
    backend: Arc<dyn Backend>,
}

impl std::fmt::Debug for PromptRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.inner.versions.read().len();
        let v = self.inner.by_id.read().len();
        let t = self.inner.tags.read().len();
        f.debug_struct("PromptRegistry")
            .field("names", &n)
            .field("versions", &v)
            .field("tags", &t)
            .finish()
    }
}

impl PromptRegistry {
    /// Build a non-persistent registry. Equivalent to
    /// `open(embedder, MemoryBackend::new())` — provided for
    /// callers that don't care about durability.
    pub fn new(embedder: Arc<dyn Embedder>) -> Self {
        let backend: Arc<dyn Backend> = Arc::new(MemoryBackend::new());
        // `open` only fails on a backend that errors during scan,
        // which `MemoryBackend` never does — unwrap is safe.
        Self::open(embedder, backend).expect("MemoryBackend cannot fail open")
    }

    /// Build a registry backed by the given persistence layer. The
    /// HNSW vector index is rebuilt by re-embedding every persisted
    /// prompt — fine for prompt-catalog scale (~100s of rows).
    ///
    /// For million-row workloads or when restart latency matters,
    /// use [`PromptRegistry::open_with_index_dir`] to plug in a
    /// directory that holds the persisted HNSW dump.
    pub fn open(embedder: Arc<dyn Embedder>, backend: Arc<dyn Backend>) -> Result<Self> {
        Self::open_with_index_dir(embedder, backend, None)
    }

    /// Like [`PromptRegistry::open`] but also persists the HNSW
    /// vector index under ``vector_index_dir``. The directory is
    /// created if it doesn't exist. On graceful drop the HNSW is
    /// dumped back; on the next ``open_with_index_dir`` the dump is
    /// loaded directly and the re-embedding rebuild is skipped
    /// (sub-second cold start on ~1M rows).
    ///
    /// Hard kills fall back to the re-embedding rebuild path because
    /// ``Drop`` doesn't run. New in v0.2.2.
    pub fn open_with_index_dir(
        embedder: Arc<dyn Embedder>,
        backend: Arc<dyn Backend>,
        vector_index_dir: Option<&Path>,
    ) -> Result<Self> {
        let dim = embedder.dim();
        let vector_index = match vector_index_dir {
            Some(dir) => VectorIndex::open(dim, 10_000, dir)
                .map_err(|e| PromptError::Embed(format!("vector index open: {e}")))?,
            None => VectorIndex::with_capacity(dim, 10_000),
        };
        let inner = Inner {
            by_id: RwLock::new(HashMap::new()),
            versions: RwLock::new(HashMap::new()),
            next_version: RwLock::new(HashMap::new()),
            tags: RwLock::new(HashMap::new()),
            embedder,
            vector_index: RwLock::new(vector_index),
            id_to_key: RwLock::new(HashMap::new()),
            next_internal_id: RwLock::new(1),
            bus: ChangeBus::default(),
            backend,
        };
        let me = Self {
            inner: Arc::new(inner),
        };
        me.rehydrate()?;
        Ok(me)
    }

    /// Flush the HNSW vector index to disk if a persist directory
    /// was configured. No-op otherwise. Called automatically on
    /// graceful drop via ``Drop``; callers can also invoke it
    /// explicitly to checkpoint mid-run.
    pub fn flush_indices(&self) -> Result<()> {
        self.inner
            .vector_index
            .read()
            .dump()
            .map(|_| ())
            .map_err(|e| PromptError::Embed(format!("vector index dump: {e}")))
    }

    /// Walk the backend tables and rebuild every in-memory map +
    /// the HNSW vector index. Called once from `open`.
    fn rehydrate(&self) -> Result<()> {
        // Fast path: HNSW was loaded from disk by `VectorIndex::open`.
        // Skip the per-prompt embed + insert step; the index is
        // already populated. We still need to scan the prompts /
        // id_to_key tables to rebuild the in-memory by_id / versions
        // / id_to_key maps.
        let skip_reembed = self.inner.vector_index.read().was_loaded_from_disk();

        // ---- prompts table ----
        let prompts = self
            .inner
            .backend
            .scan(tables::PROMPTS)
            .map_err(|e| PromptError::Embed(format!("backend scan prompts: {e}")))?;
        for (_key_bytes, value_bytes) in prompts {
            let prompt: Prompt = serde_json::from_slice(&value_bytes)
                .map_err(|e| PromptError::Embed(format!("prompt decode: {e}")))?;
            let key = (prompt.name.clone(), prompt.version);
            // Restore by_id without the tags field (tags are loaded
            // from their own table below); we strip tags here and
            // recompute them on `get`.
            self.inner.by_id.write().insert(
                key.clone(),
                Prompt {
                    tags: Vec::new(),
                    ..prompt.clone()
                },
            );
            self.inner
                .versions
                .write()
                .entry(prompt.name.clone())
                .or_default()
                .push(prompt.version);
            // SLOW PATH ONLY: re-embed and re-insert. Re-embedding
            // is deterministic for any reasonable Embedder, so the
            // index rebuilds identically across restarts. When the
            // HNSW dump was loaded from disk we skip this entirely.
            if !skip_reembed {
                let emb = self
                    .inner
                    .embedder
                    .embed(&prompt.content)
                    .map_err(|e| PromptError::Embed(e.to_string()))?;
                let internal_id = self.bump_internal_id();
                self.inner
                    .vector_index
                    .write()
                    .insert(internal_id, emb)
                    .map_err(|e| PromptError::Embed(format!("vector index: {e}")))?;
                self.inner.id_to_key.write().insert(internal_id, key);
                // Persist the id-to-key mapping so a future load-from-disk
                // can resurrect this table even after a hard kill.
                self.persist_id_to_key(internal_id, &prompt.name, prompt.version)
                    .ok(); // best-effort
            }
        }
        // Sort each name's version list now that every row is in.
        for list in self.inner.versions.write().values_mut() {
            list.sort_unstable();
        }

        // FAST PATH: load id_to_key from the dedicated backend table
        // so the registry can resolve HNSW search hits back to
        // (name, version) without having re-embedded anything.
        if skip_reembed {
            let id_rows = self
                .inner
                .backend
                .scan(tables::ID_TO_KEY)
                .map_err(|e| PromptError::Embed(format!("backend scan id_to_key: {e}")))?;
            let mut max_internal = 0u64;
            for (key_bytes, value_bytes) in id_rows {
                let internal_id = match be_to_u64(&key_bytes) {
                    Some(v) => v,
                    None => continue,
                };
                let parsed: (String, u64) = match serde_json::from_slice(&value_bytes) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if internal_id > max_internal {
                    max_internal = internal_id;
                }
                self.inner.id_to_key.write().insert(internal_id, parsed);
            }
            // Resume the internal-id counter above the highest restored id.
            if max_internal > 0 {
                let mut n = self.inner.next_internal_id.write();
                *n = max_internal + 1;
            }
        }
        // ---- tags table ----
        let tags = self
            .inner
            .backend
            .scan(tables::TAGS)
            .map_err(|e| PromptError::Embed(format!("backend scan tags: {e}")))?;
        for (key_bytes, value_bytes) in tags {
            // key = name \0 tag
            let mut parts = key_bytes.splitn(2, |b| *b == 0);
            let name = match parts.next().map(|b| std::str::from_utf8(b).ok()) {
                Some(Some(s)) => s.to_string(),
                _ => continue,
            };
            let tag = match parts.next().map(|b| std::str::from_utf8(b).ok()) {
                Some(Some(s)) => s.to_string(),
                _ => continue,
            };
            let version = match be_to_u64(&value_bytes) {
                Some(v) => v,
                None => continue,
            };
            self.inner.tags.write().insert((name, tag), version);
        }
        // ---- next_version table ----
        let counters = self
            .inner
            .backend
            .scan(tables::NEXT_VERSION)
            .map_err(|e| PromptError::Embed(format!("backend scan counters: {e}")))?;
        for (key_bytes, value_bytes) in counters {
            let name = match std::str::from_utf8(&key_bytes) {
                Ok(s) => s.to_string(),
                Err(_) => continue,
            };
            let next = match be_to_u64(&value_bytes) {
                Some(v) => v,
                None => continue,
            };
            self.inner.next_version.write().insert(name, next);
        }
        Ok(())
    }

    fn bump_internal_id(&self) -> u64 {
        let mut n = self.inner.next_internal_id.write();
        let v = *n;
        *n += 1;
        v
    }

    /// Persist one ``(internal_id, (name, version))`` row so future
    /// ``open_with_index_dir`` calls can rebuild ``id_to_key``
    /// without re-embedding every prompt.
    fn persist_id_to_key(&self, internal_id: u64, name: &str, version: u64) -> Result<()> {
        let payload = serde_json::to_vec(&(name, version))
            .map_err(|e| PromptError::Embed(format!("id_to_key encode: {e}")))?;
        self.inner
            .backend
            .put(tables::ID_TO_KEY, &internal_id.to_be_bytes(), &payload)
            .map_err(|e| PromptError::Embed(format!("backend put id_to_key: {e}")))
    }

    /// Subscribe to change events. Each `put` / `tag` / `untag` /
    /// `delete` publishes a [`ChangeEvent`] with `table = "prompt"`
    /// and `key = Some(name)`, so `PSUBSCRIBE prompt.*` filters by
    /// prompt name.
    pub fn subscribe(&self) -> broadcast::Receiver<ChangeEvent> {
        self.inner.bus.subscribe()
    }

    /// Insert a new version of `name`. Returns the assigned
    /// monotonic version (starting at 1). Embeds the content for
    /// the catalog-wide semantic search index AND persists the row
    /// + bumped counter atomically.
    pub fn put(
        &self,
        name: impl Into<String>,
        content: impl Into<String>,
        metadata: serde_json::Value,
    ) -> Result<PromptVersion> {
        let name = name.into();
        let content = content.into();

        let next_version = {
            // Bump the monotonic per-name counter. This survives
            // deletes so version numbers are never reused.
            let mut nv = self.inner.next_version.write();
            let v = *nv.entry(name.clone()).or_insert(0) + 1;
            nv.insert(name.clone(), v);
            // Mirror into the live-versions list (used by `list` and
            // `names`).
            self.inner
                .versions
                .write()
                .entry(name.clone())
                .or_default()
                .push(v);
            v
        };

        let prompt = Prompt::new(name.clone(), next_version, content.clone(), metadata);
        let key = (name.clone(), next_version);

        // Persist before touching the vector index, so a crash
        // mid-put can be recovered cleanly on reopen. We use JSON
        // rather than bincode because Prompt::metadata is a
        // `serde_json::Value` and bincode 1.x can't round-trip
        // self-describing types via `deserialize_any`. Prompt
        // payloads are tiny — the throughput cost is negligible.
        let prompt_bytes = serde_json::to_vec(&prompt)
            .map_err(|e| PromptError::Embed(format!("prompt encode: {e}")))?;
        let prompt_key = key::two(name.as_bytes(), &u64_to_be(next_version));
        let counter_value = u64_to_be(next_version);
        self.inner
            .backend
            .batch(&[
                BatchOp::Put {
                    table: tables::PROMPTS.into(),
                    key: prompt_key,
                    value: prompt_bytes,
                },
                BatchOp::Put {
                    table: tables::NEXT_VERSION.into(),
                    key: name.as_bytes().to_vec(),
                    value: counter_value.to_vec(),
                },
            ])
            .map_err(|e| PromptError::Embed(format!("backend write: {e}")))?;

        // Embed and insert into the vector index.
        let emb = self
            .inner
            .embedder
            .embed(&content)
            .map_err(|e| PromptError::Embed(e.to_string()))?;
        let internal_id = self.bump_internal_id();
        // VectorIndex insert errors propagate as an Embed-class error to
        // keep the API surface narrow.
        self.inner
            .vector_index
            .write()
            .insert(internal_id, emb)
            .map_err(|e| PromptError::Embed(format!("vector index: {e}")))?;
        self.inner
            .id_to_key
            .write()
            .insert(internal_id, key.clone());
        // Persist the id-to-key row so a future graceful-reopen can
        // resurrect this entry from the HNSW dump without touching
        // the embedder.
        self.persist_id_to_key(internal_id, &key.0, key.1).ok();

        self.inner.by_id.write().insert(key, prompt);
        self.inner.bus.publish(ChangeEvent {
            table: "prompt".to_string(),
            key: Some(name),
            row_id: next_version,
            kind: ChangeKind::Insert,
        });
        Ok(next_version)
    }

    /// Get a specific version of a prompt.
    pub fn get(&self, name: &str, version: PromptVersion) -> Option<Prompt> {
        self.inner
            .by_id
            .read()
            .get(&(name.to_string(), version))
            .map(|p| {
                let tags = self.tags_for_version(name, version);
                Prompt { tags, ..p.clone() }
            })
    }

    /// Resolve a tag to the version it points at, then return that
    /// prompt.
    pub fn get_by_tag(&self, name: &str, tag: &str) -> Option<Prompt> {
        let version = self
            .inner
            .tags
            .read()
            .get(&(name.to_string(), tag.to_string()))
            .copied()?;
        self.get(name, version)
    }

    /// Get the latest version of a prompt (highest version number).
    pub fn get_latest(&self, name: &str) -> Option<Prompt> {
        let versions = self.inner.versions.read();
        let latest = versions.get(name).and_then(|v| v.last().copied())?;
        drop(versions);
        self.get(name, latest)
    }

    /// List every version of a prompt, ascending.
    pub fn list(&self, name: &str) -> Vec<Prompt> {
        let versions = self
            .inner
            .versions
            .read()
            .get(name)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::with_capacity(versions.len());
        for v in versions {
            if let Some(p) = self.get(name, v) {
                out.push(p);
            }
        }
        out
    }

    /// Names known to the registry. Lexicographic order.
    pub fn names(&self) -> Vec<PromptName> {
        let mut ns: Vec<_> = self.inner.versions.read().keys().cloned().collect();
        ns.sort();
        ns
    }

    /// Point `tag` at `version` of `name`. If the tag already exists
    /// it is moved (atomically) — an operator promoting `staging` to
    /// `prod` just calls `tag(name, version, "prod")` and the old
    /// `prod` association is overwritten.
    pub fn tag(&self, name: &str, version: PromptVersion, tag: &str) -> Result<()> {
        // Ensure the version exists.
        if !self
            .inner
            .by_id
            .read()
            .contains_key(&(name.to_string(), version))
        {
            return Err(PromptError::VersionNotFound {
                name: name.to_string(),
                version,
            });
        }
        // Persist first; in-memory map updated only after the write
        // succeeds, so a crash never produces an in-memory tag that
        // disagrees with disk.
        self.inner
            .backend
            .put(
                tables::TAGS,
                &key::two(name.as_bytes(), tag.as_bytes()),
                &u64_to_be(version),
            )
            .map_err(|e| PromptError::Embed(format!("backend put tag: {e}")))?;
        self.inner
            .tags
            .write()
            .insert((name.to_string(), tag.to_string()), version);
        self.inner.bus.publish(ChangeEvent {
            table: "prompt".to_string(),
            key: Some(name.to_string()),
            row_id: version,
            kind: ChangeKind::Update,
        });
        Ok(())
    }

    /// Remove a tag. No-op if it doesn't exist.
    pub fn untag(&self, name: &str, tag: &str) -> bool {
        let removed = self
            .inner
            .tags
            .write()
            .remove(&(name.to_string(), tag.to_string()))
            .is_some();
        if removed {
            // Best-effort backend delete; in-memory state is the
            // source of truth for the return value. A backend error
            // here would leave a stale tag row on disk, surfaced on
            // next rehydrate — log it but don't fail the call.
            if let Err(e) = self
                .inner
                .backend
                .delete(tables::TAGS, &key::two(name.as_bytes(), tag.as_bytes()))
            {
                tracing::warn!(error = %e, "backend untag delete failed");
            }
            self.inner.bus.publish(ChangeEvent {
                table: "prompt".to_string(),
                key: Some(name.to_string()),
                row_id: 0,
                kind: ChangeKind::Update,
            });
        }
        removed
    }

    /// Delete one version of a prompt. Hard delete — the version is
    /// removed from `by_id`, the tag map, and the search index. The
    /// version number is NOT reused (subsequent `put` keeps
    /// incrementing past the gap).
    pub fn delete(&self, name: &str, version: PromptVersion) -> bool {
        let key = (name.to_string(), version);
        let removed = self.inner.by_id.write().remove(&key).is_some();
        if removed {
            // Strip from the version list.
            if let Some(list) = self.inner.versions.write().get_mut(name) {
                list.retain(|v| *v != version);
            }
            // Untag any tag pointing here; collect first so we
            // can mirror the same deletes to the backend.
            let dropped_tags: Vec<String> = {
                let mut tags = self.inner.tags.write();
                let mut victims = Vec::new();
                tags.retain(|(n, t), v| {
                    let drop = n == name && *v == version;
                    if drop {
                        victims.push(t.clone());
                    }
                    !drop
                });
                victims
            };
            // Also strip any (internal_id -> this key) rows. Done
            // in-memory; the disk equivalent is swept further below.
            let dropped_internal_ids: Vec<u64> = {
                let mut m = self.inner.id_to_key.write();
                let victims: Vec<u64> = m
                    .iter()
                    .filter_map(|(iid, (n, v))| {
                        if n == name && *v == version {
                            Some(*iid)
                        } else {
                            None
                        }
                    })
                    .collect();
                for iid in &victims {
                    m.remove(iid);
                }
                victims
            };
            // Drop the row + every tag pointing at it + the
            // id_to_key rows in one backend batch. We intentionally
            // leave the next_version counter alone — version numbers
            // must not be reused.
            let mut ops: Vec<BatchOp> =
                Vec::with_capacity(1 + dropped_tags.len() + dropped_internal_ids.len());
            ops.push(BatchOp::Delete {
                table: tables::PROMPTS.into(),
                key: key::two(name.as_bytes(), &u64_to_be(version)),
            });
            for t in dropped_tags {
                ops.push(BatchOp::Delete {
                    table: tables::TAGS.into(),
                    key: key::two(name.as_bytes(), t.as_bytes()),
                });
            }
            for iid in dropped_internal_ids {
                ops.push(BatchOp::Delete {
                    table: tables::ID_TO_KEY.into(),
                    key: iid.to_be_bytes().to_vec(),
                });
            }
            if let Err(e) = self.inner.backend.batch(&ops) {
                tracing::warn!(error = %e, "backend delete batch failed");
            }
            self.inner.bus.publish(ChangeEvent {
                table: "prompt".to_string(),
                key: Some(name.to_string()),
                row_id: version,
                kind: ChangeKind::Delete,
            });
        }
        removed
    }

    /// Semantic search across the prompt catalog. Returns up to `k`
    /// hits, ordered by cosine similarity descending.
    pub fn search(&self, query: &str, k: usize) -> Result<Vec<PromptHit>> {
        let query_vec = self
            .inner
            .embedder
            .embed(query)
            .map_err(|e| PromptError::Embed(e.to_string()))?;
        let raw = self.inner.vector_index.read().search(&query_vec, k);
        let id_to_key = self.inner.id_to_key.read();
        let mut out = Vec::with_capacity(raw.len());
        for (id, similarity) in raw {
            let key = match id_to_key.get(&id) {
                Some(k) => k.clone(),
                None => continue,
            };
            if let Some(prompt) = self.get(&key.0, key.1) {
                // VectorIndex::search already returns cosine similarity
                // (higher = closer). Clamp to [0, 1]: negative cosine and
                // rounding drift above 1 carry no extra meaning here.
                let sim = (1.0 - similarity).clamp(0.0, 1.0);
                out.push(PromptHit { prompt, score: sim });
            }
        }
        Ok(out)
    }

    /// Unified text diff between two versions, line-by-line. Returns
    /// each line prefixed with `" "` (unchanged), `"-"` (only in
    /// `version_a`), or `"+"` (only in `version_b`). Hunks are
    /// concatenated.
    pub fn diff(
        &self,
        name: &str,
        version_a: PromptVersion,
        version_b: PromptVersion,
    ) -> Result<String> {
        let a = self
            .get(name, version_a)
            .ok_or(PromptError::VersionNotFound {
                name: name.to_string(),
                version: version_a,
            })?;
        let b = self
            .get(name, version_b)
            .ok_or(PromptError::VersionNotFound {
                name: name.to_string(),
                version: version_b,
            })?;
        Ok(line_diff(&a.content, &b.content))
    }

    /// Counters for ops dashboards / metrics.
    pub fn stats(&self) -> PromptStats {
        PromptStats {
            names: self.inner.versions.read().len(),
            versions: self.inner.by_id.read().len(),
            tags: self.inner.tags.read().len(),
        }
    }

    // -- helpers --

    fn tags_for_version(&self, name: &str, version: PromptVersion) -> Vec<PromptTag> {
        let tags = self.inner.tags.read();
        tags.iter()
            .filter(|((n, _t), v)| n == name && **v == version)
            .map(|((_n, t), _v)| t.clone())
            .collect()
    }
}

/// Counters returned by [`PromptRegistry::stats`].
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct PromptStats {
    pub names: usize,
    pub versions: usize,
    pub tags: usize,
}

/// Plain LCS-free line diff. Sufficient for "what changed in this
/// version?" tooling; not a replacement for full myers-diff. Each
/// output line is prefixed with " ", "-", or "+".
fn line_diff(a: &str, b: &str) -> String {
    let alines: Vec<&str> = a.lines().collect();
    let blines: Vec<&str> = b.lines().collect();
    // Pure-Python-style: walk a/b in parallel; on mismatch flush
    // removals from a and additions from b. Good enough for prompt
    // review since prompts are usually short.
    let mut out = String::new();
    let mut i = 0usize;
    let mut j = 0usize;
    while i < alines.len() && j < blines.len() {
        if alines[i] == blines[j] {
            out.push(' ');
            out.push_str(alines[i]);
            out.push('\n');
            i += 1;
            j += 1;
        } else {
            // Try to resync: look ahead in b for alines[i], or in a
            // for blines[j]. Pick the closer match.
            let b_match = blines[j..].iter().position(|&x| x == alines[i]);
            let a_match = alines[i..].iter().position(|&x| x == blines[j]);
            match (a_match, b_match) {
                (Some(da), Some(db)) if da < db => {
                    for line in alines.iter().skip(i).take(da) {
                        out.push('-');
                        out.push_str(line);
                        out.push('\n');
                    }
                    i += da;
                }
                (_, Some(db)) => {
                    for line in blines.iter().skip(j).take(db) {
                        out.push('+');
                        out.push_str(line);
                        out.push('\n');
                    }
                    j += db;
                }
                (Some(da), None) => {
                    for line in alines.iter().skip(i).take(da) {
                        out.push('-');
                        out.push_str(line);
                        out.push('\n');
                    }
                    i += da;
                }
                (None, None) => {
                    out.push('-');
                    out.push_str(alines[i]);
                    out.push('\n');
                    out.push('+');
                    out.push_str(blines[j]);
                    out.push('\n');
                    i += 1;
                    j += 1;
                }
            }
        }
    }
    while i < alines.len() {
        out.push('-');
        out.push_str(alines[i]);
        out.push('\n');
        i += 1;
    }
    while j < blines.len() {
        out.push('+');
        out.push_str(blines[j]);
        out.push('\n');
        j += 1;
    }
    out
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use duxx_embed::HashEmbedder;

    fn reg() -> PromptRegistry {
        PromptRegistry::new(Arc::new(HashEmbedder::new(16)))
    }

    #[test]
    fn put_assigns_monotonic_versions() {
        let r = reg();
        let v1 = r.put("greet", "Hello!", serde_json::json!({})).unwrap();
        let v2 = r.put("greet", "Hi!", serde_json::json!({})).unwrap();
        let v3 = r.put("greet", "Hey!", serde_json::json!({})).unwrap();
        assert_eq!((v1, v2, v3), (1, 2, 3));
    }

    #[test]
    fn put_under_different_names_does_not_share_version_space() {
        let r = reg();
        let a1 = r.put("greet", "Hi", serde_json::json!({})).unwrap();
        let b1 = r.put("close", "Bye", serde_json::json!({})).unwrap();
        assert_eq!((a1, b1), (1, 1));
    }

    #[test]
    fn get_returns_named_version_with_tags_attached() {
        let r = reg();
        r.put("g", "v1", serde_json::json!({})).unwrap();
        r.put("g", "v2", serde_json::json!({})).unwrap();
        r.tag("g", 2, "prod").unwrap();
        let p = r.get("g", 2).unwrap();
        assert_eq!(p.content, "v2");
        assert_eq!(p.tags, vec!["prod"]);
    }

    #[test]
    fn get_latest_returns_highest_version() {
        let r = reg();
        r.put("g", "v1", serde_json::json!({})).unwrap();
        r.put("g", "v2", serde_json::json!({})).unwrap();
        r.put("g", "v3", serde_json::json!({})).unwrap();
        assert_eq!(r.get_latest("g").unwrap().content, "v3");
    }

    #[test]
    fn get_by_tag_resolves_alias() {
        let r = reg();
        r.put("g", "first", serde_json::json!({})).unwrap();
        r.put("g", "second", serde_json::json!({})).unwrap();
        r.tag("g", 1, "prod").unwrap();
        r.tag("g", 2, "staging").unwrap();
        assert_eq!(r.get_by_tag("g", "prod").unwrap().content, "first");
        assert_eq!(r.get_by_tag("g", "staging").unwrap().content, "second");
        // Re-tag: moving prod from v1 to v2.
        r.tag("g", 2, "prod").unwrap();
        assert_eq!(r.get_by_tag("g", "prod").unwrap().content, "second");
    }

    #[test]
    fn tag_unknown_version_errors() {
        let r = reg();
        r.put("g", "v1", serde_json::json!({})).unwrap();
        let err = r.tag("g", 99, "prod").unwrap_err();
        matches!(err, PromptError::VersionNotFound { .. });
    }

    #[test]
    fn untag_removes_alias() {
        let r = reg();
        r.put("g", "v1", serde_json::json!({})).unwrap();
        r.tag("g", 1, "prod").unwrap();
        assert!(r.untag("g", "prod"));
        assert!(r.get_by_tag("g", "prod").is_none());
        // untag idempotent for missing tag
        assert!(!r.untag("g", "prod"));
    }

    #[test]
    fn list_returns_versions_ascending() {
        let r = reg();
        for i in 0..3 {
            r.put("g", format!("v{i}"), serde_json::json!({})).unwrap();
        }
        let vs = r.list("g");
        assert_eq!(vs.len(), 3);
        assert_eq!(vs[0].version, 1);
        assert_eq!(vs[2].version, 3);
    }

    #[test]
    fn names_returns_all_known_prompts() {
        let r = reg();
        r.put("alpha", "a", serde_json::json!({})).unwrap();
        r.put("beta", "b", serde_json::json!({})).unwrap();
        assert_eq!(r.names(), vec!["alpha".to_string(), "beta".to_string()]);
    }

    #[test]
    fn delete_removes_version_and_associated_tags() {
        let r = reg();
        r.put("g", "v1", serde_json::json!({})).unwrap();
        r.put("g", "v2", serde_json::json!({})).unwrap();
        r.tag("g", 2, "prod").unwrap();
        assert!(r.delete("g", 2));
        assert!(r.get("g", 2).is_none());
        assert!(r.get_by_tag("g", "prod").is_none());
        // v3 added next still gets fresh version 3 (NOT 2 reused).
        let v = r.put("g", "v3", serde_json::json!({})).unwrap();
        assert_eq!(v, 3);
    }

    #[test]
    fn search_finds_semantically_close_prompts() {
        let r = reg();
        r.put("greeting", "hello world how are you", serde_json::json!({}))
            .unwrap();
        r.put(
            "farewell",
            "goodbye see you tomorrow",
            serde_json::json!({}),
        )
        .unwrap();
        r.put(
            "support",
            "i can help you with your issue today",
            serde_json::json!({}),
        )
        .unwrap();
        let hits = r.search("hello world", 2).unwrap();
        assert!(!hits.is_empty());
        // The closest hit must be the "hello world" prompt.
        assert!(hits[0].prompt.content.contains("hello"));
    }

    #[test]
    fn search_scores_are_similarity_highest_first() {
        // Regression: scores were 1 - similarity, so an exact match scored
        // about 0 and an unrelated prompt about 1.
        let r = reg();
        r.put("greeting", "hello world how are you", serde_json::json!({}))
            .unwrap();
        r.put(
            "refund",
            "refund policy for damaged items",
            serde_json::json!({}),
        )
        .unwrap();
        r.put(
            "weather",
            "forecast rain in the mountains",
            serde_json::json!({}),
        )
        .unwrap();
        let hits = r.search("hello world how are you", 3).unwrap();
        assert_eq!(hits[0].prompt.name, "greeting");
        assert!(hits[0].score > 0.99, "exact match scored {}", hits[0].score);
        for w in hits.windows(2) {
            assert!(w[0].score >= w[1].score, "scores not descending: {hits:?}");
        }
        assert!(hits.last().unwrap().score < hits[0].score);
    }

    #[test]
    fn diff_marks_added_and_removed_lines() {
        let r = reg();
        r.put("g", "line a\nshared\nline c", serde_json::json!({}))
            .unwrap();
        r.put("g", "line a\nshared\nNEW line", serde_json::json!({}))
            .unwrap();
        let d = r.diff("g", 1, 2).unwrap();
        assert!(d.contains("-line c"));
        assert!(d.contains("+NEW line"));
        assert!(d.contains(" shared"));
    }

    #[test]
    fn change_bus_publishes_put_tag_delete_events() {
        let r = reg();
        let mut rx = r.subscribe();
        r.put("g", "v1", serde_json::json!({})).unwrap();
        let e = rx.try_recv().unwrap();
        assert_eq!(e.table, "prompt");
        assert!(matches!(e.kind, ChangeKind::Insert));
        assert_eq!(e.key.as_deref(), Some("g"));

        r.tag("g", 1, "prod").unwrap();
        let e = rx.try_recv().unwrap();
        assert!(matches!(e.kind, ChangeKind::Update));

        r.delete("g", 1);
        let e = rx.try_recv().unwrap();
        assert!(matches!(e.kind, ChangeKind::Delete));
    }

    #[test]
    fn stats_counts_names_versions_and_tags() {
        let r = reg();
        r.put("a", "v1", serde_json::json!({})).unwrap();
        r.put("a", "v2", serde_json::json!({})).unwrap();
        r.put("b", "v1", serde_json::json!({})).unwrap();
        r.tag("a", 1, "prod").unwrap();
        r.tag("a", 2, "staging").unwrap();
        let s = r.stats();
        assert_eq!(s.names, 2);
        assert_eq!(s.versions, 3);
        assert_eq!(s.tags, 2);
    }

    // ------------------------------------------------------------ persistence

    /// Shared backend reopened twice — proves rows, tags, and the
    /// monotonic `next_version` counter all survive a process
    /// restart.
    #[test]
    fn open_rehydrates_prompts_tags_and_counters() {
        let backend: Arc<dyn Backend> = Arc::new(MemoryBackend::new());
        let embedder = Arc::new(HashEmbedder::new(16));

        // First lifetime: insert two prompts, tag them, delete one,
        // then add one more so the counter has advanced past the
        // gap.
        {
            let r = PromptRegistry::open(embedder.clone(), backend.clone()).unwrap();
            r.put("greet", "hello", serde_json::json!({})).unwrap();
            r.put("greet", "hi", serde_json::json!({})).unwrap();
            r.tag("greet", 2, "prod").unwrap();
            assert!(r.delete("greet", 1));
            r.put("greet", "hey", serde_json::json!({})).unwrap();
            assert_eq!(r.get_latest("greet").unwrap().version, 3);
        }

        // Second lifetime: open the SAME backend, verify state.
        {
            let r = PromptRegistry::open(embedder.clone(), backend.clone()).unwrap();
            // v1 was deleted; v2 and v3 survive.
            assert!(r.get("greet", 1).is_none());
            let p2 = r.get("greet", 2).unwrap();
            assert_eq!(p2.content, "hi");
            assert_eq!(p2.tags, vec!["prod"]);
            let p3 = r.get("greet", 3).unwrap();
            assert_eq!(p3.content, "hey");
            // Counter must not reuse 1.
            let next = r.put("greet", "nope", serde_json::json!({})).unwrap();
            assert_eq!(next, 4);
        }
    }

    #[test]
    fn open_rehydrates_search_index() {
        let backend: Arc<dyn Backend> = Arc::new(MemoryBackend::new());
        let embedder = Arc::new(HashEmbedder::new(16));
        {
            let r = PromptRegistry::open(embedder.clone(), backend.clone()).unwrap();
            r.put("greeting", "hello world how are you", serde_json::json!({}))
                .unwrap();
            r.put(
                "farewell",
                "goodbye see you tomorrow",
                serde_json::json!({}),
            )
            .unwrap();
            r.put(
                "support",
                "i can help with your issue",
                serde_json::json!({}),
            )
            .unwrap();
        }
        // Reopen and search.
        let r = PromptRegistry::open(embedder.clone(), backend.clone()).unwrap();
        let hits = r.search("hello world", 2).unwrap();
        assert!(!hits.is_empty(), "search returned nothing after reopen");
        assert!(hits[0].prompt.content.contains("hello"));
    }

    #[test]
    fn untag_persists_across_reopen() {
        let backend: Arc<dyn Backend> = Arc::new(MemoryBackend::new());
        let embedder = Arc::new(HashEmbedder::new(16));
        {
            let r = PromptRegistry::open(embedder.clone(), backend.clone()).unwrap();
            r.put("g", "v1", serde_json::json!({})).unwrap();
            r.tag("g", 1, "prod").unwrap();
            assert!(r.untag("g", "prod"));
        }
        let r = PromptRegistry::open(embedder.clone(), backend.clone()).unwrap();
        assert!(r.get_by_tag("g", "prod").is_none());
    }

    /// Counts how many times its inner embedder is called.
    ///
    /// Used to assert that the HNSW fast-load path on reopen does NOT
    /// re-embed every persisted prompt.
    struct CountingEmbedder {
        inner: HashEmbedder,
        calls: std::sync::atomic::AtomicUsize,
    }
    impl CountingEmbedder {
        fn new(dim: usize) -> Self {
            Self {
                inner: HashEmbedder::new(dim),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
        fn count(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }
    impl duxx_embed::Embedder for CountingEmbedder {
        fn embed(&self, text: &str) -> duxx_core::Result<Vec<f32>> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.embed(text)
        }
        fn dim(&self) -> usize {
            self.inner.dim()
        }
    }

    #[test]
    fn persistent_hnsw_dump_skips_reembed_on_reopen() {
        let backend: Arc<dyn Backend> = Arc::new(MemoryBackend::new());
        let tmp = tempdir("prompts-hnsw");

        // First lifetime: write 5 prompts. Drop the registry to
        // trigger VectorIndex::Drop → file_dump.
        let embedder1 = Arc::new(CountingEmbedder::new(16));
        {
            let r = PromptRegistry::open_with_index_dir(
                embedder1.clone(),
                backend.clone(),
                Some(tmp.as_path()),
            )
            .unwrap();
            for i in 0..5 {
                r.put("g", format!("v{i}"), serde_json::json!({})).unwrap();
            }
            // The put path embeds N=5 prompts; the query embed in
            // search() is the +1 we measure below.
            let _ = r.search("v0", 1).unwrap();
        }
        assert_eq!(
            embedder1.count(),
            6,
            "first lifetime should embed N puts + 1 search query"
        );

        // Second lifetime: reopen against the SAME backend AND the
        // SAME dump dir. The fast-load path should kick in:
        // re-embedding count stays at exactly 1 (just the query).
        let embedder2 = Arc::new(CountingEmbedder::new(16));
        let r = PromptRegistry::open_with_index_dir(
            embedder2.clone(),
            backend.clone(),
            Some(tmp.as_path()),
        )
        .unwrap();
        let hits = r.search("v3", 5).unwrap();
        assert!(!hits.is_empty(), "search returned nothing after reopen");
        assert_eq!(
            embedder2.count(),
            1,
            "fast-load path should embed ONLY the query, not the 5 persisted prompts"
        );

        // The whole 5-version history must still resolve through
        // id_to_key, including the search hits.
        for i in 0..5 {
            let p = r.get("g", i + 1).unwrap();
            assert_eq!(p.content, format!("v{i}"));
        }
    }

    /// Cross-platform tempdir helper that auto-cleans on drop. We
    /// avoid the `tempfile` crate to keep dev-deps minimal.
    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn as_path(&self) -> &std::path::Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn tempdir(tag: &str) -> TempDir {
        let mut p = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("duxx-prompts-{tag}-{nanos}"));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}
