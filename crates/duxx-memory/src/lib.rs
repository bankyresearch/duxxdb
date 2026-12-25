//! # duxx-memory
//!
//! Agent-facing primitives:
//! - [`MemoryStore`] — long-term semantic memory with hybrid recall and
//!   exponential importance decay.
//! - [`ToolCache`] — exact + semantic-near-hit cache for expensive tool
//!   calls.
//! - [`SessionStore`] — hot KV with sliding TTL for per-conversation
//!   working state.

mod rows;
pub mod session;
pub mod tool_cache;

use duxx_core::Result;
use duxx_index::{TextIndex, VectorIndex, VectorKind};
use duxx_query::{hybrid_recall_scoped, rrf_fuse, RecallHit, DEFAULT_RRF_K};
use duxx_reactive::{ChangeBus, ChangeEvent, ChangeKind};
use duxx_storage::Storage;
use parking_lot::RwLock;
use rows::RowMap;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

// Re-export so users get the full Storage surface from one place.
#[cfg(feature = "redb-store")]
pub use duxx_storage::RedbStorage;
pub use duxx_storage::{MemoryStorage, Storage as StorageTrait};

pub use session::{SessionStore, DEFAULT_TTL as DEFAULT_SESSION_TTL};
pub use tool_cache::{HitKind, ToolCache, ToolCacheHit, DEFAULT_NEAR_HIT_THRESHOLD};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default tombstone ratio (`tombstones / live`) at which `remember`
/// auto-triggers a [`MemoryStore::compact`]. See [`MemoryStore::set_auto_compact_ratio`].
pub const DEFAULT_AUTO_COMPACT_RATIO: f32 = 0.20;

/// Don't auto-compact below this live-row count. Compaction is O(n); on a
/// tiny store the rebuild cost dwarfs the recall it buys back, and a single
/// eviction would otherwise blow past the ratio and thrash. Explicit
/// [`MemoryStore::compact`] is unaffected by this floor.
const AUTO_COMPACT_MIN_LIVE: usize = 64;

/// Inserts between tantivy commits while `open_at` reloads the text index
/// (the normal [`duxx_index::text::DEFAULT_COMMIT_EVERY`] would commit, and
/// write a segment, every hundred rows of a multi-million-row reload).
const BULK_TEXT_COMMIT_EVERY: usize = 50_000;

/// Default time-to-live for idempotency keys (see
/// [`MemoryStore::remember_idempotent`]). A retry within this window returns
/// the original id instead of inserting a duplicate.
pub const DEFAULT_IDEMPOTENCY_TTL: Duration = Duration::from_secs(24 * 60 * 60);

/// Purge expired idempotency entries once the map exceeds this many keys.
const IDEMPOTENCY_SOFT_CAP: usize = 10_000;

/// A single stored memory.
#[derive(Debug, Clone)]
pub struct Memory {
    pub id: u64,
    pub key: String,
    pub text: String,
    pub embedding: Vec<f32>,
    /// Base importance, set at insert time. The *effective* importance
    /// returned at recall time is computed via [`Memory::effective_importance`]
    /// and decays exponentially with age.
    pub importance: f32,
    /// Wall-clock insert time as nanoseconds since the Unix epoch.
    /// Wall-clock so it survives process restart (a monotonic `Instant`
    /// would not). Tiny NTP-induced wobble is acceptable for decay use.
    pub created_at_unix_ns: u128,
    /// Optional memory type, e.g. `"episodic"` / `"semantic"`. Free-form.
    pub kind: Option<String>,
    /// Optional labels for filtering (see structured recall).
    pub tags: Vec<String>,
    /// Optional provenance: where this memory came from (source id / URL).
    pub provenance: Option<String>,
    /// Times this memory has been returned by `recall` (usage reinforcement).
    pub access_count: u64,
    /// Wall-clock of the last recall (Unix-epoch ns; `0` = never recalled).
    pub last_recalled_unix_ns: u128,
}

/// Optional metadata supplied to [`MemoryStore::remember_with`]. Everything is
/// optional; the defaults reproduce plain [`MemoryStore::remember`]
/// (importance `1.0`, no kind/tags/provenance).
#[derive(Debug, Clone, Default)]
pub struct MemoryMeta {
    /// Base importance. `None` → `1.0`. Feeds cap-eviction's decay weighting.
    pub importance: Option<f32>,
    pub kind: Option<String>,
    pub tags: Vec<String>,
    pub provenance: Option<String>,
}

/// A structured pre-retrieval filter for [`MemoryStore::recall_filtered`].
/// All set conditions must hold (AND); unset fields are ignored.
#[derive(Debug, Clone, Default)]
pub struct RecallFilter {
    /// Exact `kind` match (e.g. only `"semantic"` memories).
    pub kind: Option<String>,
    /// Match if the memory carries **any** of these tags.
    pub tags_any: Vec<String>,
    /// Only memories created at/after this Unix-epoch nanosecond.
    pub min_created_at_unix_ns: Option<u128>,
    /// Only memories created at/before this Unix-epoch nanosecond.
    pub max_created_at_unix_ns: Option<u128>,
}

impl RecallFilter {
    /// Whether `m` satisfies every set condition.
    pub fn matches(&self, m: &Memory) -> bool {
        if let Some(kind) = &self.kind {
            if m.kind.as_deref() != Some(kind.as_str()) {
                return false;
            }
        }
        if !self.tags_any.is_empty() && !self.tags_any.iter().any(|t| m.tags.contains(t)) {
            return false;
        }
        if let Some(min) = self.min_created_at_unix_ns {
            if m.created_at_unix_ns < min {
                return false;
            }
        }
        if let Some(max) = self.max_created_at_unix_ns {
            if m.created_at_unix_ns > max {
                return false;
            }
        }
        true
    }
}

/// Current wall-clock time as Unix-epoch nanoseconds.
fn now_unix_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

impl Memory {
    /// Importance decayed by elapsed time, half-life style.
    ///
    /// `effective = importance * 2^(-age / half_life)`
    ///
    /// Age is measured against `now_unix_ns()` so the value continues
    /// to decay correctly after a process restart.
    pub fn effective_importance(&self, half_life: Duration) -> f32 {
        let now = now_unix_ns();
        let age_ns = now.saturating_sub(self.created_at_unix_ns);
        let age_secs = age_ns as f32 / 1.0e9;
        let half = half_life.as_secs_f32().max(1e-3);
        self.importance * 2.0_f32.powf(-age_secs / half)
    }

    /// Usage-reinforced retention score for eviction.
    ///
    /// Caller-supplied `importance` is only a *prior*. Actual retention is
    /// reinforced by behaviour: each `recall` that returns this row bumps
    /// `access_count` and `last_recalled_unix_ns`, and this score rewards that
    /// use — decaying the reward as the last recall recedes (same half-life as
    /// importance):
    ///
    /// ```text
    /// utility = effective_importance * (1 + access_count * recall_recency)
    /// recall_recency = 2^(-age_since_last_recall / half_life)   (0 if never recalled)
    /// ```
    ///
    /// A never-recalled row has `utility == effective_importance`, so existing
    /// importance-only behaviour is preserved exactly until a row earns its
    /// keep. A low-`importance` row recalled repeatedly can outrank a
    /// high-`importance` row that is never used — so a bad write-time guess
    /// self-corrects instead of failing silently.
    pub fn utility(&self, half_life: Duration) -> f32 {
        let base = self.effective_importance(half_life);
        if self.access_count == 0 || self.last_recalled_unix_ns == 0 {
            return base;
        }
        let now = now_unix_ns();
        let age_ns = now.saturating_sub(self.last_recalled_unix_ns);
        let age_secs = age_ns as f32 / 1.0e9;
        let half = half_life.as_secs_f32().max(1e-3);
        let recall_recency = 2.0_f32.powf(-age_secs / half);
        base * (1.0 + self.access_count as f32 * recall_recency)
    }
}

/// Recall result — a memory paired with its (decayed) score.
#[derive(Debug, Clone)]
pub struct MemoryHit {
    pub memory: Memory,
    pub score: f32,
}

/// Long-term semantic memory store.
#[derive(Debug, Clone)]
pub struct MemoryStore {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    dim: usize,
    /// Rows keyed by id, iterated in id order so `scan` can do an ordered
    /// keyset range and pagination is stable. See [`rows::RowMap`].
    by_id: RwLock<RowMap>,
    vector_index: RwLock<VectorIndex>,
    text_index: RwLock<TextIndex>,
    next_id: RwLock<u64>,
    bus: ChangeBus,
    /// Optional durable backing store. When `Some`, every `remember`
    /// writes through to it; on `with_storage` open we replay everything
    /// back into the in-memory caches and indices.
    storage: Option<Arc<dyn Storage>>,
    /// Optional row cap (Phase 6.2). When set and exceeded, the lowest
    /// effective-importance row gets evicted on every subsequent
    /// `remember`. `None` means unlimited.
    max_rows: RwLock<Option<usize>>,
    /// Half-life used by the eviction policy when reranking by
    /// effective importance. Default 24 h.
    evict_half_life: RwLock<Duration>,
    /// Number of rows evicted by the cap so far. Useful for metrics.
    evictions_total: std::sync::atomic::AtomicU64,
    /// Number of graph compactions performed so far (manual + auto).
    compactions_total: std::sync::atomic::AtomicU64,
    /// Tombstone ratio at which `remember` auto-triggers `compact`.
    /// `None` disables auto-compaction. Default [`DEFAULT_AUTO_COMPACT_RATIO`].
    auto_compact_ratio: RwLock<Option<f32>>,
    /// Idempotency cache: `idempotency_key -> (row_id, recorded_at_unix_ns)`.
    /// A repeat `remember_idempotent` with a live key returns the original id.
    idempotency: RwLock<HashMap<String, (u64, u128)>>,
    /// TTL for idempotency keys. Default [`DEFAULT_IDEMPOTENCY_TTL`].
    idempotency_ttl: RwLock<Duration>,
    /// Optional retention window. When set, rows older than this are purged on
    /// write (and reclaimable via `compact`). `None` = keep forever.
    retention: RwLock<Option<Duration>>,
    /// Whether `recall` reinforces returned rows (bumps usage → utility).
    /// Default `true`. Disable for a strictly read-only recall path.
    reinforce_on_recall: RwLock<bool>,
    /// Lean rows: `by_id` keeps each row's metadata but not its text or
    /// embedding, which stay in `storage` and are read back only for the
    /// rows a caller receives. Only ever `true` together with `storage`.
    /// See [`lean_rows_from_env`].
    lean: bool,
}

/// Whether the `DUXX_LEAN_ROWS` environment variable asks for lean rows
/// (`1`, `true`, `on` or `yes`). Off when unset.
///
/// With lean rows a persistent store keeps only each row's metadata in
/// memory (id, key, importance, timestamps, kind, tags, provenance, usage);
/// the text and the embedding are read from the row store for the few rows
/// a recall returns. The vector and text indices are unchanged, so ranking
/// is identical. For a store of web pages this cuts the row map from
/// several kilobytes per row to about fifty bytes, at the cost of one
/// row-store read per returned hit.
pub fn lean_rows_from_env() -> bool {
    std::env::var("DUXX_LEAN_ROWS")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(false)
}

/// Row layout written by 0.2.x to 0.4.x: [`StoredMemory`] without metadata
/// or usage counters.
#[derive(serde::Serialize, serde::Deserialize)]
struct StoredMemoryV1 {
    id: u64,
    key: String,
    text: String,
    embedding: Vec<f32>,
    importance: f32,
    created_at_unix_ns: u128,
}

/// Row layout written before creation times were stored (Phase 2.4).
#[derive(serde::Serialize, serde::Deserialize)]
struct StoredMemoryV0 {
    id: u64,
    key: String,
    text: String,
    embedding: Vec<f32>,
    importance: f32,
}

/// Decode a persisted row in any layout this crate has written.
///
/// bincode is not self-describing, so `#[serde(default)]` cannot fill in
/// fields an older row lacks: an old row is simply shorter. The current
/// layout is tried first; an older row is too short for it and fails with
/// an end-of-input error, so it can never be misread as a newer one. Older
/// rows load with no metadata and zero usage counters.
fn decode_row(bytes: &[u8]) -> bincode::Result<StoredMemory> {
    let current = match bincode::deserialize::<StoredMemory>(bytes) {
        Ok(row) => return Ok(row),
        Err(e) => e,
    };
    if let Ok(v1) = bincode::deserialize::<StoredMemoryV1>(bytes) {
        return Ok(StoredMemory {
            id: v1.id,
            key: v1.key,
            text: v1.text,
            embedding: v1.embedding,
            importance: v1.importance,
            created_at_unix_ns: v1.created_at_unix_ns,
            kind: None,
            tags: Vec::new(),
            provenance: None,
            access_count: 0,
            last_recalled_unix_ns: 0,
        });
    }
    if let Ok(v0) = bincode::deserialize::<StoredMemoryV0>(bytes) {
        return Ok(StoredMemory {
            id: v0.id,
            key: v0.key,
            text: v0.text,
            embedding: v0.embedding,
            importance: v0.importance,
            created_at_unix_ns: 0,
            kind: None,
            tags: Vec::new(),
            provenance: None,
            access_count: 0,
            last_recalled_unix_ns: 0,
        });
    }
    Err(current)
}

/// Decode one persisted row and check its dimension.
fn decode_stored(id: u64, bytes: &[u8], dim: usize) -> Result<StoredMemory> {
    let stored = decode_row(bytes)
        .map_err(|e| duxx_core::Error::Storage(format!("decode memory id={id}: {e}")))?;
    if stored.embedding.len() != dim {
        return Err(duxx_core::Error::Storage(format!(
            "memory id={id} has dim {} but store expects {dim}",
            stored.embedding.len()
        )));
    }
    Ok(stored)
}

impl Memory {
    fn from_stored(id: u64, stored: StoredMemory) -> Self {
        Memory {
            id,
            key: stored.key,
            text: stored.text,
            embedding: stored.embedding,
            importance: stored.importance,
            created_at_unix_ns: stored.created_at_unix_ns,
            kind: stored.kind,
            tags: stored.tags,
            provenance: stored.provenance,
            access_count: stored.access_count,
            last_recalled_unix_ns: stored.last_recalled_unix_ns,
        }
    }

    /// The same row without its text and embedding (lean-rows mode).
    fn into_lean(mut self) -> Self {
        self.text = String::new();
        self.embedding = Vec::new();
        self
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // In persistent mode, the disk-backed tantivy index batches
        // commits via `commit_every` (default 100). On graceful
        // shutdown we MUST flush the pending writes so the on-disk
        // index matches `vector_index` — otherwise the next open will
        // see an empty tantivy and trigger a full rebuild that
        // double-inserts every memory.
        if self.storage.is_some() {
            if let Err(e) = self.text_index.read().flush() {
                tracing::warn!(error = %e, "MemoryStore Drop: tantivy flush failed");
            }
        }
        // VectorIndex's own Drop dumps HNSW to disk.
    }
}

/// Wire format for persisted memories. `created_at_unix_ns` is stored
/// so importance decay continues across process restart (Phase 2.4).
#[derive(serde::Serialize, serde::Deserialize)]
struct StoredMemory {
    id: u64,
    key: String,
    text: String,
    embedding: Vec<f32>,
    importance: f32,
    /// Unix epoch nanoseconds. `0` for legacy rows persisted before
    /// Phase 2.4 — restored as "ancient" so they still appear but
    /// with near-zero decayed importance.
    #[serde(default)]
    created_at_unix_ns: u128,
    // Metadata (Phase: first-class metadata). `#[serde(default)]` so rows
    // written before this shipped still deserialize.
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    provenance: Option<String>,
    // Usage reinforcement (Phase: usage-reinforced utility). `#[serde(default)]`
    // so rows written before this shipped restore as never-recalled.
    #[serde(default)]
    access_count: u64,
    #[serde(default)]
    last_recalled_unix_ns: u128,
}

impl From<&Memory> for StoredMemory {
    fn from(m: &Memory) -> Self {
        Self {
            id: m.id,
            key: m.key.clone(),
            text: m.text.clone(),
            embedding: m.embedding.clone(),
            importance: m.importance,
            created_at_unix_ns: m.created_at_unix_ns,
            kind: m.kind.clone(),
            tags: m.tags.clone(),
            provenance: m.provenance.clone(),
            access_count: m.access_count,
            last_recalled_unix_ns: m.last_recalled_unix_ns,
        }
    }
}

impl MemoryStore {
    /// Create a store with the default vector-index capacity.
    pub fn new(dim: usize) -> Self {
        Self::with_capacity(dim, 100_000)
    }

    /// Create a store with an explicit vector-index capacity.
    pub fn with_capacity(dim: usize, capacity: usize) -> Self {
        Self {
            inner: Arc::new(Inner {
                dim,
                by_id: RwLock::new(RowMap::new(false, 0)),
                vector_index: RwLock::new(VectorIndex::with_capacity(dim, capacity)),
                text_index: RwLock::new(TextIndex::new()),
                next_id: RwLock::new(1),
                bus: ChangeBus::default(),
                storage: None,
                max_rows: RwLock::new(None),
                evict_half_life: RwLock::new(Duration::from_secs(24 * 60 * 60)),
                evictions_total: std::sync::atomic::AtomicU64::new(0),
                compactions_total: std::sync::atomic::AtomicU64::new(0),
                auto_compact_ratio: RwLock::new(Some(DEFAULT_AUTO_COMPACT_RATIO)),
                idempotency: RwLock::new(HashMap::new()),
                idempotency_ttl: RwLock::new(DEFAULT_IDEMPOTENCY_TTL),
                retention: RwLock::new(None),
                reinforce_on_recall: RwLock::new(true),
                lean: false,
            }),
        }
    }

    /// The `Inner` of a store opened over durable storage.
    fn persistent_inner(
        dim: usize,
        by_id: RowMap,
        vector_index: VectorIndex,
        text_index: TextIndex,
        next_id: u64,
        storage: Arc<dyn Storage>,
        lean: bool,
    ) -> Inner {
        Inner {
            dim,
            by_id: RwLock::new(by_id),
            vector_index: RwLock::new(vector_index),
            text_index: RwLock::new(text_index),
            next_id: RwLock::new(next_id),
            bus: ChangeBus::default(),
            storage: Some(storage),
            max_rows: RwLock::new(None),
            evict_half_life: RwLock::new(Duration::from_secs(24 * 60 * 60)),
            evictions_total: std::sync::atomic::AtomicU64::new(0),
            compactions_total: std::sync::atomic::AtomicU64::new(0),
            auto_compact_ratio: RwLock::new(Some(DEFAULT_AUTO_COMPACT_RATIO)),
            idempotency: RwLock::new(HashMap::new()),
            idempotency_ttl: RwLock::new(DEFAULT_IDEMPOTENCY_TTL),
            retention: RwLock::new(None),
            reinforce_on_recall: RwLock::new(true),
            lean,
        }
    }

    /// Whether rows are kept lean in memory (see [`lean_rows_from_env`]).
    pub fn is_lean(&self) -> bool {
        self.inner.lean
    }

    /// The vector graph in use: `hnsw` or `compact` (`DUXX_VECTOR_INDEX`).
    pub fn vector_index_kind(&self) -> &'static str {
        self.inner.vector_index.read().kind().name()
    }

    /// Bytes held by the vector index (compact kind only) and by the lean
    /// row map (lean rows only); `None` where the size is not known.
    pub fn index_memory_bytes(&self) -> (Option<usize>, Option<usize>) {
        (
            self.inner.vector_index.read().memory_bytes(),
            self.inner.by_id.read().lean_bytes(),
        )
    }

    /// Name of the tokenizer the text index was built with: `default`, or
    /// `duxx_words` when `DUXX_TEXT_TOKENIZER=words` (see
    /// [`duxx_index::text::TextTokenizer`]).
    pub fn text_tokenizer(&self) -> &'static str {
        self.inner.text_index.read().tokenizer().name()
    }

    /// Read a row's stored copy back from the row store.
    fn read_stored(&self, id: u64) -> Option<StoredMemory> {
        let s = self.inner.storage.as_ref()?;
        match s.get(id) {
            Ok(Some(bytes)) => match decode_row(&bytes) {
                Ok(stored) => Some(stored),
                Err(e) => {
                    tracing::warn!(id, error = %e, "lean rows: stored row did not decode");
                    None
                }
            },
            Ok(None) => {
                tracing::warn!(id, "lean rows: row missing from storage");
                None
            }
            Err(e) => {
                tracing::warn!(id, error = %e, "lean rows: storage read failed");
                None
            }
        }
    }

    /// The full row for a lean in-memory row: text and embedding read back
    /// from the row store, metadata (including usage counters, which are
    /// kept only in memory) from the in-memory row. A row whose stored copy
    /// cannot be read comes back as it is in memory (with empty text), and
    /// the failure is logged.
    fn hydrate(&self, m: Memory) -> Memory {
        if !self.inner.lean {
            return m;
        }
        match self.read_stored(m.id) {
            Some(stored) => Memory {
                text: stored.text,
                embedding: stored.embedding,
                ..m
            },
            None => m,
        }
    }

    /// Build a store backed by a durable [`Storage`].
    ///
    /// On open, every memory currently in `storage` is replayed back
    /// into the in-memory cache and rebuilt into the vector / text
    /// indices. Subsequent `remember` calls write through to `storage`.
    ///
    /// Cold start cost is proportional to the corpus size — full HNSW
    /// + tantivy rebuild from rows.
    ///
    /// For persisted indices that skip the rebuild on graceful-shutdown
    /// reopens, use [`MemoryStore::open_at`] instead.
    pub fn with_storage(dim: usize, capacity: usize, storage: Arc<dyn Storage>) -> Result<Self> {
        Self::with_storage_opts(dim, capacity, storage, lean_rows_from_env())
    }

    /// [`MemoryStore::with_storage`] with lean rows chosen explicitly
    /// instead of from `DUXX_LEAN_ROWS`.
    ///
    /// Rows are streamed from storage one at a time, so opening never holds
    /// a second copy of every row in memory.
    pub fn with_storage_opts(
        dim: usize,
        capacity: usize,
        storage: Arc<dyn Storage>,
        lean: bool,
    ) -> Result<Self> {
        let mut vector_index =
            VectorIndex::with_capacity_kind(dim, capacity, VectorKind::from_env());
        let mut text_index = TextIndex::new();
        let mut by_id = RowMap::new(lean, storage.len().unwrap_or(0));
        let mut max_id = 0u64;
        storage.for_each(&mut |id, bytes| {
            let stored = decode_stored(id, bytes, dim)?;
            vector_index.insert(id, stored.embedding.clone())?;
            text_index.insert(id, stored.text.clone())?;
            let mem = Memory::from_stored(id, stored);
            by_id.insert(if lean { mem.into_lean() } else { mem });
            max_id = max_id.max(id);
            Ok(())
        })?;
        let n = by_id.len();
        let inner = Arc::new(Self::persistent_inner(
            dim,
            by_id,
            vector_index,
            text_index,
            max_id + 1,
            storage,
            lean,
        ));
        tracing::info!(memories = n, lean, "loaded memories from storage");
        Ok(MemoryStore { inner })
    }

    /// Subscribe to change events on this store. Each `remember` call
    /// publishes one [`ChangeEvent`] (table = `"memory"`).
    ///
    /// The receiver lives behind a [`tokio::sync::broadcast`] channel —
    /// slow subscribers may miss messages if the buffer (default 1024)
    /// is exceeded.
    pub fn subscribe(&self) -> broadcast::Receiver<ChangeEvent> {
        self.inner.bus.subscribe()
    }

    pub fn dim(&self) -> usize {
        self.inner.dim
    }

    /// Configure a maximum number of rows. Once exceeded, every
    /// subsequent `remember` evicts the row with the lowest *effective*
    /// (decayed) importance until the row count is back at the cap.
    /// `None` (the default) means unlimited.
    ///
    /// **Phase 6.2.** This is the agent-friendly knob: a long-running
    /// chatbot can keep `--max-memories 1_000_000` and trust the store
    /// to forget the boring stuff before the interesting stuff.
    pub fn set_max_rows(&self, cap: Option<usize>) {
        *self.inner.max_rows.write() = cap;
    }

    /// Read the current row cap (`None` = unlimited).
    pub fn max_rows(&self) -> Option<usize> {
        *self.inner.max_rows.read()
    }

    /// Set the half-life used to weight effective importance during
    /// eviction. Default is 24 h. Shorter = forget recent stuff faster.
    pub fn set_eviction_half_life(&self, hl: Duration) {
        *self.inner.evict_half_life.write() = hl;
    }

    /// Total number of rows evicted by the cap since process start.
    pub fn evictions_total(&self) -> u64 {
        self.inner
            .evictions_total
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Total number of graph compactions performed since process start
    /// (manual [`MemoryStore::compact`] + auto-triggered).
    pub fn compactions_total(&self) -> u64 {
        self.inner
            .compactions_total
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Current tombstone ratio: `(indexed - live) / live`.
    ///
    /// `forget`/eviction drop a row from `by_id` but leave its node in the
    /// HNSW graph (and its postings in tantivy) — those stale entries are
    /// tombstones. The ratio is how many tombstones the vector graph carries
    /// per live row; it climbs with deletions and resets to `0` after
    /// [`MemoryStore::compact`]. Returns `0.0` for an empty store.
    pub fn tombstone_ratio(&self) -> f32 {
        let live = self.inner.by_id.read().len();
        if live == 0 {
            return 0.0;
        }
        let indexed = self.inner.vector_index.read().len();
        indexed.saturating_sub(live) as f32 / live as f32
    }

    /// Set the tombstone ratio at which `remember` auto-triggers a
    /// compaction. `None` disables auto-compaction (explicit
    /// [`MemoryStore::compact`] still works). Default
    /// [`DEFAULT_AUTO_COMPACT_RATIO`] (0.20). Values `<= 0.0` are treated
    /// as "disabled".
    pub fn set_auto_compact_ratio(&self, ratio: Option<f32>) {
        *self.inner.auto_compact_ratio.write() = ratio;
    }

    /// The configured auto-compaction tombstone ratio (`None` = disabled).
    pub fn auto_compact_ratio(&self) -> Option<f32> {
        *self.inner.auto_compact_ratio.read()
    }

    /// Drop one row by id from the row map and durable storage.
    /// Returns true if the id existed.
    ///
    /// **Note:** The underlying HNSW + tantivy indices retain the
    /// vector / token postings until the next process restart. That's
    /// fine for correctness — `recall` filters every hit through
    /// `by_id` (see below), so an evicted row never appears in
    /// results. Reclaiming the index memory itself requires HNSW
    /// tombstones + tantivy deletes, which is Phase 6.3 work.
    pub fn forget(&self, id: u64) -> bool {
        let removed = self.inner.by_id.write().remove(id);
        if removed {
            if let Some(s) = &self.inner.storage {
                let _ = s.delete(id);
            }
            self.inner
                .evictions_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.bus.publish(ChangeEvent {
                table: "memory".to_string(),
                key: None,
                row_id: id,
                kind: ChangeKind::Delete,
            });
        }
        removed
    }

    /// Erase **every** memory stored under `key` (e.g. a user/subject id) and
    /// return how many rows were removed. This is the GDPR "right to erasure"
    /// primitive: the rows leave `by_id` + durable storage immediately (so they
    /// can't be recalled), and their index entries are reclaimed on the next
    /// [`MemoryStore::compact`] — call `compact` after for no recoverable trace.
    pub fn forget_by_key(&self, key: &str) -> usize {
        let ids: Vec<u64> = {
            let by_id = self.inner.by_id.read();
            by_id
                .iter()
                .filter(|m| m.key == key)
                .map(|m| m.id)
                .collect()
        };
        ids.into_iter().filter(|&id| self.forget(id)).count()
    }

    /// Purge every memory older than `max_age`, returning the count removed.
    /// Rows are ordered by id (== insertion time), so this only touches the
    /// expired front of the store — `O(expired)`, not `O(n)`.
    pub fn forget_older_than(&self, max_age: Duration) -> usize {
        let cutoff = now_unix_ns().saturating_sub(max_age.as_nanos());
        let ids: Vec<u64> = {
            let by_id = self.inner.by_id.read();
            by_id
                .iter()
                .take_while(|m| m.created_at_unix_ns < cutoff)
                .map(|m| m.id)
                .collect()
        };
        ids.into_iter().filter(|&id| self.forget(id)).count()
    }

    /// Set an optional retention window. When set, rows older than `max_age`
    /// are purged on every subsequent write. `None` keeps rows forever.
    pub fn set_retention(&self, max_age: Option<Duration>) {
        *self.inner.retention.write() = max_age;
    }

    /// The configured retention window, if any.
    pub fn retention(&self) -> Option<Duration> {
        *self.inner.retention.read()
    }

    /// Enforce the retention window (called after each write). No-op when unset.
    fn enforce_retention(&self) {
        if let Some(max_age) = *self.inner.retention.read() {
            self.forget_older_than(max_age);
        }
    }

    /// If the store is over its `max_rows` cap, evict the lowest-**utility**
    /// rows until back at the cap. Utility folds usage reinforcement into the
    /// importance prior (see [`Memory::utility`]), so a frequently-recalled row
    /// with a modest write-time `importance` outlives a high-`importance` row
    /// that is never used. No-op when no cap is set or already under it.
    fn enforce_cap(&self) {
        let cap = match *self.inner.max_rows.read() {
            Some(c) => c,
            None => return,
        };
        let len_now = self.inner.by_id.read().len();
        if len_now <= cap {
            return;
        }
        let half_life = *self.inner.evict_half_life.read();

        // Snapshot (id, utility) under the read lock, then sort ascending.
        // We drop the read lock before forget() takes the write lock.
        let mut scored: Vec<(u64, f32)> = {
            let by_id = self.inner.by_id.read();
            by_id.iter().map(|m| (m.id, m.utility(half_life))).collect()
        };
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let to_evict = len_now - cap;
        for (id, _score) in scored.into_iter().take(to_evict) {
            self.forget(id);
        }
    }

    /// Rebuild the vector + text indices from the surviving rows, dropping
    /// every tombstone left behind by `forget`/eviction.
    ///
    /// Why this exists: `hnsw_rs` has no in-place delete, so forgotten rows
    /// stay nodes in the navigable graph. `recall` filters them out via
    /// `by_id` (so results are always *correct*), but the deleted nodes are
    /// still traversed during search and burn the candidate budget — recall
    /// *quality* rots in exactly the regions you've deleted from most. Rebuild
    /// is the supported repair: a fresh graph over the survivors, swapped in
    /// atomically, with tantivy rebuilt to match.
    ///
    /// Returns the number of tombstones reclaimed (`indexed - live` before the
    /// rebuild). Cheap when there are none. Takes write locks on both indices
    /// for the duration; concurrent `recall`/`remember` block until it
    /// finishes. Locks are acquired in `remember`'s order (vector → text) so
    /// the two can't deadlock.
    pub fn compact(&self) -> Result<usize> {
        // Acquire the index write locks first (same order remember() uses),
        // then read by_id. Holding both index locks across the rebuild stops
        // a concurrent remember from inserting a row we'd then lose.
        let mut v = self.inner.vector_index.write();
        let mut t = self.inner.text_index.write();

        let before_indexed = v.len();
        let mut survivors_vec: Vec<(u64, Vec<f32>)> = Vec::new();
        let mut survivors_text: Vec<(u64, String)> = Vec::new();
        {
            let by_id = self.inner.by_id.read();
            survivors_vec.reserve(by_id.len());
            survivors_text.reserve(by_id.len());
            match (&self.inner.storage, self.inner.lean) {
                // Lean rows: the text and embedding live only in storage.
                (Some(s), true) => {
                    s.for_each(&mut |id, bytes| {
                        if by_id.contains(id) {
                            let stored = decode_stored(id, bytes, self.inner.dim)?;
                            survivors_vec.push((id, stored.embedding));
                            survivors_text.push((id, stored.text));
                        }
                        Ok(())
                    })?;
                }
                _ => {
                    for m in by_id.iter() {
                        survivors_vec.push((m.id, m.embedding.clone()));
                        survivors_text.push((m.id, m.text.clone()));
                    }
                }
            }
        }
        let live = survivors_vec.len();
        let reclaimed = before_indexed.saturating_sub(live);

        v.rebuild(&survivors_vec)?;
        t.rebuild(&survivors_text)?;

        // Persist the freshly compacted indices when durable, so a later
        // reopen sees the compacted form rather than re-loading tombstones.
        if self.inner.storage.is_some() {
            if let Err(e) = v.dump() {
                tracing::warn!(error = %e, "compact: hnsw dump failed");
            }
            // tantivy already committed inside rebuild(); flush is a no-op.
        }
        drop(v);
        drop(t);

        self.inner
            .compactions_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(live, reclaimed, "memory compaction complete");
        Ok(reclaimed)
    }

    /// Auto-trigger compaction if the tombstone ratio has crossed the
    /// configured threshold. Called at the end of `remember`. No-op when
    /// auto-compaction is disabled or the store is below the size floor.
    fn maybe_auto_compact(&self) {
        let threshold = match *self.inner.auto_compact_ratio.read() {
            Some(t) if t > 0.0 => t,
            _ => return,
        };
        if self.inner.by_id.read().len() < AUTO_COMPACT_MIN_LIVE {
            return;
        }
        if self.tombstone_ratio() >= threshold {
            if let Err(e) = self.compact() {
                tracing::warn!(error = %e, "auto-compaction failed");
            }
        }
    }

    pub fn len(&self) -> usize {
        self.inner.by_id.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Snapshot every memory as a Vec. Order is by id ascending.
    /// Used by the cold-tier exporter; the cost is O(n) clones.
    pub fn all_memories(&self) -> Vec<Memory> {
        let out: Vec<Memory> = self.inner.by_id.read().all();
        if self.inner.lean {
            return out.into_iter().map(|m| self.hydrate(m)).collect();
        }
        out
    }

    /// Stable keyset scan over all memories, ordered by ascending id.
    ///
    /// Returns up to `limit` memories with `id > after`, plus the cursor to
    /// resume from (`None` once the scan is exhausted). Because ids are
    /// monotonic, this is **stable under concurrent inserts**: a new row gets a
    /// higher id and appears at the tail, so paging never skips or repeats a
    /// row already returned. Backed by an ordered range, so each page is
    /// `O(log n + limit)` for full rows (lean rows index by id directly).
    ///
    /// Start a scan with `after = 0`. `limit` is clamped to at least 1.
    pub fn scan(&self, after: u64, limit: usize) -> (Vec<Memory>, Option<u64>) {
        let limit = limit.max(1);
        let (out, next) = {
            let by_id = self.inner.by_id.read();
            let out: Vec<Memory> = by_id
                .iter_after(after)
                .take(limit)
                .map(Cow::into_owned)
                .collect();
            // More rows remain iff this page filled `limit` and at least one id
            // lies beyond the last one returned.
            let next = match out.last() {
                Some(last) if out.len() == limit => {
                    by_id.iter_after(last.id).next().map(|_| last.id)
                }
                _ => None,
            };
            (out, next)
        };
        if self.inner.lean {
            return (out.into_iter().map(|m| self.hydrate(m)).collect(), next);
        }
        (out, next)
    }

    /// Insert a new memory with default metadata (importance `1.0`).
    /// `embedding.len()` must match `self.dim()`.
    pub fn remember(
        &self,
        key: impl Into<String>,
        text: impl Into<String>,
        embedding: Vec<f32>,
    ) -> Result<u64> {
        self.remember_with(key, text, embedding, MemoryMeta::default())
    }

    /// Insert a new memory with caller-supplied [`MemoryMeta`] — importance,
    /// kind, tags, and provenance. The metadata round-trips through `recall`
    /// and (for `importance`) feeds cap-eviction's decay weighting.
    pub fn remember_with(
        &self,
        key: impl Into<String>,
        text: impl Into<String>,
        embedding: Vec<f32>,
        meta: MemoryMeta,
    ) -> Result<u64> {
        let key = key.into();
        let text = text.into();
        let id = {
            let mut n = self.inner.next_id.write();
            let v = *n;
            *n += 1;
            v
        };
        self.inner
            .vector_index
            .write()
            .insert(id, embedding.clone())?;
        self.inner.text_index.write().insert(id, text.clone())?;
        let mem = Memory {
            id,
            key: key.clone(),
            text: text.clone(),
            embedding,
            importance: meta.importance.unwrap_or(1.0),
            created_at_unix_ns: now_unix_ns(),
            kind: meta.kind,
            tags: meta.tags,
            provenance: meta.provenance,
            access_count: 0,
            last_recalled_unix_ns: 0,
        };
        // Write through to durable storage BEFORE inserting into the
        // in-memory cache. If the persistence write fails, we don't
        // want a phantom row in memory.
        if let Some(s) = &self.inner.storage {
            let stored = StoredMemory::from(&mem);
            let bytes = bincode::serialize(&stored)
                .map_err(|e| duxx_core::Error::Storage(format!("encode memory id={id}: {e}")))?;
            s.put(id, &bytes)?;
        }
        let mem = if self.inner.lean {
            mem.into_lean()
        } else {
            mem
        };
        self.inner.by_id.write().insert(mem);
        // Publish a change event. Lossy by design — slow subscribers
        // may miss events. Channel = "memory.<key>", so `PSUBSCRIBE
        // memory.*` filters by user/agent key.
        self.inner.bus.publish(ChangeEvent {
            table: "memory".to_string(),
            key: Some(key.clone()),
            row_id: id,
            kind: ChangeKind::Insert,
        });
        tracing::debug!(id, key = %key, "remembered");
        // Phase 6.2: enforce the optional row cap. Cheap when no cap
        // is configured (single read of an Option<usize>).
        self.enforce_retention();
        self.enforce_cap();
        // P0: if eviction (or prior forgets) left enough tombstones in the
        // graph, rebuild it now so recall quality doesn't rot. No-op unless
        // the tombstone ratio crossed the configured threshold.
        self.maybe_auto_compact();
        Ok(id)
    }

    /// Bulk insert `(key, text, embedding)` items in one call. Assigns a
    /// contiguous id block, builds the vector graph with **parallel** HNSW
    /// insertion, and commits the text index **once** — far faster than a loop
    /// of [`MemoryStore::remember`] for initial loads and rebuilds. Returns the
    /// assigned ids in input order.
    pub fn remember_batch(&self, items: Vec<(String, String, Vec<f32>)>) -> Result<Vec<u64>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        for (_, _, emb) in &items {
            if emb.len() != self.inner.dim {
                return Err(duxx_core::Error::Storage(format!(
                    "embedding has dim {} but store expects {}",
                    emb.len(),
                    self.inner.dim
                )));
            }
        }
        // Reserve a contiguous id block.
        let start = {
            let mut n = self.inner.next_id.write();
            let s = *n;
            *n += items.len() as u64;
            s
        };
        let ids: Vec<u64> = (0..items.len() as u64).map(|i| start + i).collect();
        let now = now_unix_ns();
        let mems: Vec<Memory> = ids
            .iter()
            .zip(items)
            .map(|(id, (key, text, emb))| Memory {
                id: *id,
                key,
                text,
                embedding: emb,
                importance: 1.0,
                created_at_unix_ns: now,
                kind: None,
                tags: Vec::new(),
                provenance: None,
                access_count: 0,
                last_recalled_unix_ns: 0,
            })
            .collect();

        // 1. Durable storage first (so a failure leaves no phantom index rows).
        if let Some(s) = &self.inner.storage {
            for m in &mems {
                let bytes = bincode::serialize(&StoredMemory::from(m)).map_err(|e| {
                    duxx_core::Error::Storage(format!("encode memory id={}: {e}", m.id))
                })?;
                s.put(m.id, &bytes)?;
            }
        }
        // 2. Indices — parallel HNSW + single tantivy commit.
        let vec_items: Vec<(u64, Vec<f32>)> =
            mems.iter().map(|m| (m.id, m.embedding.clone())).collect();
        let text_items: Vec<(u64, String)> = mems.iter().map(|m| (m.id, m.text.clone())).collect();
        self.inner.vector_index.write().insert_batch(&vec_items)?;
        self.inner.text_index.write().insert_batch(&text_items)?;
        // 3. In-memory cache + change events.
        {
            let mut by_id = self.inner.by_id.write();
            for m in &mems {
                let m = m.clone();
                by_id.insert(if self.inner.lean { m.into_lean() } else { m });
            }
        }
        for m in &mems {
            self.inner.bus.publish(ChangeEvent {
                table: "memory".to_string(),
                key: Some(m.key.clone()),
                row_id: m.id,
                kind: ChangeKind::Insert,
            });
        }
        self.enforce_retention();
        self.enforce_cap();
        self.maybe_auto_compact();
        Ok(ids)
    }

    /// Like [`MemoryStore::remember`], but **idempotent** on `idem_key`: a
    /// repeat call with the same key within the TTL returns the id of the
    /// original insert instead of creating a duplicate. Lets clients retry a
    /// write after a network blip without double-inserting.
    ///
    /// The check-and-insert is serialized under the idempotency lock, so two
    /// concurrent calls with the same key still produce exactly one row.
    pub fn remember_idempotent(
        &self,
        key: impl Into<String>,
        text: impl Into<String>,
        embedding: Vec<f32>,
        idem_key: impl Into<String>,
    ) -> Result<u64> {
        let idem_key = idem_key.into();
        let ttl_ns = self.inner.idempotency_ttl.read().as_nanos();
        // Held across the check + insert so concurrent retries can't race.
        let mut cache = self.inner.idempotency.write();
        if let Some((id, ts)) = cache.get(&idem_key) {
            if now_unix_ns().saturating_sub(*ts) < ttl_ns {
                return Ok(*id);
            }
        }
        let id = self.remember(key, text, embedding)?;
        if cache.len() >= IDEMPOTENCY_SOFT_CAP {
            let now = now_unix_ns();
            cache.retain(|_, (_, ts)| now.saturating_sub(*ts) < ttl_ns);
        }
        cache.insert(idem_key, (id, now_unix_ns()));
        Ok(id)
    }

    /// Set the idempotency-key TTL (default [`DEFAULT_IDEMPOTENCY_TTL`]).
    pub fn set_idempotency_ttl(&self, ttl: Duration) {
        *self.inner.idempotency_ttl.write() = ttl;
    }

    /// Whether this store has a durable backing.
    pub fn is_persistent(&self) -> bool {
        self.inner.storage.is_some()
    }

    /// Open a fully-persistent store rooted at `dir`. Three artifacts
    /// share the directory:
    ///
    /// - `<dir>/store.redb`  — row store (redb)
    /// - `<dir>/tantivy/`    — disk-backed BM25 index
    /// - `<dir>/hnsw/`       — HNSW dump + id-map sidecar
    ///
    /// Reopening an existing dir after a graceful shutdown skips the
    /// expensive HNSW + tantivy rebuild — both indices come back ready
    /// to query in milliseconds. After a hard kill / panic-abort the
    /// HNSW dump may be missing or stale; we detect that by comparing
    /// `vector_index.len()` to the row count and rebuild from the row
    /// store when they disagree.
    #[cfg(feature = "redb-store")]
    pub fn open_at(dim: usize, capacity: usize, dir: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::open_at_opts(dim, capacity, dir, lean_rows_from_env())
    }

    /// [`MemoryStore::open_at`] with lean rows chosen explicitly instead of
    /// from `DUXX_LEAN_ROWS`. Rows are streamed from the row store one at a
    /// time, so opening never holds a second copy of every row in memory.
    #[cfg(feature = "redb-store")]
    pub fn open_at_opts(
        dim: usize,
        capacity: usize,
        dir: impl AsRef<std::path::Path>,
        lean: bool,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)
            .map_err(|e| duxx_core::Error::Storage(format!("create memory dir {dir:?}: {e}")))?;

        // 1. Open the three on-disk artifacts.
        let storage: Arc<dyn Storage> =
            Arc::new(duxx_storage::RedbStorage::open(dir.join("store.redb"))?);
        let text_index = TextIndex::open(dir.join("tantivy"))?;
        let vector_index =
            VectorIndex::open_kind(dim, capacity, dir.join("hnsw"), VectorKind::from_env())?;

        // 2. Bring each index in line with the row store, never by adding
        //    rows it already holds (that duplicated every row on each
        //    restart after a hard kill).
        //    - Vectors: keep the loaded graph and insert only the rows it is
        //      missing (rows written after the last dump, or every row when
        //      there is no dump). Nodes whose row is gone are harmless:
        //      recall drops ids that are not in `by_id`.
        //    - Text: tantivy cannot be checked row by row cheaply, so when
        //      its document count differs from the row count it is cleared
        //      and reloaded, committing in large batches.
        let row_count = storage.len()?;
        let mut text_index = text_index;
        let mut vector_index = vector_index;
        let have_vector = vector_index.ids();
        let text_count = text_index.len();
        let rebuild_text = text_count != row_count;
        if rebuild_text {
            text_index.rebuild(&[])?;
            text_index.set_commit_every(BULK_TEXT_COMMIT_EVERY);
        }

        // 3. Walk the row store once: rebuild `by_id` (never persisted on its
        //    own) and fill whatever step 2 found missing.
        let mut by_id = RowMap::new(lean, row_count);
        let mut max_id = 0u64;
        let mut vectors_added = 0usize;
        storage.for_each(&mut |id, bytes| {
            let stored = decode_stored(id, bytes, dim)?;
            if !have_vector.contains(&id) {
                vector_index.insert(id, stored.embedding.clone())?;
                vectors_added += 1;
            }
            if rebuild_text {
                text_index.insert(id, stored.text.clone())?;
            }
            let mem = Memory::from_stored(id, stored);
            by_id.insert(if lean { mem.into_lean() } else { mem });
            max_id = max_id.max(id);
            Ok(())
        })?;
        drop(have_vector);
        if rebuild_text {
            text_index.flush()?;
            text_index.set_commit_every(duxx_index::text::DEFAULT_COMMIT_EVERY);
        }
        tracing::info!(
            rows = row_count,
            vectors_loaded = vector_index.len() - vectors_added,
            vectors_added,
            text_docs_before = text_count,
            text_rebuilt = rebuild_text,
            lean,
            "opened memory store"
        );

        let inner = Arc::new(Self::persistent_inner(
            dim,
            by_id,
            vector_index,
            text_index,
            max_id + 1,
            storage,
            lean,
        ));
        Ok(MemoryStore { inner })
    }

    /// Hybrid recall (vector + BM25, RRF-fused) over the memories stored under `key`.
    pub fn recall(
        &self,
        key: &str,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
    ) -> Result<Vec<MemoryHit>> {
        let out = self.recall_raw(key, query_text, query_vec, k)?;
        self.reinforce(out.iter().map(|h| h.memory.id));
        Ok(out)
    }

    /// [`MemoryStore::recall`] without the usage bump: same rows, order and
    /// scores, scoped to `key` in the same way, but nothing in the store
    /// changes. For callers whose reads must not influence retention.
    pub fn recall_readonly(
        &self,
        key: &str,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
    ) -> Result<Vec<MemoryHit>> {
        self.recall_raw(key, query_text, query_vec, k)
    }

    /// Hybrid recall without usage reinforcement — the shared core of
    /// [`recall`] and [`recall_decayed`] so a reranked call reinforces the
    /// final `k` rows exactly once, not its wider candidate set.
    fn recall_raw(
        &self,
        key: &str,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
    ) -> Result<Vec<MemoryHit>> {
        self.recall_core(Some(key), query_text, query_vec, k, None)
    }

    /// Hybrid recall across every key, for callers that own the whole store
    /// (such as the document store, which uses one key per document).
    pub fn recall_all_keys(
        &self,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
    ) -> Result<Vec<MemoryHit>> {
        let out = self.recall_core(None, query_text, query_vec, k, None)?;
        self.reinforce(out.iter().map(|h| h.memory.id));
        Ok(out)
    }

    /// Shared recall path. `key` and `filter` are enforced on every candidate, so
    /// a caller can never receive another key's rows.
    ///
    /// The indexes are global and return a fixed-size candidate list, which a
    /// small key can be crowded out of. When too few candidates survive, the
    /// vector ranking is redone directly over the rows in scope, so a key with
    /// three memories in a store of millions still finds them. That scan is
    /// O(rows) and only runs for selective scopes.
    fn recall_core(
        &self,
        key: Option<&str>,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
        filter: Option<&RecallFilter>,
    ) -> Result<Vec<MemoryHit>> {
        // Same lock order as `compact`: vector, text, by_id.
        let v = self.inner.vector_index.read();
        let t = self.inner.text_index.read();
        let by_id = self.inner.by_id.read();
        let in_scope = |m: &Memory| {
            if let Some(key) = key {
                if m.key != key {
                    return false;
                }
            }
            if let Some(filter) = filter {
                if !filter.matches(m) {
                    return false;
                }
            }
            true
        };
        let keep = |id: u64| by_id.get(id).is_some_and(|m| in_scope(&m));
        // Plain recall keeps the candidate depth of unscoped hybrid recall.
        let per = if filter.is_some() {
            (k * 8).max(128)
        } else {
            (k * 3).max(32)
        };
        let mut hits: Vec<RecallHit> =
            hybrid_recall_scoped(&v, &t, query_vec, query_text, k, per, &keep)?;
        if hits.len() < k && (key.is_some() || filter.is_some()) {
            let mut ranked: Vec<(u64, f32)> = by_id
                .iter()
                .filter(|m| in_scope(m))
                .filter_map(|m| {
                    if self.inner.lean {
                        // Lean rows hold no embedding: read it back.
                        let stored = self.read_stored(m.id)?;
                        Some((m.id, duxx_index::cosine(query_vec, &stored.embedding)))
                    } else {
                        Some((m.id, duxx_index::cosine(query_vec, &m.embedding)))
                    }
                })
                .collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let text: Vec<(u64, f32)> = t
                .search(query_text, (k * 8).max(128))
                .into_iter()
                .filter(|(id, _)| keep(*id))
                .collect();
            hits = rrf_fuse(vec![ranked, text], DEFAULT_RRF_K, k);
        }
        let mut out = Vec::with_capacity(hits.len());
        for h in hits {
            if let Some(m) = by_id.get(h.id) {
                out.push(MemoryHit {
                    memory: m.into_owned(),
                    score: h.score,
                });
            }
        }
        if self.inner.lean {
            // Read the returned rows' text and embedding back from storage,
            // after letting go of every lock.
            drop(by_id);
            drop(t);
            drop(v);
            out = out
                .into_iter()
                .map(|h| MemoryHit {
                    memory: self.hydrate(h.memory),
                    score: h.score,
                })
                .collect();
        }
        Ok(out)
    }

    /// Record that `ids` were just recalled: bump `access_count` and stamp
    /// `last_recalled_unix_ns`. This is what makes the utility score behavioural
    /// — a row that earns recalls is retained even if its write-time importance
    /// was a low guess. In-memory only (a hot signal, not a durable write), so
    /// it never turns a read into a storage round-trip; counts reset to their
    /// last persisted value (0) on process restart. No-op when disabled via
    /// [`set_reinforce_on_recall`](Self::set_reinforce_on_recall). Takes only a
    /// brief `by_id` write lock and holds no other lock, so it cannot invert
    /// the recall/compact ordering.
    fn reinforce<I: IntoIterator<Item = u64>>(&self, ids: I) {
        if !*self.inner.reinforce_on_recall.read() {
            return;
        }
        let now = now_unix_ns();
        let mut by_id = self.inner.by_id.write();
        for id in ids {
            by_id.update(id, |m| {
                m.access_count = m.access_count.saturating_add(1);
                m.last_recalled_unix_ns = now;
            });
        }
    }

    /// Enable/disable usage reinforcement on recall (default: enabled). Disable
    /// for a strictly read-only recall path with no `by_id` write lock.
    pub fn set_reinforce_on_recall(&self, enabled: bool) {
        *self.inner.reinforce_on_recall.write() = enabled;
    }

    /// Hybrid recall restricted by a structured [`RecallFilter`] over metadata
    /// (kind / tags / time window). The filter is applied **pre-RRF**, so the
    /// returned `k` rows are all matching rather than a top-k trimmed to fewer.
    pub fn recall_filtered(
        &self,
        key: &str,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
        filter: &RecallFilter,
    ) -> Result<Vec<MemoryHit>> {
        let out = self.recall_core(Some(key), query_text, query_vec, k, Some(filter))?;
        self.reinforce(out.iter().map(|h| h.memory.id));
        Ok(out)
    }

    /// Recall with importance-decay reranking.
    ///
    /// First runs hybrid recall, then multiplies each hit's RRF score
    /// by the memory's effective importance (exponential half-life).
    pub fn recall_decayed(
        &self,
        key: &str,
        query_text: &str,
        query_vec: &[f32],
        k: usize,
        half_life: std::time::Duration,
    ) -> Result<Vec<MemoryHit>> {
        let mut hits = self.recall_raw(key, query_text, query_vec, k * 2)?;
        for h in &mut hits {
            h.score *= h.memory.effective_importance(half_life);
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(k);
        self.reinforce(hits.iter().map(|h| h.memory.id));
        Ok(hits)
    }
}

#[cfg(test)]
mod key_scope_tests {
    use super::*;

    const DIM: usize = 8;

    fn vector(seed: u64) -> Vec<f32> {
        (0..DIM)
            .map(|i| ((seed + 1) as f32 * (i + 1) as f32).sin())
            .collect()
    }

    #[test]
    fn recall_never_returns_another_keys_rows() {
        let s = MemoryStore::new(DIM);
        s.remember("alice", "my wallet is blue", vector(1)).unwrap();
        s.remember("bob", "my wallet is red", vector(1)).unwrap();

        let hits = s.recall("alice", "wallet", &vector(1), 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory.key, "alice");
        assert!(s
            .recall("nobody", "wallet", &vector(1), 10)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn filtered_recall_is_scoped_to_the_key_too() {
        let s = MemoryStore::new(DIM);
        s.remember("alice", "my wallet", vector(1)).unwrap();
        s.remember("bob", "my wallet", vector(1)).unwrap();
        let hits = s
            .recall_filtered("bob", "wallet", &vector(1), 10, &RecallFilter::default())
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].memory.key, "bob");
    }

    #[test]
    fn a_small_key_is_found_when_a_large_key_fills_the_candidates() {
        let s = MemoryStore::new(DIM);
        for i in 0..600 {
            s.remember("big", format!("wallet note {i}"), vector(i))
                .unwrap();
        }
        s.remember("small", "unrelated words", vector(9_999))
            .unwrap();

        let hits = s.recall("small", "wallet", &vector(3), 5).unwrap();
        assert_eq!(hits.len(), 1, "the only row in scope must come back");
        assert_eq!(hits[0].memory.key, "small");
    }

    #[test]
    fn recall_readonly_matches_recall_and_records_no_use() {
        let s = MemoryStore::new(DIM);
        for i in 0..40 {
            let key = if i % 2 == 0 { "alice" } else { "bob" };
            s.remember(key, format!("wallet note {i}"), vector(i))
                .unwrap();
        }
        let quiet = s.recall_readonly("alice", "wallet", &vector(3), 5).unwrap();
        assert!(s.all_memories().iter().all(|m| m.access_count == 0));
        let loud = s.recall("alice", "wallet", &vector(3), 5).unwrap();
        let shape = |hits: &[MemoryHit]| -> Vec<(u64, f32)> {
            hits.iter().map(|h| (h.memory.id, h.score)).collect()
        };
        assert_eq!(quiet.len(), 5);
        assert_eq!(shape(&quiet), shape(&loud));
        assert!(quiet.iter().all(|h| h.memory.key == "alice"));
    }

    #[test]
    fn recall_all_keys_spans_keys() {
        let s = MemoryStore::new(DIM);
        s.remember("a", "shared phrase", vector(1)).unwrap();
        s.remember("b", "shared phrase", vector(1)).unwrap();
        assert_eq!(
            s.recall_all_keys("shared", &vector(1), 10).unwrap().len(),
            2
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embed(text: &str, dim: usize) -> Vec<f32> {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut v = vec![0.0f32; dim];
        for w in text.to_lowercase().split_whitespace() {
            let mut h = DefaultHasher::new();
            w.hash(&mut h);
            let b = (h.finish() as usize) % dim;
            v[b] += 1.0;
        }
        let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in &mut v {
            *x /= n;
        }
        v
    }

    #[test]
    fn recall_filtered_returns_only_matching() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        for i in 0..10 {
            s.remember_with(
                "u",
                format!("refund topic {i}"),
                embed("refund order", DIM),
                MemoryMeta {
                    kind: Some(if i % 2 == 0 { "semantic" } else { "episodic" }.into()),
                    tags: vec![if i < 5 { "billing" } else { "support" }.into()],
                    ..Default::default()
                },
            )
            .unwrap();
        }
        // kind filter -> only semantic.
        let f = RecallFilter {
            kind: Some("semantic".into()),
            ..Default::default()
        };
        let hits = s
            .recall_filtered("u", "refund", &embed("refund", DIM), 10, &f)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits
            .iter()
            .all(|h| h.memory.kind.as_deref() == Some("semantic")));
        // tag filter -> only billing.
        let f = RecallFilter {
            tags_any: vec!["billing".into()],
            ..Default::default()
        };
        let hits = s
            .recall_filtered("u", "refund", &embed("refund", DIM), 10, &f)
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits
            .iter()
            .all(|h| h.memory.tags.contains(&"billing".to_string())));
    }

    #[test]
    fn metadata_round_trips_through_recall() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        let id = s
            .remember_with(
                "u",
                "important refund note",
                embed("refund order", DIM),
                MemoryMeta {
                    importance: Some(5.0),
                    kind: Some("semantic".into()),
                    tags: vec!["billing".into(), "refund".into()],
                    provenance: Some("crm:123".into()),
                },
            )
            .unwrap();
        let hits = s.recall("u", "refund", &embed("refund", DIM), 5).unwrap();
        let hit = hits.iter().find(|h| h.memory.id == id).expect("recalled");
        assert_eq!(hit.memory.importance, 5.0);
        assert_eq!(hit.memory.kind.as_deref(), Some("semantic"));
        assert_eq!(hit.memory.tags, vec!["billing", "refund"]);
        assert_eq!(hit.memory.provenance.as_deref(), Some("crm:123"));
    }

    #[test]
    fn caller_importance_protects_from_eviction() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        s.set_max_rows(Some(2));
        s.set_eviction_half_life(std::time::Duration::from_secs(3600));
        let vip = s
            .remember_with(
                "u",
                "vip",
                embed("vip", DIM),
                MemoryMeta {
                    importance: Some(100.0),
                    ..Default::default()
                },
            )
            .unwrap();
        s.remember("u", "low1", embed("low1", DIM)).unwrap();
        s.remember("u", "low2", embed("low2", DIM)).unwrap(); // triggers eviction
        assert_eq!(s.len(), 2);
        assert!(
            s.inner.by_id.read().contains(vip),
            "high-importance memory must survive eviction"
        );
    }

    #[test]
    fn usage_reinforced_memory_survives_over_unused_high_importance() {
        // The write-time importance guess self-corrects: a modest-importance
        // row that gets recalled repeatedly outranks a high-importance row that
        // is never actually used, so eviction keeps what the agent relies on.
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        s.set_eviction_half_life(std::time::Duration::from_secs(3600));
        // Cap of 1: the next insert forces exactly one eviction (lowest utility).
        s.set_max_rows(Some(1));

        // A modest-importance "workhorse" (importance defaults to 1.0)...
        let workhorse = s
            .remember("u", "workhorse note", embed("workhorse", DIM))
            .unwrap();
        // ...that the agent recalls again and again — each recall reinforces it.
        for _ in 0..10 {
            let hits = s
                .recall("u", "workhorse", &embed("workhorse", DIM), 5)
                .unwrap();
            assert!(hits.iter().any(|h| h.memory.id == workhorse));
        }

        // A high-importance memory that is never recalled. Inserting it trips
        // the cap, so the lowest-utility row is evicted on the spot.
        let vip = s
            .remember_with(
                "u",
                "vip note",
                embed("vip", DIM),
                MemoryMeta {
                    importance: Some(5.0),
                    ..Default::default()
                },
            )
            .unwrap();

        let live = s.inner.by_id.read();
        assert!(
            live.contains(workhorse),
            "a low-importance memory recalled many times must survive eviction"
        );
        assert!(
            !live.contains(vip),
            "a high-importance memory never recalled must be the one evicted"
        );
        assert!(
            live.get(workhorse).unwrap().access_count >= 10,
            "recalls must be recorded as usage"
        );
    }

    #[test]
    fn reinforcement_can_be_disabled() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        s.set_reinforce_on_recall(false);
        let id = s.remember("u", "note", embed("note", DIM)).unwrap();
        for _ in 0..5 {
            s.recall("u", "note", &embed("note", DIM), 5).unwrap();
        }
        assert_eq!(
            s.inner.by_id.read().get(id).unwrap().access_count,
            0,
            "disabled reinforcement must not mutate usage"
        );
    }

    #[test]
    fn forget_by_key_erases_and_compaction_reclaims() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        s.set_auto_compact_ratio(None);
        for i in 0..10 {
            s.remember(
                "alice",
                format!("alice note {i}"),
                embed(&format!("a{i}"), DIM),
            )
            .unwrap();
        }
        for i in 0..5 {
            s.remember("bob", format!("bob note {i}"), embed(&format!("b{i}"), DIM))
                .unwrap();
        }
        assert_eq!(s.len(), 15);

        // Erase everything for subject "alice".
        let erased = s.forget_by_key("alice");
        assert_eq!(erased, 10);
        assert_eq!(s.len(), 5, "only bob's rows remain");
        // Erased rows can't be recalled even before compaction.
        let hits = s
            .recall("alice", "alice note", &embed("a1", DIM), 10)
            .unwrap();
        assert!(hits.iter().all(|h| h.memory.key != "alice"));

        // Compaction physically reclaims the erased vectors from the graph.
        let reclaimed = s.compact().unwrap();
        assert_eq!(reclaimed, 10, "10 erased vectors reclaimed");
        assert_eq!(s.inner.vector_index.read().len(), 5);
        assert_eq!(s.tombstone_ratio(), 0.0);
    }

    #[test]
    fn retention_purges_expired_rows_on_write() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        // Very short retention so earlier rows are already expired by the time
        // the next write enforces it.
        s.set_retention(Some(std::time::Duration::from_millis(5)));
        s.remember("u", "old", embed("old", DIM)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        s.remember("u", "new", embed("new", DIM)).unwrap();
        // The old row was purged on the second write's retention pass.
        assert_eq!(s.len(), 1);
        // Explicit purge returns a count.
        s.set_retention(None);
        s.remember("u", "another", embed("another", DIM)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(10));
        let purged = s.forget_older_than(std::time::Duration::from_millis(5));
        assert!(purged >= 1);
    }

    #[test]
    fn remember_batch_inserts_contiguously_and_recalls() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        let items: Vec<(String, String, Vec<f32>)> = (0..50)
            .map(|i| {
                let t = format!("note {i} about topic {}", i % 5);
                ("u".to_string(), t.clone(), embed(&t, DIM))
            })
            .collect();
        let ids = s.remember_batch(items).unwrap();
        assert_eq!(ids.len(), 50);
        assert_eq!(s.len(), 50);
        // Contiguous id block.
        assert_eq!(ids, (ids[0]..ids[0] + 50).collect::<Vec<u64>>());
        // A batched row round-trips through recall.
        let hits = s
            .recall(
                "u",
                "note 7 topic 2",
                &embed("note 7 about topic 2", DIM),
                5,
            )
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().any(|h| h.memory.text.contains("note 7")));
    }

    #[test]
    fn scan_pages_all_rows_stably_under_inserts() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        let n: u64 = 25;
        for i in 0..n {
            s.remember("u", format!("m{i}"), embed(&format!("m{i}"), DIM))
                .unwrap();
        }
        let mut seen = Vec::new();
        let mut cursor = 0u64;
        loop {
            let (page, next) = s.scan(cursor, 10);
            for m in &page {
                seen.push(m.id);
            }
            match next {
                Some(c) => {
                    // Insert mid-pagination: must not disrupt the scan.
                    s.remember("u", "late", embed("late", DIM)).unwrap();
                    cursor = c;
                }
                None => break,
            }
        }
        // No id returned twice.
        let mut dedup = seen.clone();
        dedup.sort_unstable();
        dedup.dedup();
        assert_eq!(dedup.len(), seen.len(), "an id was paged twice");
        // Every original row was seen exactly once.
        for id in 1..=n {
            assert!(seen.contains(&id), "missing original id {id}");
        }
        // Exhausted scan returns an empty next cursor.
        let (_, next) = s.scan(u64::MAX - 1, 10);
        assert_eq!(next, None);
    }

    #[test]
    fn remember_idempotent_dedupes_by_key() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        let e = embed("refund order", DIM);

        // Same idempotency key -> one row, same id returned.
        let id1 = s
            .remember_idempotent("u", "I want a refund", e.clone(), "req-abc")
            .unwrap();
        let id2 = s
            .remember_idempotent("u", "I want a refund", e.clone(), "req-abc")
            .unwrap();
        assert_eq!(id1, id2, "retry must return the original id");
        assert_eq!(s.len(), 1, "no duplicate row");

        // A different key inserts a new row.
        let id3 = s
            .remember_idempotent("u", "different note", embed("weather", DIM), "req-xyz")
            .unwrap();
        assert_ne!(id3, id1);
        assert_eq!(s.len(), 2);

        // After the key expires, the same key inserts again.
        s.set_idempotency_ttl(std::time::Duration::from_nanos(1));
        std::thread::sleep(std::time::Duration::from_millis(2));
        let id4 = s
            .remember_idempotent("u", "I want a refund", e, "req-abc")
            .unwrap();
        assert_ne!(id4, id1, "expired key must not dedupe");
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn remember_and_recall_roundtrip() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        s.remember(
            "u1",
            "I want a refund for my order",
            embed("refund order", DIM),
        )
        .unwrap();
        s.remember("u1", "What's the weather?", embed("weather", DIM))
            .unwrap();
        assert_eq!(s.len(), 2);

        let q = "refund";
        let hits = s.recall("u1", q, &embed(q, DIM), 5).unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].memory.text.contains("refund"));
    }

    // -------- Phase 6.2: row cap + importance-based eviction --------

    #[test]
    fn cap_evicts_lowest_effective_importance() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        s.set_max_rows(Some(3));
        // Use a very short half-life so created_at differences dominate
        // and the *oldest* rows look least important.
        s.set_eviction_half_life(std::time::Duration::from_micros(1));

        // Insert 5 rows in chronological order.
        let id_a = s.remember("u1", "alpha", embed("alpha", DIM)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let id_b = s.remember("u1", "beta", embed("beta", DIM)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _id_c = s.remember("u1", "gamma", embed("gamma", DIM)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _id_d = s.remember("u1", "delta", embed("delta", DIM)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _id_e = s.remember("u1", "epsilon", embed("epsilon", DIM)).unwrap();

        // Cap should hold the row count at 3.
        assert_eq!(s.len(), 3, "len should equal the cap");
        assert_eq!(
            s.evictions_total(),
            2,
            "two oldest rows should have been evicted"
        );

        // The first two (oldest -> lowest decayed importance) are gone.
        let by_id = s.inner.by_id.read();
        assert!(!by_id.contains(id_a), "alpha should be evicted");
        assert!(!by_id.contains(id_b), "beta should be evicted");
    }

    #[test]
    fn no_cap_means_unlimited() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        // Default: no cap.
        assert_eq!(s.max_rows(), None);
        for i in 0..50 {
            s.remember("u", format!("msg-{i}"), embed(&format!("m{i}"), DIM))
                .unwrap();
        }
        assert_eq!(s.len(), 50);
        assert_eq!(s.evictions_total(), 0);
    }

    #[test]
    fn evicted_rows_disappear_from_recall() {
        const DIM: usize = 8;
        let s = MemoryStore::new(DIM);
        s.set_max_rows(Some(2));
        s.set_eviction_half_life(std::time::Duration::from_micros(1));

        s.remember("u", "old wallet message", embed("wallet old", DIM))
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        s.remember("u", "newer wallet message", embed("wallet new", DIM))
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        s.remember("u", "third unrelated message", embed("third", DIM))
            .unwrap();

        // The oldest (id=1) should be evicted from `by_id`. recall()
        // filters its results through `by_id`, so even though the
        // HNSW + tantivy indices still reference id=1 internally, it
        // must NOT show up in the response.
        let hits = s.recall("u", "wallet", &embed("wallet", DIM), 10).unwrap();
        for h in &hits {
            assert_ne!(h.memory.id, 1, "evicted row leaked into recall");
        }
    }

    // -------- P0: deletion-safe recall (graph compaction) --------

    #[test]
    fn compact_drops_tombstones_and_preserves_recall() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        s.set_auto_compact_ratio(None); // exercise manual compact in isolation

        let mut ids = Vec::new();
        for i in 0..40 {
            let t = format!("memory number {i} about topic {}", i % 7);
            ids.push(s.remember("u", t.clone(), embed(&t, DIM)).unwrap());
        }
        assert_eq!(s.len(), 40);

        // Forget the first 20.
        for id in ids.iter().take(20) {
            assert!(s.forget(*id));
        }
        assert_eq!(s.len(), 20);
        // The graph still carries all 40 nodes — 20 are tombstones.
        assert_eq!(s.inner.vector_index.read().len(), 40);
        assert!(s.tombstone_ratio() > 0.9, "ratio={}", s.tombstone_ratio());

        let reclaimed = s.compact().unwrap();
        assert_eq!(reclaimed, 20, "20 tombstones reclaimed");
        assert_eq!(
            s.inner.vector_index.read().len(),
            20,
            "graph rebuilt to survivors only"
        );
        assert_eq!(
            s.inner.text_index.read().len(),
            20,
            "tantivy rebuilt to survivors only"
        );
        assert_eq!(s.tombstone_ratio(), 0.0);
        assert_eq!(s.compactions_total(), 1);

        // A survivor is still recallable; no forgotten row can surface.
        let survivor = ids[25];
        let m = s.inner.by_id.read().get(survivor).unwrap().into_owned();
        let hits = s.recall("u", &m.text, &m.embedding, 10).unwrap();
        assert!(
            hits.iter().any(|h| h.memory.id == survivor),
            "survivor must be recallable after compaction"
        );
        for h in &hits {
            assert!(
                !ids[..20].contains(&h.memory.id),
                "forgotten row {} leaked into recall",
                h.memory.id
            );
        }
    }

    /// Acceptance for P0: after forgetting half the corpus and compacting,
    /// recall@10 must be within 3% of a freshly-built index over the same
    /// survivors. We measure *self-recall* (can the store retrieve the exact
    /// document you query it with?) by content, so it's comparable across two
    /// stores that assign different internal ids.
    ///
    /// The vector graph is built with random levels, and now and then a build
    /// misses 3% of the probes by itself (1 of 80 when measured). So this may try again with new
    /// graphs: bad luck does not come three times in a row, while a compaction
    /// that loses results does so every time.
    #[test]
    fn recall_after_churn_within_3pct_of_fresh_survivor_index() {
        let mut tries = Vec::new();
        while tries.len() < 3 {
            let (fresh, compacted) = recall_fresh_and_after_churn();
            if fresh - compacted <= 0.03 {
                return;
            }
            tries.push((fresh, compacted));
        }
        panic!("post-compact recall is over 3% below fresh, (fresh, compacted): {tries:?}");
    }

    /// One measurement for the test above, on newly built stores.
    fn recall_fresh_and_after_churn() -> (f32, f32) {
        const DIM: usize = 32;
        const N: usize = 1_000;
        let topics = [
            "refund order delivery shipping",
            "weather forecast tomorrow rain",
            "login password account security",
            "billing invoice payment receipt",
            "product feature request feedback",
            "support agent chat human",
            "tracking number package status",
            "discount promo coupon sale",
        ];
        let doc = |i: usize| format!("doc {i} about {} item code {}", topics[i % topics.len()], i);

        // Self-recall@k by content: fraction of probes whose own text is in
        // the top-k results when queried with that text + embedding.
        fn self_recall(s: &MemoryStore, probes: &[(String, Vec<f32>)], k: usize) -> f32 {
            let mut hit = 0usize;
            for (text, emb) in probes {
                let hits = s.recall("u", text, emb, k).unwrap();
                if hits.iter().any(|h| &h.memory.text == text) {
                    hit += 1;
                }
            }
            hit as f32 / probes.len() as f32
        }

        // Churned store: insert N, then forget every other row (50%).
        let churned = MemoryStore::with_capacity(DIM, N * 2);
        churned.set_auto_compact_ratio(None); // compact explicitly below
        let mut ids = Vec::with_capacity(N);
        for i in 0..N {
            let t = doc(i);
            ids.push((i, churned.remember("u", t.clone(), embed(&t, DIM)).unwrap()));
        }
        for (i, id) in &ids {
            if i % 2 == 0 {
                churned.forget(*id);
            }
        }
        let survivors: Vec<usize> = ids.iter().map(|(i, _)| *i).filter(|i| i % 2 == 1).collect();
        assert_eq!(churned.len(), survivors.len());

        // Fresh store over exactly the survivors.
        let fresh = MemoryStore::with_capacity(DIM, N * 2);
        fresh.set_auto_compact_ratio(None);
        for i in &survivors {
            let t = doc(*i);
            fresh.remember("u", t.clone(), embed(&t, DIM)).unwrap();
        }

        // Probe set: every survivor, queried by its own text+embedding. (With
        // only 50 probes, two misses were already over the limit.)
        let probes: Vec<(String, Vec<f32>)> = survivors
            .iter()
            .map(|i| {
                let t = doc(*i);
                let e = embed(&t, DIM);
                (t, e)
            })
            .collect();

        let fresh_recall = self_recall(&fresh, &probes, 10);

        // Compact the churned store, then re-measure.
        let reclaimed = churned.compact().unwrap();
        assert_eq!(reclaimed, N - survivors.len(), "half the corpus reclaimed");
        assert_eq!(
            churned.inner.vector_index.read().len(),
            survivors.len(),
            "graph physically rebuilt to survivors only"
        );
        let compacted_recall = self_recall(&churned, &probes, 10);

        (fresh_recall, compacted_recall)
    }

    #[test]
    fn auto_compaction_fires_when_tombstones_exceed_threshold() {
        const DIM: usize = 16;
        let s = MemoryStore::new(DIM);
        s.set_max_rows(Some(100));
        // Near-zero half-life so eviction always drops the oldest row.
        s.set_eviction_half_life(std::time::Duration::from_micros(1));
        s.set_auto_compact_ratio(Some(0.20));

        // 100 fill the cap; the next 30 each evict one, so tombstones build
        // up until the 0.20 ratio trips a rebuild that resets them.
        for i in 0..130 {
            let t = format!("doc {i} topic {}", i % 9);
            s.remember("u", t.clone(), embed(&t, DIM)).unwrap();
        }
        assert_eq!(s.len(), 100, "cap holds the live count");
        assert!(
            s.compactions_total() >= 1,
            "auto-compaction should have fired at the threshold"
        );
        assert!(
            s.tombstone_ratio() < 0.20,
            "ratio should be reset below threshold, got {}",
            s.tombstone_ratio()
        );
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn redb_persistence_across_reopen() {
        const DIM: usize = 8;
        let dir =
            std::env::temp_dir().join(format!("duxx-memory-persist-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("memories.redb");

        // First open: write data.
        {
            let storage: Arc<dyn Storage> =
                Arc::new(duxx_storage::RedbStorage::open(&path).unwrap());
            let store = MemoryStore::with_storage(DIM, 1_000, storage).unwrap();
            store
                .remember("alice", "I lost my wallet", embed("wallet", DIM))
                .unwrap();
            store
                .remember("alice", "Favorite color blue", embed("blue", DIM))
                .unwrap();
            assert_eq!(store.len(), 2);
        }

        // Second open: data should still be there + queryable.
        {
            let storage: Arc<dyn Storage> =
                Arc::new(duxx_storage::RedbStorage::open(&path).unwrap());
            let store = MemoryStore::with_storage(DIM, 1_000, storage).unwrap();
            assert_eq!(store.len(), 2, "data should survive reopen");
            let hits = store
                .recall("alice", "wallet", &embed("wallet", DIM), 5)
                .unwrap();
            assert!(!hits.is_empty());
            assert!(hits[0].memory.text.contains("wallet"));
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn effective_importance_decays() {
        // Half-life 1ms → after a few ms, importance should be near zero.
        let s = MemoryStore::new(8);
        let id = s.remember("u", "test", embed("test", 8)).unwrap();
        let m = s.inner.by_id.read().get(id).unwrap().into_owned();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let eff = m.effective_importance(std::time::Duration::from_millis(1));
        assert!(
            eff < 0.01,
            "effective importance after many half-lives: {eff}"
        );
    }

    #[test]
    fn ancient_memory_decays_to_near_zero() {
        // Manually construct a Memory with a created_at far in the past.
        let m = Memory {
            id: 1,
            key: "u".into(),
            text: "ancient".into(),
            embedding: vec![0.0; 4],
            importance: 1.0,
            created_at_unix_ns: 0, // 1970 — extremely old
            kind: None,
            tags: Vec::new(),
            provenance: None,
            access_count: 0,
            last_recalled_unix_ns: 0,
        };
        let eff = m.effective_importance(std::time::Duration::from_secs(60 * 60));
        assert!(eff < 1e-10, "expected near-zero decay, got {eff}");
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn open_at_persists_indices_across_restart() {
        const DIM: usize = 4;
        let dir = std::env::temp_dir().join(format!("duxx-open-at-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        // First open: write 3 memories.
        {
            let store = MemoryStore::open_at(DIM, 1_000, &dir).unwrap();
            store
                .remember(
                    "alice",
                    "I lost my wallet at the cafe",
                    embed("wallet", DIM),
                )
                .unwrap();
            store
                .remember("alice", "Favorite color is blue", embed("blue", DIM))
                .unwrap();
            store
                .remember("bob", "Tracking number DX-002341", embed("tracking", DIM))
                .unwrap();
            assert_eq!(store.len(), 3);
        } // graceful drop -> dumps HNSW + commits tantivy

        // Second open: indices should be ready immediately, no rebuild.
        {
            let store = MemoryStore::open_at(DIM, 1_000, &dir).unwrap();
            assert_eq!(store.len(), 3, "row count should match");
            // Both indices loaded from disk, no rebuild path.
            assert_eq!(
                store.inner.vector_index.read().len(),
                3,
                "hnsw should be loaded"
            );
            assert_eq!(
                store.inner.text_index.read().len(),
                3,
                "tantivy should be loaded"
            );
            // Recall still works.
            let hits = store
                .recall("alice", "wallet", &embed("wallet", DIM), 5)
                .unwrap();
            assert!(!hits.is_empty());
            assert!(hits[0].memory.text.contains("wallet"));
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Every row in `by_id` is lean (no text, no embedding).
    fn all_rows_lean(s: &MemoryStore) -> bool {
        s.inner
            .by_id
            .read()
            .all()
            .iter()
            .all(|m| m.text.is_empty() && m.embedding.is_empty())
    }

    const LEAN_TEXTS: [&str; 6] = [
        "I lost my wallet at the cafe",
        "Favorite color is blue",
        "Tracking number DX-002341",
        "The train to Pune leaves at nine",
        "Monsoon rainfall in Kerala this week",
        "Railway recruitment results announced",
    ];

    #[cfg(feature = "redb-store")]
    #[test]
    fn lean_open_at_keeps_text_on_disk_and_recall_returns_full_rows() {
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-lean-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        {
            let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, true).unwrap();
            assert!(store.is_lean());
            for t in LEAN_TEXTS {
                store.remember("web", t, embed(t, DIM)).unwrap();
            }
            assert_eq!(store.len(), LEAN_TEXTS.len());
            assert!(all_rows_lean(&store), "rows in memory must be lean");
            let hits = store
                .recall("web", "wallet", &embed("lost my wallet", DIM), 3)
                .unwrap();
            assert!(!hits.is_empty());
            assert_eq!(hits[0].memory.text, "I lost my wallet at the cafe");
            assert_eq!(hits[0].memory.embedding.len(), DIM);
            assert!(all_rows_lean(&store), "recall must not fill rows back in");
        }

        // Reopen lean: the same answers, still lean.
        {
            let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, true).unwrap();
            assert_eq!(store.len(), LEAN_TEXTS.len());
            assert!(all_rows_lean(&store));
            let hits = store
                .recall("web", "monsoon", &embed("monsoon rainfall", DIM), 3)
                .unwrap();
            assert_eq!(hits[0].memory.text, "Monsoon rainfall in Kerala this week");
            let all = store.all_memories();
            assert_eq!(all.len(), LEAN_TEXTS.len());
            assert!(all
                .iter()
                .all(|m| !m.text.is_empty() && m.embedding.len() == DIM));
        }

        // The same directory opens normally too: lean is a memory layout, not a file format.
        {
            let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, false).unwrap();
            assert!(!store.is_lean());
            assert!(store
                .inner
                .by_id
                .read()
                .all()
                .iter()
                .all(|m| !m.text.is_empty() && m.embedding.len() == DIM));
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn lean_and_full_rank_identically() {
        // The same directory (same HNSW dump, same tantivy index) opened in full
        // mode and in lean mode must return the same rows with the same scores.
        // Rows with equal scores come back in no fixed order (the fusion step
        // does not break ties), so both sides are ordered by score, then id.
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-lean-rank-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let queries = ["wallet cafe", "train Pune", "railway results", "blue"];
        type Row = (u64, String, usize, f32);
        let summary = |s: &MemoryStore, q: &str| -> Vec<Row> {
            let mut rows: Vec<Row> = s
                .recall("web", q, &embed(q, DIM), 10)
                .unwrap()
                .into_iter()
                .map(|h| {
                    (
                        h.memory.id,
                        h.memory.text,
                        h.memory.embedding.len(),
                        h.score,
                    )
                })
                .collect();
            rows.sort_by(|a, b| {
                b.3.partial_cmp(&a.3)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            rows
        };
        let full_results: Vec<Vec<Row>> = {
            let full = MemoryStore::open_at_opts(DIM, 1_000, &dir, false).unwrap();
            for i in 0..40 {
                let t = format!("{} note {i}", LEAN_TEXTS[i % LEAN_TEXTS.len()]);
                full.remember("web", t.clone(), embed(&t, DIM)).unwrap();
            }
            drop(full); // graceful: dumps HNSW, commits tantivy
            let full = MemoryStore::open_at_opts(DIM, 1_000, &dir, false).unwrap();
            queries.iter().map(|q| summary(&full, q)).collect()
        };
        let lean = MemoryStore::open_at_opts(DIM, 1_000, &dir, true).unwrap();
        for (q, expected) in queries.iter().zip(full_results) {
            assert!(!expected.is_empty());
            assert_eq!(
                summary(&lean, q),
                expected,
                "ranking or rows changed for {q}"
            );
        }
        drop(lean);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn lean_compact_rebuilds_from_storage() {
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-lean-compact-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, true).unwrap();
        store.set_auto_compact_ratio(None);
        let mut ids = Vec::new();
        for i in 0..80 {
            let t = format!("{} item {i}", LEAN_TEXTS[i % LEAN_TEXTS.len()]);
            ids.push(store.remember("web", t.clone(), embed(&t, DIM)).unwrap());
        }
        for id in ids.iter().take(30) {
            assert!(store.forget(*id));
        }
        let reclaimed = store.compact().unwrap();
        assert_eq!(reclaimed, 30);
        assert_eq!(store.inner.vector_index.read().len(), 50);
        assert!(all_rows_lean(&store));
        let hits = store
            .recall(
                "web",
                "railway",
                &embed("Railway recruitment results announced", DIM),
                5,
            )
            .unwrap();
        assert!(!hits.is_empty());
        assert!(hits.iter().all(|h| !h.memory.text.is_empty()));
        assert!(hits.iter().all(|h| !ids[..30].contains(&h.memory.id)));
        drop(store);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn lean_with_storage_roundtrip() {
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-lean-ws-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.redb");
        {
            let storage: Arc<dyn Storage> =
                Arc::new(duxx_storage::RedbStorage::open(&path).unwrap());
            let store = MemoryStore::with_storage_opts(DIM, 1_000, storage, true).unwrap();
            for t in LEAN_TEXTS {
                store.remember("web", t, embed(t, DIM)).unwrap();
            }
            assert!(all_rows_lean(&store));
        }
        {
            let storage: Arc<dyn Storage> =
                Arc::new(duxx_storage::RedbStorage::open(&path).unwrap());
            let store = MemoryStore::with_storage_opts(DIM, 1_000, storage, true).unwrap();
            assert_eq!(store.len(), LEAN_TEXTS.len());
            assert!(all_rows_lean(&store));
            let hits = store
                .recall(
                    "web",
                    "tracking",
                    &embed("Tracking number DX-002341", DIM),
                    3,
                )
                .unwrap();
            assert_eq!(hits[0].memory.text, "Tracking number DX-002341");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn open_at_clears_a_text_index_that_does_not_match_the_rows() {
        // A hard kill used to leave tantivy with more documents than rows, and
        // every later open re-added every row on top. Now a mismatched text
        // index is cleared and reloaded, and the vector graph is left alone.
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-text-dupes-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        {
            let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, false).unwrap();
            for t in LEAN_TEXTS {
                store.remember("web", t, embed(t, DIM)).unwrap();
            }
        }
        // Simulate the old duplication: every row indexed twice.
        {
            let mut t = TextIndex::open(dir.join("tantivy")).unwrap();
            for (i, text) in LEAN_TEXTS.iter().enumerate() {
                t.insert(i as u64 + 1, text.to_string()).unwrap();
            }
            t.flush().unwrap();
            assert_eq!(t.len(), LEAN_TEXTS.len() * 2);
        }
        let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, true).unwrap();
        assert_eq!(store.inner.text_index.read().len(), LEAN_TEXTS.len());
        assert_eq!(store.inner.vector_index.read().len(), LEAN_TEXTS.len());
        let hits = store
            .recall("web", "wallet", &embed("lost my wallet", DIM), 3)
            .unwrap();
        assert_eq!(hits[0].memory.text, "I lost my wallet at the cafe");
        drop(store);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn open_at_adds_only_the_vectors_a_dump_is_missing() {
        // Rows written after the last HNSW dump (a hard kill) are added on
        // open; rows the dump already holds are not inserted again.
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-vec-missing-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        {
            let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, false).unwrap();
            for t in LEAN_TEXTS {
                store.remember("web", t, embed(t, DIM)).unwrap();
            }
        } // graceful: the dump holds every row so far
        let late = "Late row written after the dump";
        {
            let s = duxx_storage::RedbStorage::open(dir.join("store.redb")).unwrap();
            let row = StoredMemory {
                id: 100,
                key: "web".into(),
                text: late.into(),
                embedding: embed(late, DIM),
                importance: 1.0,
                created_at_unix_ns: 1,
                kind: None,
                tags: Vec::new(),
                provenance: None,
                access_count: 0,
                last_recalled_unix_ns: 0,
            };
            s.put(100, &bincode::serialize(&row).unwrap()).unwrap();
        }
        let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, false).unwrap();
        assert_eq!(store.len(), LEAN_TEXTS.len() + 1);
        assert_eq!(
            store.inner.vector_index.read().len(),
            LEAN_TEXTS.len() + 1,
            "one vector added, none duplicated"
        );
        assert_eq!(store.inner.text_index.read().len(), LEAN_TEXTS.len() + 1);
        let hits = store
            .recall("web", "late row", &embed(late, DIM), 3)
            .unwrap();
        assert_eq!(hits[0].memory.id, 100);
        drop(store);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn in_memory_store_is_never_lean() {
        let s = MemoryStore::new(8);
        assert!(!s.is_lean());
        s.remember("u", "kept in full", embed("kept", 8)).unwrap();
        assert!(!all_rows_lean(&s));
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn lean_rows_keep_scope_filters_scan_and_reinforcement() {
        // The master-only paths (key scope, metadata filters, keyset scan,
        // usage reinforcement) must behave the same with lean rows.
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-lean-scope-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, true).unwrap();
        for i in 0..30 {
            let t = format!("{} other {i}", LEAN_TEXTS[i % LEAN_TEXTS.len()]);
            store.remember("other", t.clone(), embed(&t, DIM)).unwrap();
        }
        let mine = store
            .remember_with(
                "mine",
                "Tracking number DX-002341",
                embed("Tracking number DX-002341", DIM),
                MemoryMeta {
                    kind: Some("fact".into()),
                    tags: vec!["shipping".into()],
                    provenance: Some("ticket-7".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        let hits = store
            .recall(
                "mine",
                "tracking",
                &embed("Tracking number DX-002341", DIM),
                5,
            )
            .unwrap();
        assert_eq!(hits.len(), 1, "only the key's own row");
        assert_eq!(hits[0].memory.id, mine);
        assert_eq!(hits[0].memory.text, "Tracking number DX-002341");
        assert_eq!(hits[0].memory.embedding.len(), DIM);
        assert_eq!(hits[0].memory.kind.as_deref(), Some("fact"));
        assert_eq!(hits[0].memory.provenance.as_deref(), Some("ticket-7"));
        assert_eq!(
            store.inner.by_id.read().get(mine).unwrap().access_count,
            1,
            "recall reinforces lean rows"
        );
        let filtered = store
            .recall_filtered(
                "mine",
                "tracking",
                &embed("Tracking number DX-002341", DIM),
                5,
                &RecallFilter {
                    tags_any: vec!["shipping".into()],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(filtered.len(), 1);
        let (page, next) = store.scan(0, 10);
        assert_eq!(page.len(), 10);
        assert!(page.iter().all(|m| !m.text.is_empty()));
        assert!(next.is_some());
        assert!(all_rows_lean(&store));
        drop(store);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn decode_row_reads_every_layout() {
        let emb = embed("legacy", 8);
        let v1 = StoredMemoryV1 {
            id: 7,
            key: "u".into(),
            text: "written by 0.4".into(),
            embedding: emb.clone(),
            importance: 0.5,
            created_at_unix_ns: 42,
        };
        let row = decode_row(&bincode::serialize(&v1).unwrap()).unwrap();
        assert_eq!(
            (row.id, row.text.as_str(), row.created_at_unix_ns),
            (7, "written by 0.4", 42)
        );
        assert!(row.kind.is_none() && row.tags.is_empty() && row.access_count == 0);

        let v0 = StoredMemoryV0 {
            id: 3,
            key: "u".into(),
            text: "older still".into(),
            embedding: emb.clone(),
            importance: 1.0,
        };
        let row = decode_row(&bincode::serialize(&v0).unwrap()).unwrap();
        assert_eq!((row.id, row.created_at_unix_ns), (3, 0));

        let current = StoredMemory {
            id: 9,
            key: "u".into(),
            text: "current".into(),
            embedding: emb,
            importance: 0.25,
            created_at_unix_ns: 5,
            kind: Some("fact".into()),
            tags: vec!["t".into()],
            provenance: Some("p".into()),
            access_count: 4,
            last_recalled_unix_ns: 6,
        };
        let row = decode_row(&bincode::serialize(&current).unwrap()).unwrap();
        assert_eq!(row.kind.as_deref(), Some("fact"));
        assert_eq!((row.access_count, row.last_recalled_unix_ns), (4, 6));
        assert!(decode_row(b"").is_err());
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn a_store_written_by_0_4_opens_and_recalls() {
        // Rows in the 0.4.x layout, written straight to the row store, as an
        // upgraded server would find them.
        const DIM: usize = 16;
        let dir = std::env::temp_dir().join(format!("duxx-v04-rows-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        {
            let s = duxx_storage::RedbStorage::open(dir.join("store.redb")).unwrap();
            for (i, t) in LEAN_TEXTS.iter().enumerate() {
                let id = i as u64 + 1;
                let row = StoredMemoryV1 {
                    id,
                    key: "web".into(),
                    text: t.to_string(),
                    embedding: embed(t, DIM),
                    importance: 1.0,
                    created_at_unix_ns: 1_700_000_000_000_000_000,
                };
                s.put(id, &bincode::serialize(&row).unwrap()).unwrap();
            }
        }
        for lean in [false, true] {
            let store = MemoryStore::open_at_opts(DIM, 1_000, &dir, lean).unwrap();
            assert_eq!(store.len(), LEAN_TEXTS.len());
            let hits = store
                .recall("web", "wallet", &embed("lost my wallet", DIM), 3)
                .unwrap();
            assert_eq!(
                hits[0].memory.text, "I lost my wallet at the cafe",
                "lean={lean}"
            );
            // New rows are written in the current layout beside the old ones.
            let id = store
                .remember("web", "added after the upgrade", embed("upgrade", DIM))
                .unwrap();
            assert!(store.forget(id));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(feature = "redb-store")]
    #[test]
    fn decay_continues_across_restart() {
        // Insert a memory, persist it. Reopen. Verify the loaded
        // memory's created_at_unix_ns matches the original (i.e. the
        // age grew across the reopen, didn't reset).
        const DIM: usize = 4;
        let dir = std::env::temp_dir().join(format!("duxx-decay-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("decay.redb");

        let original_ts: u128;
        let id: u64;
        {
            let storage: Arc<dyn Storage> =
                Arc::new(duxx_storage::RedbStorage::open(&path).unwrap());
            let store = MemoryStore::with_storage(DIM, 1_000, storage).unwrap();
            id = store
                .remember("u", "remembered_long_ago", embed("ancient", DIM))
                .unwrap();
            let m = store.inner.by_id.read().get(id).unwrap().into_owned();
            original_ts = m.created_at_unix_ns;
            assert!(original_ts > 0);
        }

        // Wait at least 1 ms so age > 0 across restart.
        std::thread::sleep(std::time::Duration::from_millis(2));

        {
            let storage: Arc<dyn Storage> =
                Arc::new(duxx_storage::RedbStorage::open(&path).unwrap());
            let store = MemoryStore::with_storage(DIM, 1_000, storage).unwrap();
            let m = store.inner.by_id.read().get(id).unwrap().into_owned();
            assert_eq!(
                m.created_at_unix_ns, original_ts,
                "timestamp must be preserved across restart"
            );
            // Now decay a millisecond-half-life: should be very small.
            let eff = m.effective_importance(std::time::Duration::from_millis(1));
            assert!(eff < 1.0, "should have aged, got eff={eff}");
        }

        std::fs::remove_dir_all(&dir).ok();
    }
}
