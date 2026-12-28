use crate::catalog::{Catalogs, RegisteredTable, Registry, View, Visible, CATALOG};
use crate::memory::{self, Budget};
use crate::name::DEFAULT_SCHEMA;
use crate::parquet::{Parquet, Predicates};
use crate::pool::{SharedPool, TryPool};
use crate::query::{CancelHandle, Message, Query, Running, Stop};
use crate::rows::{RowSource, Rows};
use crate::search::{SearchFunction, SearchSource, SEARCH};
use crate::store::{ReadOnlyStore, TableStores, SCHEME};
use crate::{statement, time, AccessPolicy, AllowAll, Error, Name, Result};
use arrow::array::{ArrayRef, StringArray};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use datafusion::catalog::TableProvider;
use datafusion::common::tree_node::TreeNode;
use datafusion::datasource::empty::EmptyTable;
use datafusion::datasource::file_format::parquet::transform_schema_to_view;
use datafusion::datasource::listing::{
    ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
};
use datafusion::datasource::ViewTable;
use datafusion::error::DataFusionError;
use datafusion::execution::cache::cache_manager::FileStatisticsCache;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::object_store::ObjectStoreRegistry;
use datafusion::execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder};
use datafusion::execution::{FunctionRegistry, SessionState, SessionStateBuilder, TaskContext};
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::sorts::sort::SortExec;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{execute_stream, ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::SessionConfig;
use datafusion::sql::parser::Statement;
use futures::StreamExt;
use object_store::local::LocalFileSystem;
use object_store::path::Path as StorePath;
use std::collections::{BTreeSet, HashSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use url::Url;

/// What an engine may use.
#[derive(Debug, Clone)]
pub struct Limits {
    /// Memory for sorting, grouping, joining, search results and values that
    /// functions build, shared by all running queries. A query that needs more
    /// fails with [`Error::MemoryLimit`]. File buffers, cached file footers
    /// and many small values come on top.
    ///
    /// Also sets the widest literal, and the widest value that can enter a
    /// join: this divided by 8192, so 128 KiB by default.
    pub memory_bytes: usize,
    /// Threads that compute, shared by all running queries. File reads and
    /// searches wait on a second set of the same size.
    pub threads: usize,
    /// Queries that may run at once. More wait their turn, in the order they
    /// came; [`Session::query`] returns once the turn has come. Waiting counts
    /// towards `time` and can be cancelled.
    ///
    /// A query keeps its place until its rows are read or it is dropped. So a
    /// caller that holds this many unfinished results and asks for another
    /// waits for itself, and without a time limit forever.
    pub queries: usize,
    /// Longest time from the call to the last row being read, including time
    /// the caller spends between rows. `None` for no limit.
    pub time: Option<Duration>,
    /// Largest `k` that SQL may ask of `search`.
    pub search_rows: usize,
    /// Where large sorts, groupings and joins may write temporary files.
    /// `None`, the default, means the engine never writes to disk.
    pub spill: Option<Spill>,
}

/// Permission to use disk space for temporary files.
#[derive(Debug, Clone)]
pub struct Spill {
    pub directory: PathBuf,
    pub max_bytes: u64,
}

impl Default for Limits {
    /// 1 GiB, up to 4 threads, 16 queries at once, 30 seconds, 1000 search
    /// rows, no disk.
    fn default() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self {
            memory_bytes: 1 << 30,
            threads: cores.min(4),
            queries: 16,
            time: Some(Duration::from_secs(30)),
            search_rows: 1000,
            spill: None,
        }
    }
}

/// A read-only SQL engine with its own threads and memory limit.
///
/// Cheap to clone; clones share everything. It works from any async runtime.
#[derive(Clone)]
pub struct Engine {
    inner: Arc<Inner>,
}

struct Inner {
    limits: Limits,
    registry: RwLock<Arc<Registry>>,
    stores: Arc<TableStores>,
    next_store: AtomicU64,
    env: Arc<RuntimeEnv>,
    /// Functions, settings and optimiser rules; no tables.
    base: SessionState,
    /// For memory that DataFusion does not count.
    budget: Budget,
    active: Arc<AtomicUsize>,
    /// One permit for each query that may run.
    places: Arc<Semaphore>,
    /// Where queries compute.
    workers: Threads,
    /// Watches clocks and cancel handles on a thread of its own, so that a
    /// limit still fires when every worker is busy.
    watcher: Threads,
}

/// A runtime that can be dropped anywhere, including on an async thread.
struct Threads(Option<Runtime>);

impl Threads {
    fn start(name: &str, workers: usize, blocking: usize) -> Result<Self> {
        tokio::runtime::Builder::new_multi_thread()
            .thread_name(name)
            .worker_threads(workers)
            .max_blocking_threads(blocking)
            .thread_stack_size(statement::STACK_BYTES)
            .enable_time()
            .build()
            .map(|r| Self(Some(r)))
            .map_err(|e| Error::Setup(format!("could not start engine threads: {e}")))
    }

    fn get(&self) -> &Runtime {
        self.0.as_ref().expect("runtime is only taken on drop")
    }
}

impl Drop for Threads {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

impl Engine {
    pub fn new(limits: Limits) -> Result<Self> {
        Self::with_schema(limits, DEFAULT_SCHEMA)
    }

    /// Like [`Engine::new`], with `schema` in place of `public`: names without
    /// a schema are in it, both in SQL and in the functions of this engine.
    /// Access policies are asked about, and must use, the full name.
    pub fn with_schema(limits: Limits, schema: &str) -> Result<Self> {
        let schema = Name::parse(&format!("{schema}.x"))?.schema().to_string();
        if [
            limits.threads,
            limits.queries,
            limits.memory_bytes,
            limits.search_rows,
        ]
        .contains(&0)
        {
            return Err(Error::Setup("limits must be greater than zero".into()));
        }
        // Each sort sets this much aside, and a join by sorting has two in
        // every partition. With little memory they would take all of it.
        let aside = (10 << 20).min(limits.memory_bytes / (8 * limits.threads.max(2)));
        let stores = Arc::new(TableStores::default());
        let disk = DiskManagerBuilder::default();
        let (pool, disk): (Arc<dyn MemoryPool>, _) = match &limits.spill {
            Some(spill) => (
                Arc::new(SharedPool::new(limits.memory_bytes, aside)),
                disk.with_mode(DiskManagerMode::Directories(vec![spill.directory.clone()]))
                    .with_max_temp_directory_size(spill.max_bytes),
            ),
            None => (
                Arc::new(GreedyMemoryPool::new(limits.memory_bytes)),
                disk.with_mode(DiskManagerMode::Disabled),
            ),
        };
        let env = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .with_disk_manager_builder(disk)
            .with_object_store_registry(stores.clone())
            // List folders afresh for every query, so new files are seen.
            .with_object_list_cache_limit(0)
            .build_arc()
            .map_err(setup)?;

        let mut config = SessionConfig::new()
            .with_target_partitions(limits.threads)
            .with_default_catalog_and_schema(CATALOG, schema.as_str())
            .with_create_default_catalog_and_schema(false)
            // Ours, in `catalog.rs`, shows less than the built-in one.
            .with_information_schema(false);
        // Data in subfolders must not go missing without a word.
        config
            .options_mut()
            .execution
            .listing_table_ignore_subdirectory = false;
        config.options_mut().execution.sort_spill_reservation_bytes = aside;
        let budget = Budget::new(pool, limits.memory_bytes, config.batch_size());
        let mut base = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_runtime_env(env.clone())
            .build();
        time::register(&mut base).map_err(setup)?;
        // Arguments of table functions are computed while planning, so the
        // functions found by name must be guarded too.
        let functions: Vec<_> = base.scalar_functions().values().cloned().collect();
        for function in functions {
            base.register_udf(memory::guard(function, &budget))
                .map_err(setup)?;
        }

        Ok(Self {
            inner: Arc::new(Inner {
                workers: Threads::start("duxx-analytics", limits.threads, limits.threads)?,
                watcher: Threads::start("duxx-analytics-watch", 1, 1)?,
                registry: RwLock::new(Arc::new(Registry {
                    schema: schema.into(),
                    ..Registry::default()
                })),
                next_store: AtomicU64::new(1),
                active: Arc::default(),
                places: Arc::new(Semaphore::new(limits.queries.min(Semaphore::MAX_PERMITS))),
                limits,
                stores,
                env,
                base,
                budget,
            }),
        })
    }

    /// The full name that `text` stands for in this engine, for an access
    /// policy.
    pub fn name(&self, text: &str) -> Result<Name> {
        self.registry().name(text)
    }

    pub fn limits(&self) -> &Limits {
        &self.inner.limits
    }

    /// Make a Parquet file, or every `.parquet` file in and below a folder,
    /// readable as the table `name`.
    ///
    /// The columns are fixed now, from the files present; files added to a
    /// folder later are read by the next query. Links inside a folder are
    /// followed, so only register folders whose content you control.
    pub async fn register_parquet(&self, name: &str, path: impl AsRef<Path>) -> Result<()> {
        self.register_table(name, |host| async move {
            self.open_parquet(&host, path.as_ref()).await
        })
        .await
    }

    /// Make exactly these Parquet files below the folder `root` readable as
    /// the table `name`, and no other file next to them.
    ///
    /// This is how to read one version of a table whose format keeps a list of
    /// its files, such as Delta Lake or Iceberg. Such files may hold rows that
    /// the format has marked as deleted elsewhere, or leave out columns whose
    /// values are in folder names. This engine cannot know that, so the caller
    /// must not pass them.
    ///
    /// `files` are relative to `root`, with `/` between folders. No file is
    /// opened now: `schema` gives the columns. A column that a file does not
    /// have is null for its rows, and a file that is missing makes the query
    /// fail. An empty list is a table without rows.
    pub async fn register_parquet_files(
        &self,
        name: &str,
        root: impl AsRef<Path>,
        files: &[impl AsRef<str>],
        schema: SchemaRef,
    ) -> Result<()> {
        self.register_table(name, |host| async move {
            self.open_files(&host, root.as_ref(), files, schema)
        })
        .await
    }

    /// Register what `open` makes for the host part of a new address. Leaves
    /// nothing behind when that fails.
    async fn register_table<F, T>(&self, name: &str, open: F) -> Result<()>
    where
        F: FnOnce(String) -> T,
        T: Future<Output = Result<Arc<dyn TableProvider>>>,
    {
        let name = self.name(name)?;
        if self.registry().tables.contains_key(&name) {
            return Err(taken(&name));
        }
        let host = format!("t{}", self.inner.next_store.fetch_add(1, Ordering::Relaxed));
        let table = open(host.clone()).await;
        let result = table.and_then(|provider| {
            self.change(|registry| {
                if registry.tables.contains_key(&name) {
                    return Err(taken(&name));
                }
                let table = RegisteredTable {
                    provider,
                    store: Some(host.clone()),
                    view: None,
                };
                registry.tables.insert(name.clone(), table);
                Ok(())
            })
        });
        if result.is_err() {
            self.inner.stores.remove(&host);
        }
        result
    }

    fn open_files(
        &self,
        host: &str,
        root: &Path,
        files: &[impl AsRef<str>],
        schema: SchemaRef,
    ) -> Result<Arc<dyn TableProvider>> {
        if schema.fields().is_empty() {
            return Err(problem(root, "a table needs at least one column"));
        }
        // As for a folder: text is read without copying it.
        let schema = Arc::new(transform_schema_to_view(&schema));
        let root = std::fs::canonicalize(root).map_err(|e| problem(root, e))?;
        if !root.is_dir() {
            return Err(problem(&root, "not a folder"));
        }
        if files.is_empty() {
            return Ok(Arc::new(EmptyTable::new(schema)));
        }
        let base = address(host);
        let mut only = HashSet::with_capacity(files.len());
        let mut addresses = Vec::with_capacity(files.len());
        for file in files {
            let file = file.as_ref();
            let (url, path) = file_address(&base, file).map_err(|why| problem(&root, why))?;
            if !only.insert(path) {
                return Err(problem(&root, format!("{file} is listed twice")));
            }
            addresses.push(ListingTableUrl::try_new(url, None).map_err(setup)?);
        }
        self.add_store(&base, &root, Some(only))?;
        let config = ListingTableConfig::new_with_multi_paths(addresses)
            .with_listing_options(parquet_options(""))
            .with_schema(schema)
            .with_expr_adapter_factory(Arc::new(Predicates));
        let table = ListingTable::try_new(config).map_err(setup)?;
        Ok(Arc::new(table.with_cache(self.statistics())))
    }

    async fn open_parquet(&self, host: &str, path: &Path) -> Result<Arc<dyn TableProvider>> {
        let full = std::fs::canonicalize(path).map_err(|e| problem(path, e))?;
        let base = address(host);
        let (root, url, only, extension) = if full.is_dir() {
            (full.as_path(), base.clone(), None, ".parquet")
        } else {
            let (Some(root), Some(file)) = (full.parent(), full.file_name()) else {
                return Err(problem(path, "not a file or folder"));
            };
            let file = file
                .to_str()
                .ok_or_else(|| problem(path, "the file name is not valid Unicode"))?;
            let (url, only) = file_address(&base, file).map_err(|why| problem(path, why))?;
            (root, url, Some(HashSet::from([only])), "")
        };
        self.add_store(&base, root, only)?;

        let options = parquet_options(extension);
        let address = ListingTableUrl::try_new(url, None).map_err(setup)?;
        let state = self.inner.base.clone();
        let statistics = self.statistics();
        let open = async move {
            let schema = options.infer_schema(&state, &address).await?;
            let config = ListingTableConfig::new(address)
                .with_listing_options(options)
                .with_schema(schema)
                .with_expr_adapter_factory(Arc::new(Predicates));
            Ok::<_, DataFusionError>(ListingTable::try_new(config)?.with_cache(statistics))
        };
        let table = self.inner.workers.get().spawn(open).await;
        let table = table
            .map_err(|_| Error::Internal)?
            .map_err(|e| problem(path, format!("not readable as Parquet: {e}")))?;
        if table.schema().fields().is_empty() {
            return Err(problem(path, "no .parquet files with columns found"));
        }
        Ok(Arc::new(table))
    }

    fn add_store(&self, base: &Url, root: &Path, only: Option<HashSet<StorePath>>) -> Result<()> {
        let files = LocalFileSystem::new_with_prefix(root).map_err(|e| problem(root, e))?;
        let store = ReadOnlyStore::new(Arc::new(files), only);
        self.inner.stores.register_store(base, Arc::new(store));
        Ok(())
    }

    fn statistics(&self) -> Option<Arc<FileStatisticsCache>> {
        self.inner.env.cache_manager.get_file_statistic_cache()
    }

    /// Make rows that the host hands over readable as the table `name`.
    ///
    /// They count towards the memory limit a batch at a time. A failure of the
    /// source is logged and ends the query with [`Error::Storage`].
    pub fn register_rows(
        &self,
        name: &str,
        schema: SchemaRef,
        source: Arc<dyn RowSource>,
    ) -> Result<()> {
        let name = self.name(name)?;
        if schema.fields().is_empty() {
            return Err(Error::Setup("a table needs at least one column".into()));
        }
        self.change(|registry| {
            if registry.tables.contains_key(&name) {
                return Err(taken(&name));
            }
            let table = RegisteredTable {
                provider: Arc::new(Rows { schema, source }),
                store: None,
                view: None,
            };
            registry.tables.insert(name, table);
            Ok(())
        })
    }

    /// Give the query `sql` the name `name`, so that other queries can read it
    /// like a table.
    ///
    /// It can read tables and views that are registered now, and they cannot
    /// be removed before it is. It cannot use `search` or
    /// `information_schema`, whose answers depend on who asks.
    ///
    /// A view opens nothing: to a session that may not read everything the
    /// view reads, the view does not exist either.
    pub async fn register_view(&self, name: &str, sql: &str) -> Result<()> {
        let name = self.name(name)?;
        let mut visible = Visible::new(self.registry(), Arc::new(AllowAll));
        if visible.registry.tables.contains_key(&name) {
            return Err(taken(&name));
        }
        visible.listing = false;
        let state = self.state(&visible, None);
        let (sql, seen) = (sql.to_string(), visible.clone());
        // On an engine thread, whose stack is large enough.
        let plan = self.inner.workers.get().spawn(async move {
            let (statement, terms) = statement::parse_query(&sql)?;
            statement::check_size(&statement, &|n| seen.view_steps(n))?;
            let plan = state.statement_to_plan(statement).await?;
            let terms = terms + seen.view_terms();
            statement::check_terms(terms)?;
            let steps = statement::check_plan(&plan)?;
            Ok::<_, Error>((plan, terms, steps))
        });
        let (plan, terms, steps) = plan.await.map_err(|_| Error::Internal)??;

        let used = visible.used();
        let mut reads = BTreeSet::new();
        for (name, table) in &used {
            reads.insert(name.clone());
            reads.extend(table.view.iter().flat_map(|v| v.reads.iter().cloned()));
        }
        let table = RegisteredTable {
            provider: Arc::new(ViewTable::new(plan, None)),
            store: None,
            view: Some(View {
                reads,
                terms,
                steps,
            }),
        };
        self.change(|registry| {
            if registry.tables.contains_key(&name) {
                return Err(taken(&name));
            }
            for (name, was) in &used {
                let same = |now: &RegisteredTable| Arc::ptr_eq(&now.provider, &was.provider);
                if !registry.tables.get(name).is_some_and(same) {
                    return Err(Error::Setup(format!("'{name}' changed meanwhile")));
                }
            }
            registry.tables.insert(name, table);
            Ok(())
        })
    }

    /// Make a memory store searchable from SQL as `search('name', ...)`.
    pub fn register_search(&self, name: &str, source: SearchSource) -> Result<()> {
        let name = self.name(name)?;
        self.change(|registry| {
            if registry.searches.contains_key(&name) {
                return Err(taken(&name));
            }
            registry.searches.insert(name, source);
            Ok(())
        })
    }

    /// Forget a table or view. Returns whether it was registered. Files are
    /// left alone. Queries already running over it may fail. Refused while a
    /// view reads it.
    pub fn deregister_table(&self, name: &str) -> Result<bool> {
        let name = self.name(name)?;
        let removed = self.change(|registry| {
            let reads =
                |t: &RegisteredTable| t.view.as_ref().is_some_and(|v| v.reads.contains(&name));
            if let Some((view, _)) = registry.tables.iter().find(|(_, t)| reads(t)) {
                return Err(Error::Setup(format!("the view '{view}' reads '{name}'")));
            }
            Ok(registry.tables.remove(&name))
        })?;
        if let Some(store) = removed.as_ref().and_then(|t| t.store.as_ref()) {
            self.inner.stores.remove(store);
        }
        Ok(removed.is_some())
    }

    /// Forget a search source. Returns whether it was registered.
    pub fn deregister_search(&self, name: &str) -> Result<bool> {
        let name = self.name(name)?;
        self.change(|registry| Ok(registry.searches.remove(&name).is_some()))
    }

    /// Open a session that sees what `policy` allows. It has no agent key, so
    /// it cannot search until [`Session::with_agent_key`] sets one.
    pub fn session(&self, policy: Arc<dyn AccessPolicy>) -> Session {
        Session {
            engine: self.clone(),
            policy,
            agent_key: None,
        }
    }

    /// Queries whose work has begun and not ended yet. Those waiting for their
    /// turn are not included.
    pub fn active_queries(&self) -> usize {
        self.inner.active.load(Ordering::SeqCst)
    }

    /// Bytes counted against [`Limits::memory_bytes`] right now.
    pub fn memory_in_use(&self) -> usize {
        self.inner.env.memory_pool.reserved()
    }

    /// DataFusion's state for one query, holding only what is visible.
    fn state(&self, visible: &Visible, agent_key: Option<Arc<str>>) -> SessionState {
        let mut state = self.inner.base.clone();
        state.register_catalog_list(Arc::new(Catalogs(visible.clone())));
        let search = SearchFunction {
            visible: visible.clone(),
            agent_key,
            max_rows: self.inner.limits.search_rows,
        };
        state.register_udtf(SEARCH, Arc::new(search));
        state.mark_start_execution();
        state
    }

    fn registry(&self) -> Arc<Registry> {
        self.inner.registry.read().expect("registry lock").clone()
    }

    fn change<T>(&self, f: impl FnOnce(&mut Registry) -> Result<T>) -> Result<T> {
        let mut current = self.inner.registry.write().expect("registry lock");
        let mut next = Registry::clone(&current);
        let out = f(&mut next)?;
        *current = Arc::new(next);
        Ok(out)
    }
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("limits", &self.inner.limits)
            .finish_non_exhaustive()
    }
}

fn setup(e: DataFusionError) -> Error {
    Error::Setup(e.strip_backtrace())
}

fn problem(path: &Path, why: impl std::fmt::Display) -> Error {
    Error::Setup(format!("{}: {why}", path.display()))
}

/// The private address of a table's folder.
fn address(host: &str) -> Url {
    Url::parse(&format!("{SCHEME}://{host}/")).expect("a valid address")
}

fn parquet_options(extension: &str) -> ListingOptions {
    ListingOptions::new(Arc::new(Parquet::default())).with_file_extension(extension)
}

/// The address and the store path of `file`, given relative to the folder at
/// `base`. Refuses anything that could lead out of that folder.
fn file_address(base: &Url, file: &str) -> Result<(Url, StorePath), String> {
    // On Windows, `\\` separates folders and `:` names a drive or a hidden stream.
    let bad = |c| c == '\0' || (cfg!(windows) && (c == '\\' || c == ':'));
    if file.contains(bad) || file.split('/').any(|part| ["", ".", ".."].contains(&part)) {
        return Err(format!("{file:?} is not a usable file name"));
    }
    let mut url = base.clone();
    url.path_segments_mut()
        .expect("the address has a path")
        .pop_if_empty()
        .extend(file.split('/'));
    let path = StorePath::from_url_path(url.path()).map_err(|e| e.to_string())?;
    Ok((url, path))
}

fn taken(name: &Name) -> Error {
    Error::Setup(format!("'{name}' is already registered"))
}

/// One caller's view of an engine: an access policy and an agent key, both
/// set by the host. Nothing in the SQL text can change either.
#[derive(Clone)]
pub struct Session {
    engine: Engine,
    policy: Arc<dyn AccessPolicy>,
    agent_key: Option<Arc<str>>,
}

impl Session {
    /// Let this session search the memories stored under `key`, and only
    /// those. The key is matched exactly, as in `MemoryStore::recall`.
    pub fn with_agent_key(mut self, key: impl Into<Arc<str>>) -> Self {
        self.agent_key = Some(key.into());
        self
    }

    /// Tables this session can read.
    pub fn tables(&self) -> Vec<Name> {
        self.visible().table_names().cloned().collect()
    }

    /// Sources this session can pass to `search`.
    pub fn search_sources(&self) -> Vec<Name> {
        self.visible().search_names().cloned().collect()
    }

    /// Plan a read-only statement and start running it.
    pub async fn query(&self, sql: &str) -> Result<Query> {
        self.query_with(sql, &CancelHandle::new()).await
    }

    /// Like [`Session::query`], and stop when `cancel` says so, even while
    /// the statement is still being planned.
    pub async fn query_with(&self, sql: &str, cancel: &CancelHandle) -> Result<Query> {
        self.begin(sql, cancel, false).await
    }

    /// How the engine understands the query `sql`, without running it: one
    /// text column `plan`, one row per line. It names tables and columns, and
    /// no files. What a view stands for is written out.
    ///
    /// SQL's own `EXPLAIN` also shows how the work would be split up.
    pub async fn explain(&self, sql: &str, cancel: &CancelHandle) -> Result<Query> {
        self.begin(sql, cancel, true).await
    }

    async fn begin(&self, sql: &str, cancel: &CancelHandle, explain: bool) -> Result<Query> {
        let inner = &self.engine.inner;
        let deadline = inner
            .limits
            .time
            .and_then(|limit| Instant::now().checked_add(limit));

        let stop = Stop::default();
        let done = CancellationToken::new();
        let (planned, plan) = oneshot::channel();
        // One batch waits while the caller handles another; then the query
        // pauses instead of piling up rows.
        let (messages, received) = mpsc::channel(1);
        let visible = self.visible();
        let task = inner.workers.get().spawn(run(
            self.engine.state(&visible, self.agent_key.clone()),
            visible,
            inner.budget.clone(),
            sql.to_string(),
            explain,
            inner.limits.spill.is_some(),
            [stop.token(), done.clone()],
            inner.places.clone(),
            inner.active.clone(),
            planned,
            messages,
        ));
        let running = Running {
            task: task.abort_handle(),
            done: done.clone(),
        };
        inner
            .watcher
            .get()
            .spawn(watch(deadline, cancel.0.clone(), done, stop.clone(), task));

        let schema = tokio::select! {
            biased;
            _ = stop.wait() => return Err(stop.reason().unwrap_or(Error::Internal)),
            // The sender is dropped without a word only if planning panicked
            // or the watcher ended it.
            schema = plan => match schema {
                Ok(schema) => schema?,
                Err(_) => return Err(stop.reason().unwrap_or(Error::Internal)),
            },
        };
        Ok(Query {
            schema,
            messages: received,
            stopped: Box::pin(stop.wait()),
            stop,
            running: Some(running),
            _engine: inner.clone(),
        })
    }

    fn visible(&self) -> Visible {
        Visible::new(self.engine.registry(), self.policy.clone())
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Session")
    }
}

/// Counts a query, and keeps its place, for as long as its work exists.
struct Active {
    count: Arc<AtomicUsize>,
    _place: OwnedSemaphorePermit,
}

impl Active {
    fn new(count: Arc<AtomicUsize>, place: OwnedSemaphorePermit) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Self {
            count,
            _place: place,
        }
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        self.count.fetch_sub(1, Ordering::SeqCst);
    }
}

#[allow(clippy::too_many_arguments)] // all of it moves into the task
async fn run(
    mut state: SessionState,
    visible: Visible,
    budget: Budget,
    sql: String,
    explain: bool,
    spills: bool,
    stopped: [CancellationToken; 2],
    places: Arc<Semaphore>,
    count: Arc<AtomicUsize>,
    planned: oneshot::Sender<Result<SchemaRef>>,
    messages: mpsc::Sender<Message>,
) {
    // Planning uses a thread too, so it waits as well. The watcher ends this
    // task, and with it the wait, on a timeout or a cancel.
    let Ok(place) = places.acquire_owned().await else {
        return; // never closed
    };
    let _active = Active::new(count, place);
    let started = if explain {
        plan_text(&state, &visible, &budget, &sql)
            .await
            .map(|rows| (rows, false, CancellationToken::new()))
    } else {
        start(&state, &visible, &budget, &sql, stopped.clone()).await
    };
    let (mut rows, hashes, gone) = match started {
        Ok(started) => started,
        Err(e) => {
            let _ = planned.send(Err(e));
            return;
        }
    };
    if planned.send(Ok(rows.schema())).is_err() {
        return;
    }
    // The fast way to join keeps one side in memory. When that does not fit,
    // and no row was handed out yet, joining by sorting can use the disk.
    let mut again = hashes && spills;
    while let Some(batch) = rows.next().await {
        let batch = match batch.map_err(Error::from) {
            Err(Error::MemoryLimit) if again => {
                again = false;
                // The first try holds memory until its tasks have ended. A
                // timeout or a cancel ends this wait too.
                drop(rows);
                gone.cancelled().await;
                sort_to_join(&mut state, budget.limit());
                match start(&state, &visible, &budget, &sql, stopped.clone()).await {
                    Ok((sorted, ..)) => {
                        rows = sorted;
                        continue;
                    }
                    Err(e) => {
                        let _ = messages.send(Message::Failed(e)).await;
                        return;
                    }
                }
            }
            other => other,
        };
        let (message, failed) = match batch {
            Ok(batch) => {
                again &= batch.num_rows() == 0;
                memory::hand_over(&batch);
                (Message::Batch(batch), false)
            }
            Err(e) => (Message::Failed(e), true),
        };
        if messages.send(message).await.is_err() || failed {
            return;
        }
    }
    let _ = messages.send(Message::End).await;
}

fn sort_to_join(state: &mut SessionState, memory: u64) {
    const EACH: u64 = 32 << 20;
    let options = state.config_mut().options_mut();
    options.optimizer.prefer_hash_join = false;
    // Every partition sorts both sides, so a small memory allows only a few.
    // With one partition, DataFusion always joins by hashing.
    let most = usize::try_from(memory / EACH).unwrap_or(usize::MAX).max(2);
    let partitions = &mut options.execution.target_partitions;
    *partitions = (*partitions).clamp(2, most);
}

/// Statements are only ever planned and run as plans. DataFusion's own entry
/// points, which also carry out `CREATE`, `SET` and the like, are not used.
async fn optimised(
    state: &SessionState,
    visible: &Visible,
    budget: &Budget,
    (statement, terms): (Statement, usize),
) -> Result<LogicalPlan> {
    statement::check_size(&statement, &|n| visible.view_steps(n))?;
    let plan = state.statement_to_plan(statement).await?;
    statement::check_terms(terms + visible.view_terms())?;
    statement::check_plan(&plan)?;
    // Optimising computes constants, so the first guard comes before it.
    let plan = memory::guard_plan(time::rewrite(plan)?, budget)?;
    Ok(state.optimize(&plan)?)
}

/// The rows of [`Session::explain`].
async fn plan_text(
    state: &SessionState,
    visible: &Visible,
    budget: &Budget,
    sql: &str,
) -> Result<SendableRecordBatchStream> {
    let plan = optimised(state, visible, budget, statement::parse_query(sql)?).await?;
    let text = plan.display_indent().to_string();
    let lines: ArrayRef = Arc::new(StringArray::from_iter_values(text.lines()));
    let batch = RecordBatch::try_from_iter([("plan", lines)]).map_err(DataFusionError::from)?;
    let schema = batch.schema();
    let rows = futures::stream::iter([Ok(batch)]);
    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, rows)))
}

/// Whether a step may need much memory that it cannot move to the disk: the
/// merge of a sort, one side of a join, or the rows of a window. A sort that
/// keeps only a few rows does not.
fn needs_reserve(plan: &Arc<dyn ExecutionPlan>) -> Result<bool> {
    const FEW: usize = 10_000;
    Ok(plan.exists(|p| {
        Ok(match p.downcast_ref::<SortExec>() {
            Some(sort) => sort.fetch().is_none_or(|rows| rows > FEW),
            None => p.name().contains("Join") || p.name().contains("Window"),
        })
    })?)
}

/// The rows, whether a join keeps one side in memory, and a token that is
/// cancelled once the query has let go of all its memory.
async fn start(
    state: &SessionState,
    visible: &Visible,
    budget: &Budget,
    sql: &str,
    stopped: [CancellationToken; 2],
) -> Result<(SendableRecordBatchStream, bool, CancellationToken)> {
    let plan = optimised(state, visible, budget, statement::parse(sql)?).await?;
    let plan = memory::guard_optimized(plan, budget)?;
    let plan = memory::stoppable_joins(plan, stopped)?;
    let plan = state
        .query_planner()
        .create_physical_plan(&plan, state)
        .await?;
    let plan = memory::check_widths(plan, budget)?;
    let hashes = plan.exists(|p| Ok(p.is::<HashJoinExec>()))?;
    let mut runtime = state.runtime_env().as_ref().clone();
    let (pool, gone) = TryPool::new(runtime.memory_pool, !needs_reserve(&plan)?);
    runtime.memory_pool = pool;
    let context = TaskContext::from(state).with_runtime(Arc::new(runtime));
    Ok((execute_stream(plan, Arc::new(context))?, hashes, gone))
}

async fn watch(
    deadline: Option<Instant>,
    cancel: CancellationToken,
    done: CancellationToken,
    stop: Stop,
    task: tokio::task::JoinHandle<()>,
) {
    let late = async {
        match deadline {
            Some(at) => tokio::time::sleep_until(at).await,
            None => std::future::pending().await,
        }
    };
    let reason = tokio::select! {
        biased;
        _ = done.cancelled() => return,
        _ = cancel.cancelled() => Error::Cancelled,
        _ = late => Error::Timeout,
    };
    stop.set(reason);
    task.abort();
}
