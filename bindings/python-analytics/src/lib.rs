//! Python package for `duxx-analytics`.
//!
//! Tables come in as Parquet files or as rows from Python. All rows, in and
//! out, are Arrow data passed through the [Arrow PyCapsule interface], so
//! neither side needs a certain Arrow library.
//!
//! [Arrow PyCapsule interface]: https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html

use arrow::array::{Array, StructArray};
use arrow::datatypes::{Schema, SchemaRef};
use arrow::error::ArrowError;
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow::record_batch::{RecordBatch, RecordBatchReader};
use duxx_analytics as engine;
use futures::StreamExt;
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyTuple};
use std::ffi::CStr;
use std::future::Future;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;
use std::time::Duration;

const SCHEMA: &CStr = c"arrow_schema";
const ARRAY: &CStr = c"arrow_array";
const STREAM: &CStr = c"arrow_array_stream";

create_exception!(_native, AnalyticsError, PyException);
create_exception!(_native, SetupError, AnalyticsError);
create_exception!(_native, RefusedError, AnalyticsError);
create_exception!(_native, SqlError, AnalyticsError);
create_exception!(_native, ExecutionError, AnalyticsError);
create_exception!(_native, StorageError, AnalyticsError);
create_exception!(_native, MemoryLimitError, AnalyticsError);
create_exception!(_native, DiskLimitError, AnalyticsError);
create_exception!(_native, TimeLimitError, AnalyticsError);
create_exception!(_native, CancelledError, AnalyticsError);

fn raised(e: engine::Error) -> PyErr {
    let text = e.to_string();
    match e {
        engine::Error::Setup(_) => SetupError::new_err(text),
        engine::Error::Refused(_) => RefusedError::new_err(text),
        engine::Error::Sql(_) => SqlError::new_err(text),
        engine::Error::Execution(_) => ExecutionError::new_err(text),
        engine::Error::Storage => StorageError::new_err(text),
        engine::Error::MemoryLimit => MemoryLimitError::new_err(text),
        engine::Error::DiskLimit => DiskLimitError::new_err(text),
        engine::Error::Timeout => TimeLimitError::new_err(text),
        engine::Error::Cancelled => CancelledError::new_err(text),
        _ => AnalyticsError::new_err(text),
    }
}

fn arrow_failed(e: ArrowError) -> PyErr {
    AnalyticsError::new_err(e.to_string())
}

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Wait without holding up other Python threads, and let Ctrl+C end the wait.
/// The work itself runs on the engine's threads and ends when `future` drops.
fn wait<T: Send>(py: Python<'_>, future: impl Future<Output = T> + Send) -> PyResult<T> {
    py.detach(|| {
        let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut future = pin!(future);
        loop {
            if let Poll::Ready(out) = future.as_mut().poll(&mut context) {
                return Ok(out);
            }
            std::thread::park_timeout(Duration::from_millis(100));
            Python::attach(|py| py.check_signals())?;
        }
    })
}

/// A read-only SQL engine with its own threads and memory limit.
#[pyclass(frozen, module = "duxxdb_analytics")]
struct Engine(engine::Engine);

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (*, schema="public", memory_bytes=None, threads=None, queries=None, seconds=30.0,
                        spill_dir=None, spill_bytes=None))]
    #[allow(clippy::too_many_arguments)] // Python names them
    fn new(
        schema: &str,
        memory_bytes: Option<usize>,
        threads: Option<usize>,
        queries: Option<usize>,
        seconds: Option<f64>,
        spill_dir: Option<PathBuf>,
        spill_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let mut limits = engine::Limits::default();
        limits.memory_bytes = memory_bytes.unwrap_or(limits.memory_bytes);
        limits.threads = threads.unwrap_or(limits.threads);
        limits.queries = queries.unwrap_or(limits.queries);
        limits.time = seconds
            .map(Duration::try_from_secs_f64)
            .transpose()
            .map_err(|_| PyValueError::new_err("seconds must be a positive number or None"))?;
        limits.spill = match (spill_dir, spill_bytes) {
            (Some(directory), Some(max_bytes)) => Some(engine::Spill {
                directory,
                max_bytes,
            }),
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "spill_dir and spill_bytes belong together",
                ))
            }
        };
        engine::Engine::with_schema(limits, schema)
            .map(Self)
            .map_err(raised)
    }

    /// Make a Parquet file, or every .parquet file in and below a folder,
    /// readable as the table `name`.
    fn register_parquet(&self, py: Python<'_>, name: &str, path: PathBuf) -> PyResult<()> {
        wait(py, self.0.register_parquet(name, path))?.map_err(raised)
    }

    /// Make exactly these Parquet files below the folder `root` readable as
    /// the table `name`. `files` are relative to `root`, with "/" between
    /// folders. `schema` gives the columns: any object with
    /// `__arrow_c_schema__`, such as a pyarrow.Schema.
    fn register_files(
        &self,
        py: Python<'_>,
        name: &str,
        root: PathBuf,
        files: Vec<String>,
        schema: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let schema = schema_from(schema)?;
        let done = self.0.register_parquet_files(name, root, &files, schema);
        wait(py, done)?.map_err(raised)
    }

    /// Make rows that Python hands over readable as the table `name`.
    ///
    /// `open(columns, conditions)` is called for each scan, on a thread of the
    /// engine. It returns any object with `__arrow_c_stream__`, such as a
    /// pyarrow.RecordBatchReader, that gives the columns with these names, in
    /// this order and with the types in `schema`. `conditions` is a list of
    /// (column, "=" or "<" or "<=" or ">" or ">=", whole number). Rows for
    /// which one of them is not true may be left out; the engine checks them
    /// again, so they can be ignored.
    ///
    /// Errors in it go to the "duxxdb_analytics" logger, and the query raises
    /// StorageError.
    fn register_rows(
        &self,
        name: &str,
        schema: &Bound<'_, PyAny>,
        open: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if !open.is_callable() {
            return Err(PyTypeError::new_err("open must be a function"));
        }
        let schema = schema_from(schema)?;
        let source = Source {
            names: schema.fields().iter().map(|f| f.name().clone()).collect(),
            open: open.unbind(),
        };
        let done = self.0.register_rows(name, schema, Arc::new(source));
        done.map_err(raised)
    }

    /// Give the query `sql` the name `name`, so that other queries can read it
    /// like a table. Only a session that can read everything the view reads
    /// can read the view.
    fn register_view(&self, py: Python<'_>, name: &str, sql: &str) -> PyResult<()> {
        wait(py, self.0.register_view(name, sql))?.map_err(raised)
    }

    /// Forget a table or view. Returns whether there was one. Files are left
    /// alone. Refused while a view reads it.
    fn deregister(&self, name: &str) -> PyResult<bool> {
        self.0.deregister_table(name).map_err(raised)
    }

    /// The names of all registered tables and views, as "schema.name".
    #[getter]
    fn tables(&self) -> Vec<String> {
        names(&self.0.session(Arc::new(engine::AllowAll)))
    }

    /// Open a session that can read these tables. All others look to it as if
    /// they did not exist.
    fn session(&self, tables: Vec<String>) -> PyResult<Session> {
        let mut allowed = engine::AllowList::new();
        for name in &tables {
            let name = self.0.name(name).map_err(raised)?.to_string();
            allowed = allowed.table(&name).map_err(raised)?;
        }
        Ok(Session(self.0.session(Arc::new(allowed))))
    }

    /// Queries whose work has begun and not ended yet.
    #[getter]
    fn active_queries(&self) -> usize {
        self.0.active_queries()
    }
}

fn names(session: &engine::Session) -> Vec<String> {
    session.tables().iter().map(ToString::to_string).collect()
}

/// What one caller can read. Nothing in the SQL text can change it.
#[pyclass(frozen, module = "duxxdb_analytics")]
struct Session(engine::Session);

#[pymethods]
impl Session {
    #[getter]
    fn tables(&self) -> Vec<String> {
        names(&self.0)
    }

    /// Run one read-only statement. Returns when its first rows can be read.
    #[pyo3(signature = (sql, *, cancel=None))]
    fn query(&self, py: Python<'_>, sql: &str, cancel: Option<&CancelHandle>) -> PyResult<Rows> {
        let cancel = cancel.map(|c| c.0.clone()).unwrap_or_default();
        let query = wait(py, self.0.query_with(sql, &cancel))?.map_err(raised)?;
        Ok(Rows::new(query))
    }

    /// How the engine understands a query, without running it: rows with one
    /// text column `plan`, one for each line.
    #[pyo3(signature = (sql, *, cancel=None))]
    fn explain(&self, py: Python<'_>, sql: &str, cancel: Option<&CancelHandle>) -> PyResult<Rows> {
        let cancel = cancel.map(|c| c.0.clone()).unwrap_or_default();
        let query = wait(py, self.0.explain(sql, &cancel))?.map_err(raised)?;
        Ok(Rows::new(query))
    }
}

/// Stops the queries it was given to, from any thread.
#[pyclass(frozen, module = "duxxdb_analytics")]
struct CancelHandle(engine::CancelHandle);

#[pymethods]
impl CancelHandle {
    #[new]
    fn new() -> Self {
        Self(engine::CancelHandle::new())
    }

    fn cancel(&self) {
        self.0.cancel();
    }
}

/// The rows of a query. They can be read once: as batches in a loop, or by
/// passing this object to an Arrow library. Dropping it stops the query.
#[pyclass(frozen, module = "duxxdb_analytics")]
struct Rows {
    schema: SchemaRef,
    /// `None` when all rows were read, or given to an Arrow library.
    query: Mutex<Option<engine::Query>>,
}

impl Rows {
    fn new(query: engine::Query) -> Self {
        Self {
            schema: query.schema(),
            query: Mutex::new(Some(query)),
        }
    }

    /// Takes the query out, so that no lock is held while waiting.
    fn take(&self) -> Option<engine::Query> {
        self.query.lock().expect("rows lock").take()
    }
}

#[pymethods]
impl Rows {
    fn __iter__(this: PyRef<'_, Self>) -> PyRef<'_, Self> {
        this
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Batch>> {
        let Some(mut query) = self.take() else {
            return Ok(None);
        };
        let Some(batch) = wait(py, query.next())? else {
            return Ok(None);
        };
        let batch = batch.map_err(raised)?;
        *self.query.lock().expect("rows lock") = Some(query);
        Ok(Some(Batch(batch)))
    }

    /// Stop the query and let go of its memory.
    fn close(&self) {
        drop(self.take());
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        schema_capsule(py, &self.schema)
    }

    /// Rows are not converted, whatever `requested_schema` says; the interface
    /// allows that.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let query = self
            .take()
            .ok_or_else(|| PyValueError::new_err("these rows were already read"))?;
        let stream = FFI_ArrowArrayStream::new(Box::new(Reader(query)));
        PyCapsule::new_with_value(py, stream, STREAM)
    }
}

/// Some rows of a result.
#[pyclass(frozen, module = "duxxdb_analytics")]
struct Batch(RecordBatch);

#[pymethods]
impl Batch {
    fn __len__(&self) -> usize {
        self.0.num_rows()
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        schema_capsule(py, &self.0.schema())
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let _ = requested_schema;
        let rows = StructArray::from(self.0.clone());
        let array = PyCapsule::new_with_value(py, FFI_ArrowArray::new(&rows.to_data()), ARRAY)?;
        PyTuple::new(py, [schema_capsule(py, &self.0.schema())?, array])
    }
}

/// Lets an Arrow library pull rows.
struct Reader(engine::Query);

impl Iterator for Reader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        // The library may hold Python's lock, and the rows may come from
        // Python: waiting with the lock would then never end.
        let next = || futures::executor::block_on(self.0.next());
        let batch = Python::try_attach(|py| py.detach(next))??;
        Some(batch.map_err(|e| ArrowError::ExternalError(Box::new(e))))
    }
}

impl RecordBatchReader for Reader {
    fn schema(&self) -> SchemaRef {
        self.0.schema()
    }
}

/// A table whose rows come from a Python function.
struct Source {
    names: Vec<String>,
    open: Py<PyAny>,
}

impl engine::RowSource for Source {
    fn scan(
        &self,
        columns: &[usize],
        conditions: &[engine::Condition],
    ) -> Result<engine::RowBatches, engine::RowsError> {
        let columns: Vec<_> = columns.iter().map(|c| self.names[*c].as_str()).collect();
        let conditions: Vec<_> = conditions
            .iter()
            .map(|c| {
                let comparison = match c.comparison {
                    engine::Comparison::Equal => "=",
                    engine::Comparison::Less => "<",
                    engine::Comparison::LessOrEqual => "<=",
                    engine::Comparison::Greater => ">",
                    engine::Comparison::GreaterOrEqual => ">=",
                };
                (self.names[c.column].as_str(), comparison, c.value)
            })
            .collect();
        let reader = Python::try_attach(|py| {
            let rows = self.open.bind(py).call1((columns, conditions));
            rows.and_then(|rows| stream_from(&rows)).map_err(|e| {
                log(py, "the function that opens the rows failed", Some(&e));
                "the function that opens the rows failed"
            })
        })
        .ok_or("Python is shutting down")??;
        Ok(Box::new(reader.map(|batch| {
            batch.map_err(|e| {
                let text = format!("reading rows failed: {e}");
                Python::try_attach(|py| log(py, &text, None));
                text.into()
            })
        })))
    }
}

/// Tells the host what went wrong. The query itself only says that something
/// did, because its text may be shown to anybody.
fn log(py: Python<'_>, text: &str, error: Option<&PyErr>) {
    let log = || -> PyResult<()> {
        let logger = py
            .import("logging")?
            .call_method1("getLogger", ("duxxdb_analytics",))?;
        let details = PyDict::new(py);
        details.set_item("exc_info", error.map(|e| e.value(py)))?;
        logger.call_method("error", ("%s", text), Some(&details))?;
        Ok(())
    };
    if let Err(e) = log() {
        e.write_unraisable(py, None);
    }
}

fn stream_from(object: &Bound<'_, PyAny>) -> PyResult<RecordBatchStreamReader> {
    let capsule = object.call_method0("__arrow_c_stream__")?;
    let capsule = capsule.cast::<PyCapsule>()?;
    let pointer = capsule.pointer_checked(Some(STREAM))?;
    // SAFETY: by the interface, a capsule of this name holds an
    // ArrowArrayStream. This moves it out and marks the capsule as empty.
    let stream = unsafe { FFI_ArrowArrayStream::from_raw(pointer.cast().as_ptr()) };
    RecordBatchStreamReader::try_new(stream).map_err(arrow_failed)
}

fn schema_capsule<'py>(py: Python<'py>, schema: &Schema) -> PyResult<Bound<'py, PyCapsule>> {
    let schema = FFI_ArrowSchema::try_from(schema).map_err(arrow_failed)?;
    PyCapsule::new_with_value(py, schema, SCHEMA)
}

fn schema_from(object: &Bound<'_, PyAny>) -> PyResult<SchemaRef> {
    let capsule = object.call_method0("__arrow_c_schema__")?;
    let capsule = capsule.cast::<PyCapsule>()?;
    let pointer = capsule.pointer_checked(Some(SCHEMA))?;
    // SAFETY: by the interface, a capsule of this name holds an ArrowSchema,
    // which lives as long as the capsule does.
    let schema = unsafe { pointer.cast::<FFI_ArrowSchema>().as_ref() };
    Schema::try_from(schema).map(Arc::new).map_err(arrow_failed)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_class::<Session>()?;
    m.add_class::<CancelHandle>()?;
    m.add_class::<Rows>()?;
    m.add_class::<Batch>()?;
    let py = m.py();
    m.add("AnalyticsError", py.get_type::<AnalyticsError>())?;
    m.add("SetupError", py.get_type::<SetupError>())?;
    m.add("RefusedError", py.get_type::<RefusedError>())?;
    m.add("SqlError", py.get_type::<SqlError>())?;
    m.add("ExecutionError", py.get_type::<ExecutionError>())?;
    m.add("StorageError", py.get_type::<StorageError>())?;
    m.add("MemoryLimitError", py.get_type::<MemoryLimitError>())?;
    m.add("DiskLimitError", py.get_type::<DiskLimitError>())?;
    m.add("TimeLimitError", py.get_type::<TimeLimitError>())?;
    m.add("CancelledError", py.get_type::<CancelledError>())
}
