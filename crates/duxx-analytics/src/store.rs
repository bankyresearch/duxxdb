//! File access for registered tables, and nothing else.
//!
//! DataFusion normally starts with a store for the whole local disk. This
//! engine starts with none. Each registered table gets a store of its own,
//! under a private `duxx://tN/` address, that can only read that table's
//! file or folder. So even a query that somehow named another path would have
//! no store to read it from.

use async_trait::async_trait;
use bytes::Bytes;
use datafusion::error::{DataFusionError, Result as DfResult};
use datafusion::execution::object_store::ObjectStoreRegistry;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, Error, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, Result,
};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, RwLock};
use url::Url;

pub(crate) const SCHEME: &str = "duxx";

/// Finds the store of a registered table by the host part of its address.
#[derive(Debug, Default)]
pub(crate) struct TableStores {
    stores: RwLock<HashMap<String, Arc<dyn ObjectStore>>>,
}

impl TableStores {
    pub(crate) fn remove(&self, host: &str) {
        self.stores.write().expect("store lock").remove(host);
    }
}

impl ObjectStoreRegistry for TableStores {
    fn register_store(
        &self,
        url: &Url,
        store: Arc<dyn ObjectStore>,
    ) -> Option<Arc<dyn ObjectStore>> {
        let host = url.host_str()?.to_string();
        self.stores.write().expect("store lock").insert(host, store)
    }

    fn get_store(&self, url: &Url) -> DfResult<Arc<dyn ObjectStore>> {
        let stores = self.stores.read().expect("store lock");
        (url.scheme() == SCHEME)
            .then(|| stores.get(url.host_str().unwrap_or_default()).cloned())
            .flatten()
            .ok_or_else(|| DataFusionError::External("no store for this address".into()))
    }
}

/// Reads one table's files. Refuses writes, and drops host paths from errors.
#[derive(Debug)]
pub(crate) struct ReadOnlyStore {
    inner: Arc<dyn ObjectStore>,
    /// Set for a table made of named files: the only paths that may be read.
    only: Option<Arc<HashSet<Path>>>,
}

impl ReadOnlyStore {
    pub(crate) fn new(inner: Arc<dyn ObjectStore>, only: Option<HashSet<Path>>) -> Self {
        let only = only.map(Arc::new);
        Self { inner, only }
    }

    fn check(&self, location: &Path) -> Result<()> {
        match &self.only {
            Some(only) if !only.contains(location) => Err(hidden("path outside the table")),
            _ => Ok(()),
        }
    }
}

fn hidden(reason: &'static str) -> Error {
    Error::Generic {
        store: "table",
        source: reason.into(),
    }
}

fn clean(e: Error) -> Error {
    // EXPLAIN can print an error into its result, so the text must be safe.
    match e {
        Error::NotModified { .. } | Error::Precondition { .. } => e,
        e => {
            tracing::warn!(error = %e, "reading table data failed");
            hidden("could not read table data")
        }
    }
}

fn read_only<T>() -> Result<T> {
    Err(hidden("tables are read-only"))
}

impl fmt::Display for ReadOnlyStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ReadOnlyStore")
    }
}

#[async_trait]
impl ObjectStore for ReadOnlyStore {
    async fn put_opts(&self, _: &Path, _: PutPayload, _: PutOptions) -> Result<PutResult> {
        read_only()
    }

    async fn put_multipart_opts(
        &self,
        _: &Path,
        _: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        read_only()
    }

    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        self.check(location)?;
        self.inner.get_opts(location, options).await.map_err(clean)
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        self.check(location)?;
        self.inner.get_ranges(location, ranges).await.map_err(clean)
    }

    fn delete_stream(
        &self,
        _: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        futures::stream::once(async { read_only() }).boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let only = self.only.clone();
        self.inner
            .list(prefix)
            .map_err(clean)
            .try_filter(move |m| {
                let keep = only.as_ref().is_none_or(|o| o.contains(&m.location));
                futures::future::ready(keep)
            })
            .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        let mut found = self
            .inner
            .list_with_delimiter(prefix)
            .await
            .map_err(clean)?;
        if let Some(only) = &self.only {
            found.common_prefixes.clear();
            found.objects.retain(|m| only.contains(&m.location));
        }
        Ok(found)
    }

    async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> Result<()> {
        read_only()
    }
}
