//! What one session can see. Built for each query from the registered names
//! and the session's policy; every lookup asks the policy first.

use crate::policy::permits;
use crate::search::SearchSource;
use crate::{AccessPolicy, Name, Resource};
use async_trait::async_trait;
use datafusion::catalog::information_schema::{InformationSchemaProvider, INFORMATION_SCHEMA};
use datafusion::catalog::{CatalogProvider, CatalogProviderList, SchemaProvider, TableProvider};
use datafusion::error::Result as DfResult;
use datafusion::sql::sqlparser::ast::ObjectName;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, Mutex};

pub(crate) const CATALOG: &str = "duxx";

/// Tables of `information_schema` that are built only from what the policy
/// lets through. The others describe settings and functions.
const INFORMATION_TABLES: [&str; 3] = ["columns", "schemata", "tables"];

#[derive(Clone)]
pub(crate) struct RegisteredTable {
    pub provider: Arc<dyn TableProvider>,
    /// Host part of the address of the table's files, if it has any.
    pub store: Option<String>,
    /// For a view.
    pub view: Option<View>,
}

/// What must be known about a view besides its plan.
#[derive(Clone)]
pub(crate) struct View {
    /// Every table and view that it reads, also through other views.
    pub reads: BTreeSet<Name>,
    /// Words and operators, with those of the views it reads.
    pub terms: usize,
    /// Steps of its plan.
    pub steps: usize,
}

#[derive(Clone, Default)]
pub(crate) struct Registry {
    /// Where names without a schema are.
    pub schema: Arc<str>,
    pub tables: BTreeMap<Name, RegisteredTable>,
    pub searches: BTreeMap<Name, SearchSource>,
}

/// The registered names as one session sees them.
#[derive(Clone)]
pub(crate) struct Visible {
    pub registry: Arc<Registry>,
    pub policy: Arc<dyn AccessPolicy>,
    /// The tables that were looked up by name so far.
    pub asked: Arc<Mutex<BTreeSet<Name>>>,
    /// Whether `information_schema` exists. Not for the text of a view: what
    /// it shows depends on who asks, and a view is planned by the host.
    pub listing: bool,
}

impl Registry {
    pub(crate) fn name(&self, text: &str) -> crate::Result<Name> {
        Name::parse_in(&self.schema, text)
    }
}

impl Visible {
    pub(crate) fn new(registry: Arc<Registry>, policy: Arc<dyn AccessPolicy>) -> Self {
        Self {
            registry,
            policy,
            asked: Arc::default(),
            listing: true,
        }
    }

    /// The tables and views that were looked up so far.
    pub(crate) fn used(&self) -> Vec<(Name, RegisteredTable)> {
        let asked = self.asked.lock().expect("names lock");
        asked
            .iter()
            .filter_map(|n| Some((n.clone(), self.registry.tables.get(n)?.clone())))
            .collect()
    }

    /// Words and operators in the views that were looked up so far.
    pub(crate) fn view_terms(&self) -> usize {
        let used = self.used();
        used.iter()
            .filter_map(|(_, t)| Some(t.view.as_ref()?.terms))
            .sum()
    }

    /// The steps of a view, if `name` is one that can be read.
    pub(crate) fn view_steps(&self, name: &ObjectName) -> Option<usize> {
        let parts: Vec<_> = name.0.iter().map(|p| p.as_ident()).collect();
        let name = match parts.as_slice() {
            [Some(n)] => self.registry.name(&n.value),
            [.., Some(s), Some(n)] => Name::parse(&format!("{}.{}", s.value, n.value)),
            _ => return None,
        };
        let name = name.ok()?;
        let table = self.registry.tables.get(&name)?;
        let steps = table.view.as_ref()?.steps;
        self.may_read(&name, table).then_some(steps)
    }

    /// A view opens nothing: all that it reads must be allowed as well.
    fn may_read(&self, name: &Name, table: &RegisteredTable) -> bool {
        let allowed = |n| permits(self.policy.as_ref(), Resource::Table(n));
        let mut below = table.view.iter().flat_map(|v| &v.reads);
        allowed(name) && below.all(allowed)
    }

    pub(crate) fn table_names(&self) -> impl Iterator<Item = &Name> {
        self.registry
            .tables
            .iter()
            .filter(|(name, table)| self.may_read(name, table))
            .map(|(name, _)| name)
    }

    pub(crate) fn search_names(&self) -> impl Iterator<Item = &Name> {
        self.registry
            .searches
            .keys()
            .filter(|n| permits(self.policy.as_ref(), Resource::Search(n)))
    }

    fn table(&self, name: &Name) -> Option<&RegisteredTable> {
        let table = self.registry.tables.get(name)?;
        if !self.may_read(name, table) {
            return None;
        }
        self.asked.lock().expect("names lock").insert(name.clone());
        Some(table)
    }

    pub(crate) fn search(&self, name: &Name) -> Option<&SearchSource> {
        let source = self.registry.searches.get(name)?;
        permits(self.policy.as_ref(), Resource::Search(name)).then_some(source)
    }
}

impl fmt::Debug for Visible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Visible")
    }
}

/// The only catalog there is. It cannot be added to.
#[derive(Debug, Clone)]
pub(crate) struct Catalogs(pub Visible);

impl CatalogProviderList for Catalogs {
    fn register_catalog(
        &self,
        _: String,
        _: Arc<dyn CatalogProvider>,
    ) -> Option<Arc<dyn CatalogProvider>> {
        None
    }

    fn catalog_names(&self) -> Vec<String> {
        vec![CATALOG.into()]
    }

    fn catalog(&self, name: &str) -> Option<Arc<dyn CatalogProvider>> {
        name.eq_ignore_ascii_case(CATALOG)
            .then(|| Arc::new(Catalog(self.0.clone())) as _)
    }
}

#[derive(Debug)]
struct Catalog(Visible);

impl CatalogProvider for Catalog {
    fn schema_names(&self) -> Vec<String> {
        let mut names: BTreeSet<&str> = self.0.table_names().map(Name::schema).collect();
        names.insert(&self.0.registry.schema);
        names.into_iter().map(String::from).collect()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        let name = name.to_lowercase();
        if name == INFORMATION_SCHEMA && !self.0.listing {
            return None;
        }
        if name == INFORMATION_SCHEMA {
            let all = InformationSchemaProvider::new(Arc::new(Catalogs(self.0.clone())))
                .with_information_schema_enabled(false);
            return Some(Arc::new(InformationSchema(all)));
        }
        // A schema that holds only denied tables does not exist either.
        self.schema_names().contains(&name).then(|| {
            Arc::new(Schema {
                visible: self.0.clone(),
                name,
            }) as _
        })
    }
}

#[derive(Debug)]
struct Schema {
    visible: Visible,
    name: String,
}

impl Schema {
    fn find(&self, table: &str) -> Option<&RegisteredTable> {
        let name = Name::parse(&format!("{}.{table}", self.name)).ok()?;
        self.visible.table(&name)
    }
}

#[async_trait]
impl SchemaProvider for Schema {
    fn table_names(&self) -> Vec<String> {
        self.visible
            .table_names()
            .filter(|n| n.schema() == self.name)
            .map(|n| n.name().to_string())
            .collect()
    }

    async fn table(&self, name: &str) -> DfResult<Option<Arc<dyn TableProvider>>> {
        Ok(self.find(name).map(|t| t.provider.clone()))
    }

    fn table_exist(&self, name: &str) -> bool {
        self.find(name).is_some()
    }
}

#[derive(Debug)]
struct InformationSchema(InformationSchemaProvider);

#[async_trait]
impl SchemaProvider for InformationSchema {
    fn table_names(&self) -> Vec<String> {
        INFORMATION_TABLES.map(String::from).to_vec()
    }

    async fn table(&self, name: &str) -> DfResult<Option<Arc<dyn TableProvider>>> {
        if self.table_exist(name) {
            self.0.table(name).await
        } else {
            Ok(None)
        }
    }

    fn table_exist(&self, name: &str) -> bool {
        INFORMATION_TABLES.contains(&name.to_ascii_lowercase().as_str())
    }
}
