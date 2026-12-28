//! Which statements may run. Both checks list what is allowed and refuse the
//! rest: first the parsed SQL, then the plan made from it.

use crate::{Error, Result};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::logical_expr::logical_plan::ShowKind;
use datafusion::logical_expr::LogicalPlan;
use datafusion::sql::parser::{DFParserBuilder, Statement};
use datafusion::sql::sqlparser::ast::{Cte, ObjectName, Query, Statement as Sql, Visit, Visitor};
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};
use std::collections::HashMap;
use std::ops::ControlFlow;

/// Longest SQL text accepted, in bytes.
const MAX_SQL_BYTES: usize = 256 * 1024;

/// Most words and operators accepted in one statement.
///
/// `1+1+1+...` parses into a tree one level deeper per operator, and code
/// that walks such trees can overflow the stack, which ends the whole
/// process. Every level takes at least one word or operator, so this bounds
/// the depth. [`STACK_BYTES`] must be enough for a tree this deep; the test
/// `the_deepest_sql_accepted_does_not_overflow_the_stack` checks that it is.
const MAX_SQL_TERMS: usize = 2000;

/// Stack of each engine thread. Reserved, and only used if needed.
pub(crate) const STACK_BYTES: usize = 64 << 20;

/// Most steps in one plan, with every view and `WITH` written out wherever it
/// is used. A few short ones that each use the one before twice would otherwise
/// make a plan of any size.
const MAX_PLAN_STEPS: usize = 5000;

/// The statement, and how many words and operators it has.
pub(crate) fn parse(sql: &str) -> Result<(Statement, usize)> {
    if sql.len() > MAX_SQL_BYTES {
        return Err(Error::Refused(format!(
            "SQL text longer than {MAX_SQL_BYTES} bytes"
        )));
    }
    let dialect = GenericDialect {};
    let tokens = Tokenizer::new(&dialect, sql)
        .tokenize()
        .map_err(|e| Error::Sql(e.to_string()))?;
    let terms = tokens.iter().filter(|t| is_term(t)).count();
    check_terms(terms)?;
    let mut statements = DFParserBuilder::new(sql)
        .with_dialect(&dialect)
        .build()?
        .parse_statements()?;
    let statement = match (statements.pop_front(), statements.is_empty()) {
        (Some(s), true) => s,
        (None, _) => return Err(Error::Sql("no SQL statement given".into())),
        _ => return Err(Error::Refused("more than one statement".into())),
    };
    check_statement(&statement)?;
    Ok((statement, terms))
}

/// `terms` of a statement together with those of the views it uses: a value
/// can pass through all of them, and then they become one deep expression.
pub(crate) fn check_terms(terms: usize) -> Result<()> {
    if terms > MAX_SQL_TERMS {
        return Err(Error::Refused(format!(
            "SQL with more than {MAX_SQL_TERMS} words and operators, views included"
        )));
    }
    Ok(())
}

/// Like [`parse`], where only a query makes sense: in a view, or to explain.
pub(crate) fn parse_query(sql: &str) -> Result<(Statement, usize)> {
    let parsed = parse(sql)?;
    match &parsed.0 {
        Statement::Statement(s) if matches!(s.as_ref(), Sql::Query(_)) => Ok(parsed),
        _ => Err(Error::Refused("only a query can be used here".into())),
    }
}

/// Whether a token can add a level. Values and what separates them cannot,
/// so long `IN` lists stay possible. Brackets can, but the parser has its own
/// limit for those.
fn is_term(token: &Token) -> bool {
    !matches!(
        token,
        Token::Whitespace(_)
            | Token::Comma
            | Token::LParen
            | Token::RParen
            | Token::Period
            | Token::SemiColon
            | Token::EOF
            | Token::Number(..)
            | Token::SingleQuotedString(_)
    )
}

fn check_statement(statement: &Statement) -> Result<()> {
    match statement {
        Statement::Statement(s) => check_sql(s),
        Statement::Explain(e) => check_statement(&e.statement),
        _ => refuse(),
    }
}

fn check_sql(statement: &Sql) -> Result<()> {
    match statement {
        Sql::Query(_) | Sql::ExplainTable { .. } => Ok(()),
        Sql::ShowTables { .. } | Sql::ShowColumns { .. } => Ok(()),
        Sql::Explain { statement, .. } => check_sql(statement),
        _ => refuse(),
    }
}

fn refuse<T>() -> Result<T> {
    Err(Error::Refused("only read-only queries can run".into()))
}

fn too_large() -> Error {
    Error::Refused(format!(
        "a query with more than {MAX_PLAN_STEPS} steps, views included"
    ))
}

/// Refuses a statement whose plan would be far too large, before any time is
/// spent on making it. `view` gives the steps of a view, if the name is one.
pub(crate) fn check_size(
    statement: &Statement,
    view: &dyn Fn(&ObjectName) -> Option<usize>,
) -> Result<()> {
    let mut statement = statement;
    while let Statement::Explain(e) = statement {
        statement = &e.statement;
    }
    let Statement::Statement(sql) = statement else {
        return Ok(());
    };
    let mut names = Names {
        view,
        parts: HashMap::new(),
        known: HashMap::new(),
    };
    if names.weigh(sql.as_ref()) > MAX_PLAN_STEPS {
        return Err(too_large());
    }
    Ok(())
}

/// How many tables each name stands for once everything is written out.
struct Names<'a> {
    view: &'a dyn Fn(&ObjectName) -> Option<usize>,
    /// Parts of `WITH` by name. The same name in two places counts as the
    /// larger one.
    parts: HashMap<String, usize>,
    /// The parts that were weighed, by address, so that nesting them does not
    /// repeat the work.
    known: HashMap<*const Cte, usize>,
}

impl Names<'_> {
    fn weigh(&mut self, node: &impl Visit) -> usize {
        let mut walk = Walk {
            names: self,
            tables: 1,
        };
        let _ = node.visit(&mut walk);
        walk.tables
    }
}

struct Walk<'a, 'b> {
    names: &'a mut Names<'b>,
    tables: usize,
}

impl Visitor for Walk<'_, '_> {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        for part in query.with.iter().flat_map(|w| &w.cte_tables) {
            let address: *const Cte = part;
            if !self.names.known.contains_key(&address) {
                let tables = self.names.weigh(&part.query);
                self.names.known.insert(address, tables);
                let name = part.alias.name.value.to_lowercase();
                let most = self.names.parts.entry(name).or_default();
                *most = tables.max(*most);
            }
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_relation(&mut self, name: &ObjectName) -> ControlFlow<()> {
        let part = self
            .names
            .parts
            .get(&name.to_string().replace('"', "").to_lowercase());
        let view = (self.names.view)(name);
        let tables = part.copied().max(view).unwrap_or(1);
        self.tables = self.tables.saturating_add(tables);
        ControlFlow::Continue(())
    }
}

/// Catches what a harmless-looking statement can turn into, such as
/// `SELECT ... INTO`, which plans as a table creation.
/// Returns the number of steps.
pub(crate) fn check_plan(plan: &LogicalPlan) -> Result<usize> {
    let (mut ok, mut steps) = (true, 0);
    plan.apply_with_subqueries(|node| {
        ok &= is_read_only(node);
        steps += 1;
        Ok(if ok && steps <= MAX_PLAN_STEPS {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    if !ok {
        return refuse();
    }
    if steps > MAX_PLAN_STEPS {
        return Err(too_large());
    }
    Ok(steps)
}

fn is_read_only(node: &LogicalPlan) -> bool {
    // No `_` arm: a node added by a DataFusion upgrade must be judged here
    // before this compiles again.
    match node {
        LogicalPlan::Projection(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Window(_)
        | LogicalPlan::Aggregate(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Join(_)
        | LogicalPlan::Repartition(_)
        | LogicalPlan::Union(_)
        | LogicalPlan::TableScan(_)
        | LogicalPlan::EmptyRelation(_)
        | LogicalPlan::Subquery(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Values(_)
        | LogicalPlan::Explain(_)
        | LogicalPlan::Analyze(_)
        | LogicalPlan::Distinct(_)
        | LogicalPlan::Unnest(_)
        | LogicalPlan::RecursiveQuery(_)
        | LogicalPlan::AsOfJoin(_)
        | LogicalPlan::MaterializedCte(_) => true,
        LogicalPlan::Show(show) => match show.kind {
            ShowKind::Describe { .. } | ShowKind::Tables | ShowKind::Columns { .. } => true,
            // Settings can hold host paths.
            ShowKind::CreateTable { .. }
            | ShowKind::Variables { .. }
            | ShowKind::Functions { .. } => false,
        },
        LogicalPlan::Statement(_)
        | LogicalPlan::Extension(_)
        | LogicalPlan::Dml(_)
        | LogicalPlan::Ddl(_)
        | LogicalPlan::Copy(_) => false,
    }
}
