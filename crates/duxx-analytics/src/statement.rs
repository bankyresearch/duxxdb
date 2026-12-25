//! Which statements may run. Both checks list what is allowed and refuse the
//! rest: first the parsed SQL, then the plan made from it.

use crate::{Error, Result};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::logical_expr::logical_plan::ShowKind;
use datafusion::logical_expr::LogicalPlan;
use datafusion::sql::parser::{DFParserBuilder, Statement};
use datafusion::sql::sqlparser::ast::Statement as Sql;
use datafusion::sql::sqlparser::dialect::GenericDialect;
use datafusion::sql::sqlparser::tokenizer::{Token, Tokenizer};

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

pub(crate) fn parse(sql: &str) -> Result<Statement> {
    if sql.len() > MAX_SQL_BYTES {
        return Err(Error::Refused(format!(
            "SQL text longer than {MAX_SQL_BYTES} bytes"
        )));
    }
    let dialect = GenericDialect {};
    let tokens = Tokenizer::new(&dialect, sql)
        .tokenize()
        .map_err(|e| Error::Sql(e.to_string()))?;
    if tokens.iter().filter(|t| is_term(t)).count() > MAX_SQL_TERMS {
        return Err(Error::Refused(format!(
            "SQL with more than {MAX_SQL_TERMS} words and operators"
        )));
    }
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
    Ok(statement)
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

/// Catches what a harmless-looking statement can turn into, such as
/// `SELECT ... INTO`, which plans as a table creation.
pub(crate) fn check_plan(plan: &LogicalPlan) -> Result<()> {
    let mut ok = true;
    plan.apply_with_subqueries(|node| {
        ok &= is_read_only(node);
        Ok(if ok {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    if ok {
        Ok(())
    } else {
        refuse()
    }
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
