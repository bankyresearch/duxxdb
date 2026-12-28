//! `time_bucket_gapfill`, `locf` and `interpolate`.
//!
//! These are not computed by functions of their own. Before a query is
//! optimised, `rewrite` turns them into steps the engine already has:
//!
//! ```text
//! rows with a time -> grouped by time_bucket
//!   -> window: the bucket before and after, in the same series
//!   -> each row with the list of its bucket and the empty ones next to it
//!   -> unnest
//!   -> window: the last known value, for `locf` and `interpolate`
//! ```
//!
//! So sorting can use the disk, and stopping, time limits and access rules
//! work as for any other query.

use super::bucket::{
    constant, is_text, out_of_range, time_type, times, unit_and_zone, whole_numbers, width_type,
    Buckets,
};
use super::changes::{Changes, Kind, CHANGES};
use arrow::array::{Array, AsArray, Float64Array, Int64Array, ListArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Float64Type};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{exec_err, plan_err, Column, Result, ScalarValue, UnnestOptions};
use datafusion::functions::expr_fn::{greatest, least};
use datafusion::functions_window::expr_fn::{lag, lead};
use datafusion::logical_expr::expr::{Between, ScalarFunction, Sort, WindowFunction};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    cast, lit, when, Aggregate, BinaryExpr, ColumnarValue, Expr, ExprFunctionExt, ExprSchemable,
    GroupingSet, LogicalPlan, LogicalPlanBuilder, Operator, Projection, ScalarFunctionArgs,
    ScalarUDF, ScalarUDFImpl, Signature, Volatility, Window, WindowFunctionDefinition, WindowUDF,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Most empty buckets that one query may add.
const MAX_ADDED: u64 = 1_000_000;

const GAPFILL: &str = "time_bucket_gapfill";
const LOCF: &str = "locf";
const INTERPOLATE: &str = "interpolate";
pub(super) const MARKERS: [&str; 3] = [GAPFILL, LOCF, INTERPOLATE];

/// Names of columns between the steps.
const BEFORE: &str = "__bucket_before";
const AFTER: &str = "__bucket_after";
pub(crate) const GRID: &str = "__bucket_grid";

/// Stands for one of the functions until `rewrite` has replaced it.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Marker {
    name: &'static str,
    signature: Signature,
}

impl Marker {
    pub(super) fn new(name: &'static str) -> Self {
        Self {
            name,
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for Marker {
    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        match (self.name, types) {
            (GAPFILL, _) => {
                let args = Args::split(types, is_text)?;
                let time = time_type(GAPFILL, args.time)?;
                let mut out = vec![width_type(GAPFILL, args.width)?, time.clone()];
                out.extend(args.zone.map(|_| DataType::Utf8));
                out.extend(args.range.iter().flatten().map(|_| time.clone()));
                Ok(out)
            }
            (INTERPOLATE, [t]) if t.is_numeric() || t.is_null() => Ok(vec![DataType::Float64]),
            (INTERPOLATE, _) => plan_err!("{INTERPOLATE} needs one number"),
            (_, [_]) => Ok(types.to_vec()),
            _ => plan_err!("{} needs one value", self.name),
        }
    }

    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        Ok(types[usize::from(self.name == GAPFILL)].clone())
    }

    fn invoke_with_args(&self, _: ScalarFunctionArgs) -> Result<ColumnarValue> {
        exec_err!("{}", misplaced(self.name))
    }
}

fn misplaced(name: &str) -> String {
    match name {
        GAPFILL => format!("{GAPFILL} can only be used in GROUP BY, once and by itself"),
        _ => format!("{name} can only be used where the same SELECT groups by {GAPFILL}"),
    }
}

/// `width, time [, zone] [, start, finish]`
struct Args<'a, T> {
    width: &'a T,
    time: &'a T,
    zone: Option<&'a T>,
    range: Option<[&'a T; 2]>,
}

impl<'a, T> Args<'a, T> {
    fn split(args: &'a [T], text: impl Fn(&T) -> bool) -> Result<Self> {
        let (zone, range) = match args.get(2..).unwrap_or_default() {
            [] => (None, None),
            [zone] if text(zone) => (Some(zone), None),
            [from, to] if !text(from) => (None, Some([from, to])),
            [zone, from, to] if text(zone) => (Some(zone), Some([from, to])),
            _ => return Self::usage(),
        };
        let [width, time, ..] = args else {
            return Self::usage();
        };
        Ok(Self {
            width,
            time,
            zone,
            range,
        })
    }

    fn usage() -> Result<Self> {
        plan_err!(
            "use {GAPFILL}(width, time), and then a time zone, a start and a finish, or all three"
        )
    }
}

// ------------------------------------------------------------- rewriting

/// Replace the functions of this file by steps the engine has, and refuse
/// them, and `returns` and the like, where they mean nothing.
pub(crate) fn rewrite(plan: LogicalPlan) -> Result<LogicalPlan> {
    if !uses(&plan)? {
        return Ok(plan);
    }
    let added = Arc::new(AtomicU64::new(0));
    let plan = plan.transform_down_with_subqueries(|node| match node {
        LogicalPlan::Projection(_) | LogicalPlan::Window(_) => fill_values(node),
        LogicalPlan::Filter(filter) => match filter.input.as_ref() {
            LogicalPlan::Aggregate(a) if gapfill(a)?.is_some() => {
                let having = filter.predicate.clone();
                Ok(Transformed::yes(fill_gaps(a, Some(having), &added)?))
            }
            _ => Ok(Transformed::no(LogicalPlan::Filter(filter))),
        },
        LogicalPlan::Aggregate(a) if gapfill(&a)?.is_some() => {
            Ok(Transformed::yes(fill_gaps(&a, None, &added)?))
        }
        node => Ok(Transformed::no(node)),
    })?;
    // Counts can be null now, which the steps above must know.
    let plan = plan
        .data
        .transform_up_with_subqueries(|node| Ok(Transformed::yes(node.recompute_schema()?)))?
        .data;
    check(&plan)?;
    Ok(plan)
}

fn marker(e: &Expr) -> Option<(&'static str, &ScalarFunction)> {
    let Expr::ScalarFunction(call) = e else {
        return None;
    };
    let name = MARKERS.into_iter().find(|m| *m == call.func.name())?;
    Some((name, call))
}

/// Whether `e` is one of the window functions that need an order.
fn change(e: &Expr) -> Option<&WindowFunction> {
    let Expr::WindowFunction(call) = e else {
        return None;
    };
    CHANGES
        .iter()
        .any(|k| k.name() == call.fun.name())
        .then_some(call)
}

/// Every expression of the plan, down to the parts of each.
fn visit(plan: &LogicalPlan, mut f: impl FnMut(&Expr) -> Result<TreeNodeRecursion>) -> Result<()> {
    plan.apply_with_subqueries(|node| node.apply_expressions(|e| e.apply(&mut f)))?;
    Ok(())
}

fn uses(plan: &LogicalPlan) -> Result<bool> {
    let mut found = false;
    visit(plan, |e| {
        found |= marker(e).is_some() || change(e).is_some();
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(found)
}

fn check(plan: &LogicalPlan) -> Result<()> {
    visit(plan, |e| {
        if let Some((name, _)) = marker(e) {
            return plan_err!("{}", misplaced(name));
        }
        if let Some(call) = change(e) {
            if call.params.order_by.is_empty() {
                return plan_err!("{} needs OVER (ORDER BY time)", call.fun.name());
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
}

/// The position of `time_bucket_gapfill` in `GROUP BY`.
fn gapfill(a: &Aggregate) -> Result<Option<usize>> {
    let is = |e: &Expr| marker(e).is_some_and(|(name, _)| name == GAPFILL);
    let mut all = a.group_expr.iter().enumerate().filter(|(_, e)| is(e));
    let first = all.next().map(|(i, _)| i);
    if all.next().is_some() {
        return plan_err!("{}", misplaced(GAPFILL));
    }
    let mut hidden = false;
    for e in &a.group_expr {
        if let Expr::GroupingSet(set) = e {
            let sets: Vec<&Expr> = match set {
                GroupingSet::Rollup(e) | GroupingSet::Cube(e) => e.iter().collect(),
                GroupingSet::GroupingSets(e) => e.iter().flatten().collect(),
            };
            hidden |= sets.into_iter().any(is);
        }
    }
    if hidden || (first.is_some() && a.group_expr.len() > group_columns(a)) {
        return plan_err!("{GAPFILL} cannot be used with ROLLUP, CUBE or GROUPING SETS");
    }
    Ok(first)
}

fn group_columns(a: &Aggregate) -> usize {
    a.schema.fields().len() - a.aggr_expr.len()
}

fn column(c: &Column) -> Expr {
    Expr::Column(c.clone())
}

/// Give `e` the name that the column `c` has.
fn named(e: Expr, c: &Column) -> Expr {
    e.alias_qualified(c.relation.clone(), c.name.clone())
}

fn fill_gaps(a: &Aggregate, having: Option<Expr>, added: &Arc<AtomicU64>) -> Result<LogicalPlan> {
    let Some(at) = gapfill(a)? else {
        return plan_err!("{}", misplaced(GAPFILL));
    };
    let Some((_, call)) = marker(&a.group_expr[at]) else {
        return plan_err!("{}", misplaced(GAPFILL));
    };
    let schema = a.input.schema();
    let args = Args::split(&call.args, |e| {
        e.get_type(schema).is_ok_and(|t| is_text(&t))
    })?;
    let kind = time_type(GAPFILL, &args.time.get_type(schema)?)?;
    let range = match args.range {
        Some([from, to]) => Bounds {
            from: vec![from.clone()],
            to: vec![to.clone()],
            through: vec![],
        },
        None => match a.input.as_ref() {
            LogicalPlan::Filter(f) => Bounds::of(&f.predicate, args.time),
            _ => Bounds::default(),
        },
    };
    let columns = a.schema.columns();
    let (groups, values) = columns.split_at(group_columns(a));
    let bucket = &groups[at];
    let series: Vec<Expr> = groups
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != at)
        .map(|(_, c)| column(c))
        .collect();
    let zone = args.zone.cloned();

    let mut bucket_args = vec![args.width.clone(), args.time.clone()];
    bucket_args.extend(zone.clone());
    let time_bucket = ScalarUDF::new_from_impl(super::bucket::TimeBucket::new());
    let mut group_expr = a.group_expr.clone();
    group_expr[at] = time_bucket.call(bucket_args).alias(bucket.name.clone());
    let rows = LogicalPlanBuilder::from(a.input.clone())
        .filter(args.time.clone().is_not_null())?
        .build()?;
    let rows = Aggregate::try_new(Arc::new(rows), group_expr, a.aggr_expr.clone())?;
    let mut plan = LogicalPlanBuilder::from(LogicalPlan::Aggregate(rows));
    if let Some(having) = having {
        plan = plan.filter(having)?;
    }

    let next_to = |e: Expr| {
        e.partition_by(series.clone())
            .order_by(vec![column(bucket).sort(true, true)])
            .build()
    };
    let plan = plan.window([
        next_to(lag(column(bucket), Some(1), None))?.alias(BEFORE),
        next_to(lead(column(bucket), Some(1), None))?.alias(AFTER),
    ])?;

    let none = cast(lit(ScalarValue::Null), kind.clone());
    let one = |all: Vec<Expr>, join: fn(Vec<Expr>) -> Expr| {
        let mut all: Vec<_> = all.into_iter().map(|e| cast(e, kind.clone())).collect();
        match all.len() {
            0 => none.clone(),
            1 => all.remove(0),
            _ => join(all),
        }
    };
    let grid = ScalarUDF::new_from_impl(Grid {
        signature: Signature::any(8, Volatility::Immutable),
        added: Added(added.clone()),
    });
    let grid = grid.call(vec![
        match args.width.get_type(schema)? {
            t if is_text(&t) => cast(args.width.clone(), DataType::Utf8),
            t => cast(args.width.clone(), width_type(GAPFILL, &t)?),
        },
        zone.map_or(lit(ScalarValue::Utf8(None)), |z| cast(z, DataType::Utf8)),
        column(bucket),
        Expr::Column(Column::from_name(BEFORE)),
        Expr::Column(Column::from_name(AFTER)),
        one(range.from, greatest),
        one(range.to, least),
        one(range.through, least),
    ]);
    let mut with_grid: Vec<Expr> = columns.iter().map(column).collect();
    with_grid.push(grid.alias(GRID));
    let plan = plan.project(with_grid)?.unnest_column_with_options(
        Column::from_name(GRID),
        UnnestOptions::new().with_preserve_nulls(false),
    )?;

    // Only the row of its own bucket keeps the values.
    let own = column(bucket).eq(Expr::Column(Column::from_name(GRID)));
    let mut out = Vec::with_capacity(columns.len());
    for (i, c) in groups.iter().enumerate() {
        out.push(if i == at {
            named(Expr::Column(Column::from_name(GRID)), c)
        } else {
            column(c)
        });
    }
    for c in values {
        out.push(named(when(own.clone(), column(c)).end()?, c));
    }
    plan.project(out)?.build()
}

/// What `WHERE` says about the time.
#[derive(Default)]
struct Bounds {
    from: Vec<Expr>,
    /// Without the end itself.
    to: Vec<Expr>,
    /// With the end itself.
    through: Vec<Expr>,
}

impl Bounds {
    fn of(predicate: &Expr, time: &Expr) -> Self {
        let mut out = Self::default();
        let mut parts = vec![predicate];
        while let Some(part) = parts.pop() {
            match part {
                Expr::BinaryExpr(BinaryExpr {
                    left,
                    op: Operator::And,
                    right,
                }) => parts.extend([left.as_ref(), right.as_ref()]),
                Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                    if left.as_ref() == time {
                        out.add(*op, right);
                    } else if let (true, Some(op)) = (right.as_ref() == time, op.swap()) {
                        out.add(op, left);
                    }
                }
                Expr::Between(Between {
                    expr,
                    negated: false,
                    low,
                    high,
                }) if expr.as_ref() == time => {
                    out.add(Operator::GtEq, low);
                    out.add(Operator::LtEq, high);
                }
                _ => {}
            }
        }
        out
    }

    fn add(&mut self, op: Operator, bound: &Expr) {
        let mut fixed = bound.column_refs().is_empty() && !bound.is_volatile();
        let _ = bound.apply(|e| {
            fixed &= !matches!(e, Expr::OuterReferenceColumn(..));
            if let Expr::ScalarSubquery(q) = e {
                fixed &= q.outer_ref_columns.is_empty();
            }
            Ok(TreeNodeRecursion::Continue)
        });
        if !fixed {
            return;
        }
        match op {
            Operator::Gt | Operator::GtEq => self.from.push(bound.clone()),
            Operator::Lt => self.to.push(bound.clone()),
            Operator::LtEq => self.through.push(bound.clone()),
            _ => {}
        }
    }
}

/// The columns of the bucket and of the series, if the rows of `plan` come
/// from a gap filling grouping, possibly through window functions or HAVING.
fn filled(mut plan: &LogicalPlan) -> Result<Option<(Column, Vec<Expr>)>> {
    loop {
        plan = match plan {
            LogicalPlan::Window(w) => &w.input,
            LogicalPlan::Filter(f) => &f.input,
            LogicalPlan::Aggregate(a) => {
                return Ok(gapfill(a)?.map(|at| {
                    let mut groups = a.schema.columns();
                    groups.truncate(group_columns(a));
                    let bucket = groups.remove(at);
                    (bucket, groups.iter().map(column).collect())
                }))
            }
            _ => return Ok(None),
        }
    }
}

/// Put the steps for `locf` and `interpolate` below a node that uses them.
fn fill_values(node: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let input = match &node {
        LogicalPlan::Projection(p) => p.input.clone(),
        LogicalPlan::Window(w) => w.input.clone(),
        _ => return Ok(Transformed::no(node)),
    };
    let mut wanted = false;
    node.apply_expressions(|e| {
        e.apply(|e| {
            wanted |= marker(e).is_some_and(|(name, _)| name != GAPFILL);
            Ok(TreeNodeRecursion::Continue)
        })
    })?;
    if !wanted {
        return Ok(Transformed::no(node));
    }
    let Some((bucket, series)) = filled(&input)? else {
        return Ok(Transformed::no(node)); // `check` refuses it
    };

    let carry = Arc::new(WindowUDF::new_from_impl(Changes::new(Kind::Carry)));
    // One list for each direction, since a step has one order.
    let mut steps: [Vec<Expr>; 2] = Default::default();
    // Each step makes the rows wider, so no name comes twice.
    let width = input.schema().fields().len();
    // The last known value of `e`, from the start or from the end.
    let mut known = |e: Expr, forward: bool| -> Result<Expr> {
        let call = WindowFunction::new(WindowFunctionDefinition::WindowUDF(carry.clone()), vec![e]);
        let call = Expr::from(call)
            .partition_by(series.clone())
            .order_by(vec![Sort::new(column(&bucket), forward, true)])
            .build()?;
        let name = format!("__filled_{}", width + steps[0].len() + steps[1].len());
        steps[usize::from(forward)].push(call.alias(name.clone()));
        Ok(Expr::Column(Column::from_name(name)))
    };
    let mut replace = |e: Expr| -> Result<Transformed<Expr>> {
        let Some((name, call)) = marker(&e) else {
            return Ok(Transformed::no(e));
        };
        let [value] = call.args.as_slice() else {
            return plan_err!("{name} needs one value");
        };
        if name == LOCF {
            return Ok(Transformed::yes(known(value.clone(), true)?));
        }
        if name != INTERPOLATE {
            return Ok(Transformed::no(e));
        }
        let value = cast(value.clone(), DataType::Float64);
        let at = when(value.clone().is_not_null(), column(&bucket)).end()?;
        let args = vec![
            value.clone(),
            column(&bucket),
            known(at.clone(), true)?,
            known(value.clone(), true)?,
            known(at, false)?,
            known(value, false)?,
        ];
        let between = ScalarUDF::new_from_impl(Line {
            signature: Signature::any(6, Volatility::Immutable),
        });
        Ok(Transformed::yes(between.call(args)))
    };

    let names = NamePreserver::new(&node);
    let mut exprs = vec![];
    for e in node.expressions() {
        let name = names.save(&e);
        exprs.push(name.restore(e.transform_up(&mut replace)?.data));
    }
    let mut below = LogicalPlanBuilder::from(input);
    for step in steps.into_iter().filter(|s| !s.is_empty()) {
        below = below.window(step)?;
    }
    let below = Arc::new(below.build()?);
    Ok(Transformed::yes(match node {
        LogicalPlan::Projection(_) => LogicalPlan::Projection(Projection::try_new(exprs, below)?),
        _ => LogicalPlan::Window(Window::try_new(exprs, below)?),
    }))
}

// ------------------------------------------------------------- functions

/// How many buckets were added so far, for one query.
#[derive(Debug, Clone)]
struct Added(Arc<AtomicU64>);

impl PartialEq for Added {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Added {}

impl std::hash::Hash for Added {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.0).hash(state);
    }
}

impl Added {
    fn one_more(&self) -> Result<()> {
        if self.0.fetch_add(1, Ordering::Relaxed) >= MAX_ADDED {
            return exec_err!(
                "filling the gaps would add more than {MAX_ADDED} rows; \
                 use wider buckets or a shorter range of time"
            );
        }
        Ok(())
    }
}

/// `grid(width, zone, bucket, before, after, from, to, through)`: the bucket
/// itself, the empty ones up to the next one, and for the first and last
/// bucket of a series those up to the ends of the range.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Grid {
    signature: Signature,
    added: Added,
}

impl ScalarUDFImpl for Grid {
    fn name(&self) -> &str {
        GRID
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        Ok(DataType::new_list(types[2].clone(), true))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let kind = args.args[2].data_type();
        let zone = match constant(GAPFILL, &args.args[1])? {
            ScalarValue::Utf8(None) => None,
            zone => Some(zone),
        };
        let (unit, zone) = unit_and_zone(&kind, zone)?;
        let buckets = Buckets::new(constant(GAPFILL, &args.args[0])?, unit, zone, None)?;
        let columns = args.args[2..]
            .iter()
            .map(|a| whole_numbers(&a.to_array(args.number_rows)?))
            .collect::<Result<Vec<_>>>()?;
        let get = |c: usize, row: usize| columns[c].is_valid(row).then(|| columns[c].value(row));
        let around = |at: i64| buckets.around(at).ok_or_else(out_of_range);

        let mut out: Vec<i64> = Vec::with_capacity(args.number_rows);
        let mut lengths = Vec::with_capacity(args.number_rows);
        for row in 0..args.number_rows {
            let start = out.len();
            if let Some(bucket) = get(0, row) {
                if let (None, Some(from)) = (get(1, row), get(3, row)) {
                    let (mut at, mut next) = around(from)?;
                    while at < bucket {
                        self.added.one_more()?;
                        out.push(at);
                        (at, next) = around(next)?;
                    }
                }
                out.push(bucket);
                let (after, to, through) = (get(2, row), get(4, row), get(5, row));
                if after.is_some() || to.is_some() || through.is_some() {
                    let goes_on = |at: i64| match after {
                        Some(after) => at < after,
                        None => to.is_none_or(|t| at < t) && through.is_none_or(|t| at <= t),
                    };
                    let mut at = around(bucket)?.1;
                    while goes_on(at) {
                        self.added.one_more()?;
                        out.push(at);
                        at = around(at)?.1;
                    }
                }
            }
            lengths.push(out.len() - start);
        }
        let DataType::Timestamp(_, own) = &kind else {
            return exec_err!("times expected, not {kind}");
        };
        let values = times(Int64Array::from(out), unit, own.clone());
        let item = Arc::new(Field::new_list_field(kind.clone(), true));
        let offsets = OffsetBuffer::from_lengths(lengths);
        let list = ListArray::try_new(item, offsets, values, None)?;
        Ok(ColumnarValue::Array(Arc::new(list)))
    }
}

/// At least as many buckets as `Grid` can give for each row.
pub(crate) fn most_buckets(args: &[ColumnarValue], rows: usize) -> Result<Vec<u64>> {
    let kind = args[2].data_type();
    let (unit, _) = unit_and_zone(&kind, None)?;
    let buckets = Buckets::new(constant(GAPFILL, &args[0])?, unit, None, None)?;
    // Clocks can change, but never by half of a day and a bucket.
    let shortest = (buckets.around(0).map_or(1, |(start, end)| end - start) / 2).max(1) as u64;
    let columns = args[2..]
        .iter()
        .map(|a| whole_numbers(&a.to_array(rows)?))
        .collect::<Result<Vec<_>>>()?;
    let most = |row: usize| {
        let known = columns.iter().filter(|c| c.is_valid(row));
        let (low, high) = known.fold((i64::MAX, i64::MIN), |(low, high), c| {
            (low.min(c.value(row)), high.max(c.value(row)))
        });
        if low > high {
            return 0;
        }
        (high.abs_diff(low) / shortest).min(MAX_ADDED) + 4
    };
    Ok((0..rows).map(most).collect())
}

/// `line(value, time, time0, value0, time1, value1)`: the value, or the one
/// on the straight line between the known ones on both sides.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Line {
    signature: Signature,
}

impl ScalarUDFImpl for Line {
    fn name(&self) -> &str {
        "__line"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        let times = |i: usize| whole_numbers(&arrays[i]);
        let numbers = |i: usize| arrays[i].as_primitive::<Float64Type>();
        let (at, t0, t1) = (times(1)?, times(2)?, times(4)?);
        let (value, v0, v1) = (numbers(0), numbers(3), numbers(5));
        let line = (0..value.len()).map(|r| {
            if value.is_valid(r) {
                return Some(value.value(r));
            }
            let known = [&t0 as &dyn Array, &t1, v0, v1];
            if known.iter().any(|a| a.is_null(r)) {
                return None;
            }
            let (from, to) = (i128::from(t0.value(r)), i128::from(t1.value(r)));
            let part = (i128::from(at.value(r)) - from) as f64 / (to - from) as f64;
            let (a, b) = (v0.value(r), v1.value(r));
            // Never outside of `a` and `b`, and no overflow between them.
            Some(a * (1.0 - part) + b * part)
        });
        Ok(ColumnarValue::Array(Arc::new(Float64Array::from_iter(
            line,
        ))))
    }
}
