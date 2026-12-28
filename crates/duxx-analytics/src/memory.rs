//! Memory that DataFusion does not count by itself.
//!
//! DataFusion counts what sorts, groupings and joins hold on to. It does not
//! count what an expression builds, so `repeat('x', 1000000000)` would run
//! under any limit. Three checks close that:
//!
//! 1. Every function call and `||` goes through a [`Guard`]. It works out the
//!    most memory the call can need *before* running it, runs it on fewer rows
//!    at a time if that is a lot, and refuses if one row alone does not fit.
//!    Large results then count towards the limit for as long as they exist.
//! 2. A literal must fit when repeated for a whole batch of rows.
//! 3. So must any value entering a step that can copy it into many rows, such
//!    as a join ([`Between`]).

use arrow::array::{Array, ArrayRef, AsArray, OffsetSizeTrait};
use arrow::compute::{cast, concat};
use arrow::datatypes::{DataType, Field, FieldRef, Int64Type, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{exec_err, plan_err, resources_datafusion_err, Result, ScalarValue};
use datafusion::error::DataFusionError;
use datafusion::execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::interval_arithmetic::Interval;
use datafusion::logical_expr::preimage::PreimageResult;
use datafusion::logical_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion::logical_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion::logical_expr::type_coercion::binary::BinaryTypeCoercer;
use datafusion::logical_expr::{
    BinaryExpr, ColumnarValue, Documentation, Expr, ExpressionPlacement, LogicalPlan, Operator,
    ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, StructFieldMapping,
    Volatility,
};
use datafusion::physical_expr::expressions::{BinaryExpr as PhysicalBinary, Column, Literal};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
    ReplaceChildrenOptions,
};
use futures::StreamExt;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Results and needs below this are let through uncounted.
const SMALL: u64 = 256 << 10;
/// Literals up to this size are always fine.
const MIN_WIDTH: u64 = 1024;
/// Counted per value, for offsets, views and rounding.
const PER_VALUE: u64 = 16;

/// The engine's memory limit, as the checks here see it.
#[derive(Debug, Clone)]
pub(crate) struct Budget {
    pool: Arc<dyn MemoryPool>,
    limit: u64,
    /// Widest value that fits when repeated for a batch of rows.
    width: u64,
}

impl Budget {
    pub(crate) fn limit(&self) -> u64 {
        self.limit
    }

    pub(crate) fn new(pool: Arc<dyn MemoryPool>, limit: usize, batch_rows: usize) -> Self {
        let limit = limit as u64;
        Self {
            pool,
            limit,
            width: (limit / batch_rows as u64).max(MIN_WIDTH),
        }
    }

    fn reservation(&self) -> MemoryReservation {
        MemoryConsumer::new("expressions").register(&self.pool)
    }

    /// Count `array` towards the limit until its memory is freed.
    fn hold(&self, array: &dyn Array) -> Result<()> {
        if array.get_buffer_memory_size() as u64 <= SMALL {
            return Ok(());
        }
        array.claim(&Counted(self.pool.clone()));
        if self.pool.reserved() as u64 > self.limit {
            return Err(too_big());
        }
        Ok(())
    }

    fn part_size(&self) -> u64 {
        (self.limit / 8).max(SMALL)
    }

    /// Split `rows` so that each part needs little of the limit. A part of one
    /// row may need all of it.
    fn part(&self, needs: &[u64], start: usize) -> Range<usize> {
        let mut total = 0u64;
        let mut end = start;
        while end < needs.len() {
            total = total.saturating_add(needs[end]);
            if end > start && total > self.part_size() {
                break;
            }
            end += 1;
        }
        start..end
    }
}

fn too_big() -> DataFusionError {
    resources_datafusion_err!("a value or an intermediate result is too large")
}

fn sum(needs: &[u64]) -> u64 {
    needs.iter().fold(0, |a, b| a.saturating_add(*b))
}

fn size(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

/// Lets Arrow buffers count themselves in DataFusion's pool.
#[derive(Debug)]
struct Counted(Arc<dyn MemoryPool>);

#[derive(Debug)]
struct Share(MemoryReservation);

impl arrow_buffer::MemoryPool for Counted {
    fn reserve(&self, size: usize) -> Box<dyn arrow_buffer::MemoryReservation> {
        let share = MemoryConsumer::new("values").register(&self.0);
        share.grow(size);
        Box::new(Share(share))
    }
    fn available(&self) -> isize {
        match self.0.memory_limit() {
            MemoryLimit::Finite(limit) => limit as isize - self.0.reserved() as isize,
            _ => isize::MAX,
        }
    }
    fn used(&self) -> usize {
        self.0.reserved()
    }
    fn capacity(&self) -> usize {
        match self.0.memory_limit() {
            MemoryLimit::Finite(limit) => limit,
            _ => usize::MAX,
        }
    }
}

impl arrow_buffer::MemoryReservation for Share {
    fn size(&self) -> usize {
        self.0.size()
    }
    fn resize(&mut self, size: usize) {
        self.0.resize(size);
    }
}

/// Counts nothing. Claiming for it ends an earlier claim.
#[derive(Debug)]
struct Uncounted;

#[derive(Debug)]
struct NoShare(usize);

impl arrow_buffer::MemoryPool for Uncounted {
    fn reserve(&self, size: usize) -> Box<dyn arrow_buffer::MemoryReservation> {
        Box::new(NoShare(size))
    }
    fn available(&self) -> isize {
        isize::MAX
    }
    fn used(&self) -> usize {
        0
    }
    fn capacity(&self) -> usize {
        usize::MAX
    }
}

impl arrow_buffer::MemoryReservation for NoShare {
    fn size(&self) -> usize {
        self.0
    }
    fn resize(&mut self, size: usize) {
        self.0 = size;
    }
}

/// Stop counting rows that now belong to the caller.
pub(crate) fn hand_over(batch: &RecordBatch) {
    for column in batch.columns() {
        column.claim(&Uncounted);
    }
}

// ---------------------------------------------------------------- widths

/// Add the bytes each row of `array` takes when copied out. A string view
/// counts with its text if `views` is set, and as a mere pointer otherwise.
fn add_widths(array: &dyn Array, views: bool, out: &mut [u64]) {
    debug_assert_eq!(array.len(), out.len());
    fn offsets<O: OffsetSizeTrait>(offsets: &[O], out: &mut [u64]) {
        for (out, pair) in out.iter_mut().zip(offsets.windows(2)) {
            *out += (pair[1].as_usize() - pair[0].as_usize()) as u64 + PER_VALUE;
        }
    }
    /// `offsets` count values of `child`.
    fn nested<O: OffsetSizeTrait>(o: &[O], child: &dyn Array, views: bool, out: &mut [u64]) {
        let first = o[0].as_usize();
        let len = o[o.len() - 1].as_usize() - first;
        let mut widths = vec![PER_VALUE; len];
        add_widths(child.slice(first, len).as_ref(), views, &mut widths);
        for (out, pair) in out.iter_mut().zip(o.windows(2)) {
            let range = pair[0].as_usize() - first..pair[1].as_usize() - first;
            *out = out.saturating_add(sum(&widths[range])) + PER_VALUE;
        }
    }
    let each = |out: &mut [u64], bytes: u64| out.iter_mut().for_each(|o| *o += bytes);
    match array.data_type() {
        DataType::Utf8 => offsets(array.as_string::<i32>().value_offsets(), out),
        DataType::LargeUtf8 => offsets(array.as_string::<i64>().value_offsets(), out),
        DataType::Binary => offsets(array.as_binary::<i32>().value_offsets(), out),
        DataType::LargeBinary => offsets(array.as_binary::<i64>().value_offsets(), out),
        DataType::Utf8View | DataType::BinaryView if !views => each(out, PER_VALUE),
        // The low half of a view is the length.
        DataType::Utf8View => add_views(array.as_string_view().views(), out),
        DataType::BinaryView => add_views(array.as_binary_view().views(), out),
        DataType::List(_) => {
            let a = array.as_list::<i32>();
            nested(a.value_offsets(), a.values(), views, out);
        }
        DataType::LargeList(_) => {
            let a = array.as_list::<i64>();
            nested(a.value_offsets(), a.values(), views, out);
        }
        DataType::Map(..) => {
            let a = array.as_map();
            nested(a.value_offsets(), a.entries(), views, out);
        }
        DataType::FixedSizeList(_, n) => {
            let a = array.as_fixed_size_list();
            let n = *n as usize;
            if n > 0 {
                let mut widths = vec![PER_VALUE; a.len() * n];
                add_widths(a.values(), views, &mut widths);
                for (out, w) in out.iter_mut().zip(widths.chunks(n)) {
                    *out = out.saturating_add(sum(w));
                }
            }
        }
        DataType::Struct(_) => {
            for column in array.as_struct().columns() {
                add_widths(column, views, out);
            }
        }
        DataType::Dictionary(..) => {
            let a = array.as_any_dictionary();
            let mut widths = vec![0; a.values().len()];
            add_widths(a.values(), views, &mut widths);
            for (out, key) in out.iter_mut().zip(a.normalized_keys()) {
                *out += widths.get(key).copied().unwrap_or(0) + PER_VALUE;
            }
        }
        DataType::Null => {}
        other => match fixed_width(other) {
            Some(bytes) => each(out, bytes),
            // Unions, runs and list views: assume the worst for each row.
            None => each(out, array.get_array_memory_size() as u64),
        },
    }
}

fn scalar_width(value: &ScalarValue) -> Result<u64> {
    let mut width = [0];
    add_widths(value.to_array()?.as_ref(), true, &mut width);
    Ok(width[0])
}

fn add_views(views: &[u128], out: &mut [u64]) {
    for (out, view) in out.iter_mut().zip(views) {
        *out += u64::from(*view as u32) + PER_VALUE;
    }
}

/// Bytes per value of types whose values all have the same size.
fn fixed_width(t: &DataType) -> Option<u64> {
    match t {
        DataType::Null | DataType::Boolean => Some(1),
        DataType::FixedSizeBinary(n) => Some(*n as u64),
        DataType::FixedSizeList(f, n) => {
            Some((*n as u64).saturating_mul(fixed_width(f.data_type())?))
        }
        DataType::Struct(fields) => fields.iter().try_fold(0u64, |total, f| {
            Some(total.saturating_add(fixed_width(f.data_type())?))
        }),
        other => other.primitive_width().map(|w| w as u64),
    }
}

/// The least a value of this type takes, whatever it holds.
fn least_width(t: &DataType) -> u64 {
    match t {
        DataType::FixedSizeBinary(n) => *n as u64,
        DataType::FixedSizeList(f, n) => (*n as u64).saturating_mul(least_width(f.data_type())),
        DataType::Struct(fields) => fields.iter().fold(0, |total: u64, f| {
            total.saturating_add(least_width(f.data_type()))
        }),
        _ => 1,
    }
}

// ------------------------------------------------- what a function can need

/// How large the result of a function can get.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Growth {
    /// At most this many times the size of all arguments together.
    Times(u64),
    Repeat,
    Pad,
    Series,
    ArrayRepeat,
    ArrayResize,
    ArrayToString,
    /// Text for each match of a pattern: subject, pattern, replacement.
    Substitute,
    /// Each element that matches is replaced: array, from, to.
    ArraySubstitute,
    /// A format string: a few letters can stand for a long text.
    Format,
    /// The buckets between two times.
    Buckets,
}

/// Functions not named here get the last arm. The test
/// `every_function_has_been_judged` fails when DataFusion adds one.
fn growth(name: &str) -> Growth {
    match name {
        "repeat" => Growth::Repeat,
        "lpad" | "rpad" => Growth::Pad,
        "range" | "generate_series" => Growth::Series,
        "array_repeat" => Growth::ArrayRepeat,
        "array_resize" => Growth::ArrayResize,
        "array_to_string" => Growth::ArrayToString,
        "replace" | "regexp_replace" => Growth::Substitute,
        "array_replace" | "array_replace_n" | "array_replace_all" => Growth::ArraySubstitute,
        "to_char" => Growth::Format,
        crate::time::GRID => Growth::Buckets,
        // One value of 16 bytes or more for each byte of text.
        "string_to_array" | "regexp_match" => Growth::Times(24),
        // The separator goes between all other arguments.
        "concat_ws" => Growth::Times(0),
        "||" | "concat" => Growth::Times(1),
        _ => Growth::Times(4),
    }
}

/// Arguments, reduced to what decides the size of a result.
struct Shape {
    /// Bytes per row for each argument; one entry if it is the same for all.
    widths: Vec<Vec<u64>>,
    /// Arguments that may be counts, times or steps.
    numbers: Vec<Option<ArrayRef>>,
}

impl Shape {
    fn new(args: &[ColumnarValue]) -> Result<Self> {
        let mut widths = Vec::with_capacity(args.len());
        let mut numbers = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                ColumnarValue::Array(a) => {
                    let mut w = vec![0; a.len()];
                    add_widths(a, true, &mut w);
                    widths.push(w);
                    numbers.push(Some(a.clone()));
                }
                ColumnarValue::Scalar(s) => {
                    widths.push(vec![scalar_width(s)?]);
                    // Only small scalars can be numbers or times.
                    let small = s.data_type().is_numeric()
                        || s.data_type().is_temporal()
                        || matches!(s, ScalarValue::Null);
                    numbers.push(small.then(|| s.to_array()).transpose()?);
                }
            }
        }
        Ok(Self { widths, numbers })
    }

    fn width(&self, arg: usize, row: usize) -> u64 {
        match self.widths.get(arg) {
            Some(w) if w.len() == 1 => w[0],
            Some(w) => w[row],
            None => 0,
        }
    }

    /// The length of a text argument.
    fn text(&self, arg: usize, row: usize) -> u64 {
        self.width(arg, row).saturating_sub(PER_VALUE)
    }

    fn all(&self, row: usize) -> u64 {
        (0..self.widths.len()).fold(0, |a, i| a.saturating_add(self.width(i, row)))
    }

    /// An argument as whole numbers of type `to`.
    fn numbers(&self, arg: usize, to: &DataType) -> Option<Numbers> {
        let a = self.numbers.get(arg)?.as_ref()?;
        let a = cast(a, to).ok()?;
        let a = cast(&a, &DataType::Int64).ok()?;
        Some(Numbers(a))
    }

    fn count(&self, arg: usize) -> Option<Numbers> {
        self.numbers(arg, &DataType::Int64)
    }
}

struct Numbers(ArrayRef);

impl Numbers {
    fn at(&self, row: usize) -> i64 {
        let a = self.0.as_primitive::<Int64Type>();
        let row = if a.len() == 1 { 0 } else { row };
        if a.is_null(row) {
            0
        } else {
            a.value(row)
        }
    }

    fn positive(&self, row: usize) -> u64 {
        self.at(row).max(0) as u64
    }
}

/// The sum of what `add_widths` gives, quicker where that is possible.
fn total_width(array: &dyn Array) -> u64 {
    fn text<O: OffsetSizeTrait>(o: &[O]) -> u64 {
        (o[o.len() - 1].as_usize() - o[0].as_usize()) as u64
    }
    let each = array.len() as u64 * PER_VALUE;
    match array.data_type() {
        DataType::Utf8 => text(array.as_string::<i32>().value_offsets()) + each,
        DataType::LargeUtf8 => text(array.as_string::<i64>().value_offsets()) + each,
        DataType::Utf8View => {
            let views = array.as_string_view().views();
            views.iter().map(|v| u64::from(*v as u32)).sum::<u64>() + each
        }
        _ => {
            let mut widths = vec![0; array.len()];
            add_widths(array, true, &mut widths);
            sum(&widths)
        }
    }
}

impl Growth {
    /// The sum of `needs`, where it can be had without looking at each row.
    fn total(self, args: &[ColumnarValue], rows: usize) -> Result<Option<u64>> {
        let rows = rows as u64;
        let width = |arg: &ColumnarValue| match arg {
            ColumnarValue::Array(a) => Ok(total_width(a)),
            ColumnarValue::Scalar(s) => {
                Ok::<_, DataFusionError>(scalar_width(s)?.saturating_mul(rows))
            }
        };
        let grown = match (self, args) {
            (Growth::Times(0), _) => return Ok(None),
            (Growth::Times(k), _) => k,
            (Growth::Substitute, [_, _, ColumnarValue::Scalar(to), ..]) => {
                let to = scalar_width(to)?.saturating_sub(PER_VALUE) + 1;
                let all = args
                    .iter()
                    .map(width)
                    .try_fold(0u64, |a, w| Ok::<_, DataFusionError>(a.saturating_add(w?)))?;
                let text = width(&args[0])?.saturating_mul(to).saturating_mul(2);
                return Ok(Some(
                    text.saturating_add(all)
                        .saturating_add(rows * PER_VALUE * 4),
                ));
            }
            _ => return Ok(None),
        };
        let mut all = 0u64;
        for arg in args {
            all = all.saturating_add(width(arg)?);
        }
        let need = all.saturating_mul(grown + 1);
        Ok(Some(need.saturating_add(rows * PER_VALUE * 4)))
    }

    /// The most bytes each row can need, including its share of arguments
    /// that the function may first copy into every row.
    fn needs(self, args: &[ColumnarValue], rows: usize) -> Result<Vec<u64>> {
        let s = Shape::new(args)?;
        // A count that cannot be read as a number is one the function rejects.
        let times = |arg: usize, f: &dyn Fn(usize, u64) -> u64| -> Vec<u64> {
            match s.count(arg) {
                Some(n) => (0..rows).map(|r| f(r, n.positive(r))).collect(),
                None => vec![0; rows],
            }
        };
        let grown: Vec<u64> = match self {
            Growth::Times(0) => {
                let n = args.len() as u64;
                (0..rows)
                    .map(|r| s.width(0, r).saturating_mul(n).saturating_add(s.all(r)))
                    .collect()
            }
            Growth::Times(k) => (0..rows).map(|r| s.all(r).saturating_mul(k)).collect(),
            Growth::Repeat => times(1, &|r, n| n.saturating_mul(s.text(0, r)).saturating_mul(2)),
            Growth::Pad => times(1, &|r, n| n.saturating_mul(s.text(2, r).max(4))),
            Growth::Series => (series(&s, args, rows)).into_iter().collect(),
            Growth::ArrayRepeat => times(1, &|r, n| {
                n.saturating_mul(s.width(0, r).saturating_add(PER_VALUE))
                    .saturating_mul(2)
            }),
            Growth::ArrayResize => times(1, &|r, n| {
                n.saturating_mul(s.width(2, r).saturating_add(PER_VALUE))
                    .saturating_mul(2)
            }),
            Growth::ArrayToString => (0..rows)
                .map(|r| {
                    let values = s.width(0, r) / PER_VALUE + 1;
                    let each = s.text(1, r).saturating_add(s.text(2, r)) + 64;
                    values.saturating_mul(each)
                })
                .collect(),
            Growth::Substitute => (0..rows)
                .map(|r| {
                    // At most one match per byte; `$0` can bring the text back.
                    let text = s.text(0, r) + 1;
                    text.saturating_mul(s.text(2, r) + 1).saturating_mul(2)
                })
                .collect(),
            Growth::ArraySubstitute => (0..rows)
                .map(|r| (s.width(0, r) / PER_VALUE + 1).saturating_mul(s.width(2, r) + PER_VALUE))
                .collect(),
            Growth::Buckets => (crate::time::most_buckets(args, rows)?.into_iter())
                .map(|n| n.saturating_mul(PER_VALUE))
                .collect(),
            Growth::Format => (0..rows).map(|r| s.text(1, r).saturating_mul(40)).collect(),
        };
        Ok(grown
            .into_iter()
            .enumerate()
            .map(|(r, n)| n.saturating_add(s.all(r)).saturating_add(PER_VALUE * 4))
            .collect())
    }
}

/// Bytes of `range(start, stop, step)` per row.
fn series(s: &Shape, args: &[ColumnarValue], rows: usize) -> Vec<u64> {
    let nanos = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let dated = args.first().is_some_and(|a| a.data_type().is_temporal());
    let bound = if dated { &nanos } else { &DataType::Int64 };
    let (start, stop) = match args.len() {
        1 => (None, s.numbers(0, bound)),
        _ => (s.numbers(0, bound), s.numbers(1, bound)),
    };
    let step = match (dated, args.get(2)) {
        (true, Some(a)) => a.to_array(rows).ok().map(|a| shortest(&a)),
        (false, Some(_)) => s
            .count(2)
            .map(|n| (0..rows).map(|r| n.at(r).unsigned_abs()).collect()),
        _ => None,
    };
    let Some(stop) = stop else {
        // Out of range for nanoseconds, or not a number: assume the worst
        // unless there is nothing to count.
        return vec![if dated { u64::MAX } else { 0 }; rows];
    };
    (0..rows)
        .map(|r| {
            let from = start.as_ref().map_or(0, |n| n.at(r));
            let distance = (i128::from(stop.at(r)) - i128::from(from)).unsigned_abs();
            let step = step.as_ref().map_or(1, |s| s[r]).max(1);
            let values = distance / u128::from(step) + 1;
            u64::try_from(values)
                .unwrap_or(u64::MAX)
                .saturating_mul(PER_VALUE + 8)
        })
        .collect()
}

/// The shortest time, in nanoseconds, that each interval can stand for.
fn shortest(intervals: &ArrayRef) -> Vec<u64> {
    use arrow::datatypes::{IntervalMonthDayNanoType, IntervalUnit};
    const HOUR: i128 = 3_600_000_000_000;
    let to = DataType::Interval(IntervalUnit::MonthDayNano);
    let Ok(a) = cast(intervals, &to) else {
        return vec![1; intervals.len()];
    };
    a.as_primitive::<IntervalMonthDayNanoType>()
        .iter()
        .map(|v| {
            let Some(v) = v else { return u64::MAX };
            // Parts of opposite sign can cancel out.
            let signs = [
                v.months.signum(),
                v.days.signum(),
                v.nanoseconds.signum() as i32,
            ];
            if signs.contains(&1) && signs.contains(&-1) {
                return 1;
            }
            let days = i128::from(v.months) * 28 + i128::from(v.days);
            let nanos = days * 23 * HOUR + i128::from(v.nanoseconds);
            u64::try_from(nanos.unsigned_abs()).unwrap_or(u64::MAX)
        })
        .collect()
}

// ------------------------------------------------------------- the guard

/// A function that is only run once its result is known to fit.
#[derive(Clone)]
struct Guard {
    inner: Arc<ScalarUDF>,
    growth: Growth,
    budget: Budget,
}

// Some DataFusion messages print functions this way.
impl std::fmt::Debug for Guard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.inner.name())
    }
}

// The budget is the same throughout an engine.
impl PartialEq for Guard {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}
impl Eq for Guard {}
impl Hash for Guard {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner.hash(state);
    }
}

pub(crate) fn guard(inner: Arc<ScalarUDF>, budget: &Budget) -> Arc<ScalarUDF> {
    // `get_field` copies nothing, and reading single fields from Parquet
    // depends on its being recognised.
    if inner.inner().is::<Guard>() || inner.name() == "get_field" {
        return inner;
    }
    Arc::new(ScalarUDF::new_from_impl(Guard {
        growth: growth(inner.name()),
        inner,
        budget: budget.clone(),
    }))
}

impl Guard {
    fn call(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let same = |a: &ColumnarValue| matches!(a, ColumnarValue::Scalar(_));
        let fixed = |t: &DataType| fixed_width(t).is_some_and(|w| w <= 64);
        if fixed(args.return_type()) && args.args.iter().all(|a| fixed(&a.data_type())) {
            return self.inner.invoke_with_args(args);
        }
        // With the same arguments for every row, functions compute one value.
        let once = !args.args.is_empty() && args.args.iter().all(same);
        let rows = if once { 1 } else { args.number_rows };
        let growth = if fixed(args.return_type()) {
            // Only what the function copies on the way.
            Growth::Times(1)
        } else {
            self.growth
        };
        // Looking at each row is only worth it if the batch may need a split.
        let quick = growth.total(&args.args, rows)?;
        let whole = quick.filter(|t| !once && *t <= self.budget.part_size());
        let needs = match whole {
            Some(_) => Vec::new(),
            None => growth.needs(&args.args, rows)?,
        };
        let total = whole.unwrap_or_else(|| sum(&needs));
        debug_assert!(quick.is_none_or(|q| q >= total));
        // One value for all rows: even a small one adds up when copied.
        if once && total > self.budget.width {
            return self.call_once(args, total);
        }
        if total <= SMALL {
            let out = self.inner.invoke_with_args(args)?;
            self.verify(&out, total);
            return Ok(out);
        }

        if whole.is_some() {
            let reserved = self.budget.reservation();
            reserved.try_grow(size(total))?;
            let out = self.inner.invoke_with_args(args)?;
            self.verify(&out, total);
            let out = out.into_array(rows)?;
            drop(reserved);
            self.budget.hold(&out)?;
            return Ok(ColumnarValue::Array(out));
        }

        let mut parts = Vec::new();
        let mut start = 0;
        while start < rows {
            let range = self.budget.part(&needs, start);
            let reserved = self.budget.reservation();
            let need = sum(&needs[range.clone()]);
            reserved.try_grow(size(need))?;
            let part = self.inner.invoke_with_args(slice(&args, &range))?;
            self.verify(&part, need);
            let part = part.into_array(range.len())?;
            drop(reserved);
            self.budget.hold(&part)?;
            parts.push(part);
            start = range.end;
        }
        if parts.len() == 1 {
            return Ok(ColumnarValue::Array(parts.remove(0)));
        }
        let reserved = self.budget.reservation();
        reserved.try_grow(parts.iter().map(|p| p.get_array_memory_size()).sum())?;
        let parts: Vec<&dyn Array> = parts.iter().map(|p| p.as_ref()).collect();
        let whole = concat(&parts)?;
        drop(reserved);
        self.budget.hold(&whole)?;
        Ok(ColumnarValue::Array(whole))
    }

    /// In debug builds, and so in every test: was the estimate high enough?
    fn verify(&self, out: &ColumnarValue, need: u64) {
        if cfg!(debug_assertions) {
            let array = match out {
                ColumnarValue::Array(a) => a.clone(),
                ColumnarValue::Scalar(s) => s.to_array().expect("a result is a valid value"),
            };
            let mut widths = vec![0; array.len()];
            add_widths(&array, true, &mut widths);
            let took = sum(&widths);
            assert!(took <= need, "{self:?} took {took}, not {need} bytes");
        }
    }

    fn call_once(&self, args: ScalarFunctionArgs, need: u64) -> Result<ColumnarValue> {
        let rows = args.number_rows;
        let reserved = self.budget.reservation();
        reserved.try_grow(size(need))?;
        let value = match self.inner.invoke_with_args(args)? {
            ColumnarValue::Scalar(value) => value,
            array => return Ok(array),
        };
        self.verify(&ColumnarValue::Scalar(value.clone()), need);
        let width = scalar_width(&value)?;
        if width <= self.budget.width {
            return Ok(ColumnarValue::Scalar(value));
        }
        // Only arrays can be counted, so make it one. Whoever used the scalar
        // would have had to.
        reserved.try_grow(size(width.saturating_mul(rows as u64)))?;
        let array = value.to_array_of_size(rows)?;
        drop((value, reserved));
        self.budget.hold(&array)?;
        Ok(ColumnarValue::Array(array))
    }
}

fn slice(args: &ScalarFunctionArgs, range: &Range<usize>) -> ScalarFunctionArgs {
    let cut = |a: &ColumnarValue| match a {
        ColumnarValue::Array(a) => ColumnarValue::Array(a.slice(range.start, range.len())),
        scalar => scalar.clone(),
    };
    ScalarFunctionArgs {
        args: args.args.iter().map(cut).collect(),
        arg_fields: args.arg_fields.clone(),
        number_rows: range.len(),
        return_field: args.return_field.clone(),
        config_options: args.config_options.clone(),
    }
}

impl ScalarUDFImpl for Guard {
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        self.call(args)
    }

    /// Results too wide for a literal are left for execution, where they are
    /// counted.
    fn should_evaluate_const(&self, args: &[&ScalarValue]) -> bool {
        let values: Vec<_> = args
            .iter()
            .map(|s| ColumnarValue::Scalar((*s).clone()))
            .collect();
        let need = self.growth.needs(&values, 1).map_or(u64::MAX, |n| n[0]);
        need <= self.budget.width && self.inner.should_evaluate_const(args)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let field = self.inner.return_field_from_args(args)?;
        if least_width(field.data_type()) > self.budget.width {
            return Err(too_big());
        }
        Ok(field)
    }

    fn simplify(&self, args: Vec<Expr>, info: &SimplifyContext) -> Result<ExprSimplifyResult> {
        Ok(match self.inner.simplify(args, info)? {
            ExprSimplifyResult::Simplified(e) => {
                ExprSimplifyResult::Simplified(guard_calls(e, &self.budget)?.data)
            }
            original => original,
        })
    }

    fn with_updated_config(&self, config: &datafusion::config::ConfigOptions) -> Option<ScalarUDF> {
        let inner = self.inner.inner().with_updated_config(config)?;
        Some(ScalarUDF::new_from_impl(Self {
            inner: Arc::new(inner),
            ..self.clone()
        }))
    }

    // The rest only passes the question on.
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn aliases(&self) -> &[String] {
        self.inner.aliases()
    }
    fn schema_name(&self, args: &[Expr]) -> Result<String> {
        self.inner.schema_name(args)
    }
    fn signature(&self) -> &Signature {
        self.inner.signature()
    }
    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        self.inner.return_type(types)
    }
    fn is_strict(&self) -> bool {
        self.inner.is_strict()
    }
    fn preimage(
        &self,
        args: &[Expr],
        lit: &Expr,
        info: &SimplifyContext,
    ) -> Result<PreimageResult> {
        self.inner.preimage(args, lit, info)
    }
    fn short_circuits(&self) -> bool {
        self.inner.short_circuits()
    }
    fn conditional_arguments<'a>(
        &self,
        args: &'a [Expr],
    ) -> Option<(Vec<&'a Expr>, Vec<&'a Expr>)> {
        self.inner.conditional_arguments(args)
    }
    fn evaluate_bounds(&self, input: &[&Interval]) -> Result<Interval> {
        self.inner.evaluate_bounds(input)
    }
    fn propagate_constraints(
        &self,
        interval: &Interval,
        inputs: &[&Interval],
    ) -> Result<Option<Vec<Interval>>> {
        self.inner.propagate_constraints(interval, inputs)
    }
    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        self.inner.output_ordering(inputs)
    }
    fn supports_range_key_locality_analysis(
        &self,
        types: &[DataType],
        literals: &[Option<&ScalarValue>],
    ) -> bool {
        self.inner
            .supports_range_key_locality_analysis(types, literals)
    }
    fn preserves_lex_ordering(&self, inputs: &[ExprProperties]) -> Result<bool> {
        self.inner.preserves_lex_ordering(inputs)
    }
    fn strictly_order_preserving(&self, inputs: &[ExprProperties]) -> Result<bool> {
        self.inner.strictly_order_preserving(inputs)
    }
    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        self.inner.coerce_types(types)
    }
    fn struct_field_mapping(&self, literals: &[Option<ScalarValue>]) -> Option<StructFieldMapping> {
        self.inner.struct_field_mapping(literals)
    }
    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }
    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        self.inner.placement(args)
    }
}

/// `a || b` on text, as a function, so that it can be guarded.
#[derive(Debug, PartialEq, Eq, Hash)]
struct Join {
    signature: Signature,
}

impl ScalarUDFImpl for Join {
    fn name(&self) -> &str {
        "||"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        BinaryTypeCoercer::new(&types[0], &Operator::StringConcat, &types[1]).get_result_type()
    }
    /// Must say the same as the operator does about whether the result can be
    /// null: plans with an aggregate above it are refused otherwise.
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let types: Vec<_> = args
            .arg_fields
            .iter()
            .map(|f| f.data_type().clone())
            .collect();
        let nullable = args.arg_fields.iter().any(|f| f.is_nullable());
        let out = self.return_type(&types)?;
        Ok(Arc::new(Field::new(self.name(), out, nullable)))
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let once = args
            .args
            .iter()
            .all(|a| matches!(a, ColumnarValue::Scalar(_)));
        let rows = if once { 1 } else { args.number_rows };
        // Text that is the same for all rows need not be copied into each.
        let (mut fields, mut columns) = (Vec::new(), Vec::new());
        let mut side = |arg: &ColumnarValue| match arg {
            ColumnarValue::Scalar(s) => Arc::new(Literal::new(s.clone())) as Arc<dyn PhysicalExpr>,
            ColumnarValue::Array(a) => {
                fields.push(Field::new("", a.data_type().clone(), true));
                columns.push(a.clone());
                Arc::new(Column::new("", columns.len() - 1)) as _
            }
        };
        let (left, right) = (side(&args.args[0]), side(&args.args[1]));
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )?;
        let out = PhysicalBinary::new(left, Operator::StringConcat, right)
            .evaluate(&batch)?
            .into_array(rows)?;
        Ok(if once {
            ColumnarValue::Scalar(ScalarValue::try_from_array(&out, 0)?)
        } else {
            ColumnarValue::Array(out)
        })
    }
}

/// Gives back its argument, or fails once the query is no longer wanted.
///
/// A join can go through billions of pairs without giving out a row, if its
/// condition rejects them all. The condition is then the only place to notice.
#[derive(Debug)]
struct UnlessStopped {
    signature: Signature,
    stopped: [CancellationToken; 2],
}

impl PartialEq for UnlessStopped {
    fn eq(&self, _: &Self) -> bool {
        true // there is one per query
    }
}
impl Eq for UnlessStopped {}
impl Hash for UnlessStopped {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

impl ScalarUDFImpl for UnlessStopped {
    fn name(&self) -> &str {
        "unless_stopped"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        Ok(types[0].clone())
    }
    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if self.stopped.iter().any(|s| s.is_cancelled()) {
            // Nobody is left to read this.
            return exec_err!("stopped");
        }
        Ok(args.args.remove(0))
    }
}

/// Let joins notice when any of `stopped` is cancelled. For optimised plans:
/// it hides the condition from the optimiser.
pub(crate) fn stoppable_joins(
    plan: LogicalPlan,
    stopped: [CancellationToken; 2],
) -> Result<LogicalPlan> {
    let check = ScalarUDF::new_from_impl(UnlessStopped {
        signature: Signature::any(1, Volatility::Immutable),
        stopped,
    });
    let plan = plan.transform_down_with_subqueries(|node| {
        Ok(match node {
            LogicalPlan::Join(mut join) if join.filter.is_some() => {
                join.filter = join.filter.map(|f| check.call(vec![f]));
                Transformed::yes(LogicalPlan::Join(join))
            }
            other => Transformed::no(other),
        })
    })?;
    Ok(plan.data)
}

// ------------------------------------------------------------ whole plans

fn guard_calls(e: Expr, budget: &Budget) -> Result<Transformed<Expr>> {
    e.transform_up(|e| {
        Ok(match e {
            Expr::ScalarFunction(call) => {
                let func = guard(call.func.clone(), budget);
                let new = !Arc::ptr_eq(&func, &call.func);
                let call = Expr::ScalarFunction(ScalarFunction::new_udf(func, call.args));
                Transformed::new_transformed(call, new)
            }
            other => Transformed::no(other),
        })
    })
}

/// Before optimising: guard every function call, since the optimiser already
/// computes constant ones.
pub(crate) fn guard_plan(plan: LogicalPlan, budget: &Budget) -> Result<LogicalPlan> {
    rewrite(plan, budget, false)
}

/// After optimising, when types are settled: guard what the optimiser put in,
/// and `||`, and check literals.
pub(crate) fn guard_optimized(plan: LogicalPlan, budget: &Budget) -> Result<LogicalPlan> {
    rewrite(plan, budget, true)
}

fn rewrite(plan: LogicalPlan, budget: &Budget, settled: bool) -> Result<LogicalPlan> {
    let join = guard(
        Arc::new(ScalarUDF::new_from_impl(Join {
            signature: Signature::any(2, Volatility::Immutable),
        })),
        budget,
    );
    let plan = plan.transform_down_with_subqueries(|node| {
        let names = NamePreserver::new(&node);
        let once = values_come_once(&node);
        node.map_expressions(|e| {
            e.apply(|e| {
                check(e, budget, settled, once)?;
                Ok(TreeNodeRecursion::Continue)
            })?;
            let name = names.save(&e);
            let mut out = guard_calls(e, budget)?;
            if settled {
                let joined = out.data.transform_up(|e| {
                    Ok(match e {
                        Expr::BinaryExpr(BinaryExpr {
                            left,
                            op: Operator::StringConcat,
                            right,
                        }) => Transformed::yes(join.call(vec![*left, *right])),
                        other => Transformed::no(other),
                    })
                })?;
                out = Transformed::new_transformed(
                    joined.data,
                    out.transformed || joined.transformed,
                );
            }
            Ok(out.update_data(|e| name.restore(e)))
        })
    })?;
    Ok(plan.data)
}

/// Whether a value written in this step is in one row only, as in `VALUES` and
/// in a `SELECT` without a table. Steps above it that could copy the row are
/// checked by [`check_widths`].
fn values_come_once(node: &LogicalPlan) -> bool {
    match node {
        LogicalPlan::Values(_) => true,
        LogicalPlan::Projection(p) => {
            matches!(p.input.as_ref(), LogicalPlan::EmptyRelation(_))
        }
        _ => false,
    }
}

fn check(e: &Expr, budget: &Budget, settled: bool, once: bool) -> Result<()> {
    let width = match e {
        Expr::Literal(value, _) if once && settled && scalar_width(value)? <= SMALL => 0,
        Expr::Literal(value, _) if settled => scalar_width(value)?,
        Expr::Cast(c) => least_width(c.field.data_type()),
        Expr::TryCast(c) => least_width(c.field.data_type()),
        // Their bodies run once per array element, on copies of whole columns.
        Expr::HigherOrderFunction(_) | Expr::Lambda(_) | Expr::LambdaVariable(_) => {
            return plan_err!("functions that take a lambda are not supported")
        }
        _ => 0,
    };
    if width > budget.width {
        return Err(too_big());
    }
    Ok(())
}

/// Put a [`Between`] below every step that can copy a value into many rows.
///
/// Such a step can also give out rows for hours from a single batch of input.
/// DataFusion pauses only where it reads input, and a query can only be
/// stopped at a pause, so add one behind the step.
pub(crate) fn check_widths(
    plan: Arc<dyn ExecutionPlan>,
    budget: &Budget,
) -> Result<Arc<dyn ExecutionPlan>> {
    let done = plan.transform_up(|node| {
        let first = match node.name() {
            // These give out each input row at most once.
            "AggregateExec"
            | "AnalyzeExec"
            | "BufferExec"
            | "CoalesceBatchesExec"
            | "CoalescePartitionsExec"
            | "CooperativeExec"
            | "ExplainExec"
            | "FilterExec"
            | "GlobalLimitExec"
            | "InterleaveExec"
            | "LocalLimitExec"
            | "MaterializedCteExec"
            | "OutputRequirementExec"
            | "PartialSortExec"
            | "PartitionedTopKExec"
            | "ProjectionExec"
            | "RecursiveQueryExec"
            | "RepartitionExec"
            | "SortExec"
            | "SortPreservingMergeExec"
            | "UnionExec" => return Ok(Transformed::no(node)),
            // The first input passes through; the others become single values.
            "ScalarSubqueryExec" => 1,
            // Anything else, known or not.
            _ => 0,
        };
        let children = node.children();
        if children.len() <= first {
            return Ok(Transformed::no(node));
        }
        let task = match node.name() {
            "UnnestExec" => Task::CheckLists,
            _ => Task::CheckWidth,
        };
        let children = children
            .into_iter()
            .enumerate()
            .map(|(i, child)| {
                if i < first {
                    return child.clone();
                }
                Arc::new(Between {
                    input: child.clone(),
                    budget: budget.clone(),
                    task,
                }) as _
            })
            .collect();
        let keep = ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep);
        let mut node = node.replace_children(children, keep)?;
        if first == 0 {
            // Not DataFusion's `CooperativeExec`: with more than 128 of those
            // on top of each other, a query never gets anywhere.
            node = Arc::new(Between {
                input: node,
                budget: budget.clone(),
                task: Task::Pause,
            });
        }
        Ok(Transformed::yes(node))
    })?;
    Ok(done.data)
}

/// What a [`Between`] does with the rows it passes on.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Task {
    /// Check that a batch full of the widest value would fit in memory.
    CheckWidth,
    /// The same for a step that repeats each row once per element of its
    /// lists. Passes on fewer rows at a time if that is a lot.
    CheckLists,
    /// Let the query be stopped here now and then.
    Pause,
}

/// Sits between two steps of a plan and passes all rows on unchanged.
#[derive(Debug)]
struct Between {
    input: Arc<dyn ExecutionPlan>,
    budget: Budget,
    task: Task,
}

impl DisplayAs for Between {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{:?}", self.task)
    }
}

impl ExecutionPlan for Between {
    fn name(&self) -> &str {
        "Between"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            input: children.remove(0),
            budget: self.budget.clone(),
            task: self.task,
        }))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, context)?;
        let schema: SchemaRef = input.schema();
        if self.task == Task::Pause {
            let pausing = input.enumerate().then(|(i, batch)| async move {
                if i % 16 == 15 {
                    tokio::task::yield_now().await;
                }
                batch
            });
            return Ok(Box::pin(RecordBatchStreamAdapter::new(schema, pausing)));
        }
        let (budget, unnest) = (self.budget.clone(), self.task == Task::CheckLists);
        let checked = input.flat_map(move |batch| {
            let parts = batch.and_then(|b| checked(b, &budget, unnest));
            futures::stream::iter(match parts {
                Ok(parts) => parts.into_iter().map(Ok).collect(),
                Err(e) => vec![Err(e)],
            })
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, checked)))
    }
}

fn checked(batch: RecordBatch, budget: &Budget, unnest: bool) -> Result<Vec<RecordBatch>> {
    let mut plain = vec![0; batch.num_rows()];
    let mut lists = vec![0; batch.num_rows()];
    for column in batch.columns() {
        if fixed_width(column.data_type()).is_some_and(|w| w <= PER_VALUE) {
            plain.iter_mut().for_each(|w| *w += PER_VALUE);
            continue;
        }
        let list = unnest && column.data_type().is_list();
        add_widths(column, false, if list { &mut lists } else { &mut plain });
    }
    if !unnest {
        // Rows of many small columns are what batches are made for.
        let usual = PER_VALUE * batch.num_columns() as u64;
        let widest = plain.iter().max().copied().unwrap_or(0);
        if widest.saturating_sub(usual) > budget.width {
            return Err(too_big());
        }
        return Ok(vec![batch]);
    }
    let needs: Vec<u64> = plain
        .iter()
        .zip(&lists)
        .map(|(row, list)| {
            (list / PER_VALUE)
                .saturating_mul(*row)
                .saturating_add(*list)
        })
        .collect();
    if needs.iter().any(|n| *n > budget.limit) {
        return Err(too_big());
    }
    let mut parts = Vec::new();
    let mut start = 0;
    while start < needs.len() {
        let range = budget.part(&needs, start);
        parts.push(batch.slice(range.start, range.len()));
        start = range.end;
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use datafusion::execution::SessionStateBuilder;

    /// A new function may build values larger than its arguments. When this
    /// fails after an upgrade, look at each new name, give it an arm in
    /// `growth` if it can, and then add it here.
    #[test]
    fn every_function_has_been_judged() {
        let state = SessionStateBuilder::new_with_default_features().build();
        let mut names: Vec<_> = state
            .scalar_functions()
            .values()
            .map(|f| f.name().to_string())
            .collect();
        names.sort();
        names.dedup();
        assert_eq!(names.join(" "), JUDGED);
    }

    const JUDGED: &str =
        "abs acos acosh array_add array_any_value array_append array_avg array_compact \
        array_concat array_dims array_distance array_distinct array_element \
        array_except array_has array_has_all array_has_any array_intersect \
        array_length array_max array_min array_ndims array_normalize \
        array_pop_back array_pop_front array_position array_positions \
        array_prepend array_product array_remove array_remove_all array_remove_n \
        array_repeat array_replace array_replace_all array_replace_n array_resize \
        array_reverse array_scale array_slice array_sort array_subtract array_sum \
        array_to_string array_union arrays_zip arrow_cast arrow_field \
        arrow_metadata arrow_try_cast arrow_typeof ascii asin asinh atan atan2 \
        atanh bit_length btrim cardinality cast_to_type cbrt ceil \
        character_length chr coalesce concat concat_ws contains cos cosh \
        cosine_distance cot current_date current_time date_bin date_part \
        date_trunc decode degrees digest empty encode ends_with exp factorial \
        file_row_index find_in_set flatten floor from_unixtime gcd \
        generate_series get_field greatest initcap inner_product input_file_name \
        isnan iszero lcm least left levenshtein ln log log10 log2 lower lpad \
        ltrim make_array make_date make_time map map_entries map_extract map_keys \
        map_values md5 named_struct nanvl now nullif nvl nvl2 octet_length overlay pi \
        power radians random range regexp_count regexp_instr regexp_like \
        regexp_match regexp_replace repeat replace reverse right round rpad rtrim \
        sha224 sha256 sha384 sha512 signum sin sinh split_part sqrt starts_with string_to_array strpos struct \
        substr substr_index tan tanh timezone to_char to_date to_hex \
        to_local_time to_time to_timestamp to_timestamp_micros \
        to_timestamp_millis to_timestamp_nanos to_timestamp_seconds to_unixtime \
        translate trunc try_cast_to_type union_extract union_tag upper uuid \
        version with_metadata";
}
