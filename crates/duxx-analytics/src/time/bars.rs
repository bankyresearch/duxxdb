//! Price bars: `candlestick_agg` and its parts, `first` and `last`.

use super::bucket::{time_type, whole_numbers};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, StructArray};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Float64Type, Int64Type};
use datafusion::common::{exec_err, plan_err, Result, ScalarValue};
use datafusion::functions_aggregate::first_last::first_value_udaf;
use datafusion::logical_expr::expr::{AggregateFunction, Sort};
use datafusion::logical_expr::function::{
    AccumulatorArgs, AggregateFunctionSimplification, StateFieldsArgs,
};
use datafusion::logical_expr::{
    Accumulator, AggregateUDFImpl, ColumnarValue, EmitTo, Expr, GroupsAccumulator,
    ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use std::sync::Arc;

pub(super) const PARTS: [&str; 6] = ["open", "high", "low", "close", "volume", "vwap"];

fn bar_type() -> DataType {
    DataType::Struct(Fields::from_iter(
        PARTS.map(|p| Field::new(p, DataType::Float64, true)),
    ))
}

/// What is known about the trades of one bucket. Adding trades in another
/// order gives the same open, high, low and close.
#[derive(Debug, Clone, Copy)]
struct Bar {
    open: (i64, f64),
    high: f64,
    low: f64,
    close: (i64, f64),
    /// The volume, and price times volume. `None` if no volume was given.
    traded: Option<(f64, f64)>,
}

fn less(a: (i64, f64), b: (i64, f64)) -> bool {
    a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).is_lt()
}

impl Bar {
    fn new(time: i64, price: f64, volume: Option<f64>) -> Self {
        Self {
            open: (time, price),
            high: price,
            low: price,
            close: (time, price),
            traded: volume.map(|v| (v, price * v)),
        }
    }

    fn join(self, other: Self) -> Self {
        let later = less(self.close, other.close);
        Self {
            open: if less(other.open, self.open) {
                other.open
            } else {
                self.open
            },
            high: self.high.max(other.high),
            low: self.low.min(other.low),
            close: if later { other.close } else { self.close },
            traded: match (self.traded, other.traded) {
                (Some(a), Some(b)) => Some((a.0 + b.0, a.1 + b.1)),
                (a, b) => a.or(b),
            },
        }
    }

    fn part(&self, part: usize) -> Option<f64> {
        match part {
            0 => Some(self.open.1),
            1 => Some(self.high),
            2 => Some(self.low),
            3 => Some(self.close.1),
            4 => self.traded.map(|t| t.0),
            _ => self.traded.filter(|t| t.0 != 0.0).map(|t| t.1 / t.0),
        }
    }
}

fn add(bar: &mut Option<Bar>, more: Option<Bar>) {
    *bar = match (*bar, more) {
        (Some(a), Some(b)) => Some(a.join(b)),
        (a, b) => a.or(b),
    };
}

/// The rows of `time, price, volume`. `None` where there is no trade: time or
/// price are null, or the price is NaN.
fn trades(values: &[ArrayRef]) -> Result<impl Fn(usize) -> Option<Bar>> {
    let times = whole_numbers(&values[0])?;
    let prices = values[1].as_primitive::<Float64Type>().clone();
    let volumes = values[2].as_primitive::<Float64Type>().clone();
    Ok(move |row| {
        let known = times.is_valid(row) && prices.is_valid(row) && !prices.value(row).is_nan();
        let volume = volumes.is_valid(row).then(|| volumes.value(row));
        let volume = volume.filter(|v| !v.is_nan());
        known.then(|| Bar::new(times.value(row), prices.value(row), volume))
    })
}

/// Unfinished bars, on their way from one thread to another.
fn state_fields() -> Vec<FieldRef> {
    let float = |name| Arc::new(Field::new(name, DataType::Float64, true));
    let whole = |name| Arc::new(Field::new(name, DataType::Int64, true));
    vec![
        whole("open_time"),
        float("open"),
        float("high"),
        float("low"),
        whole("close_time"),
        float("close"),
        float("volume"),
        float("turnover"),
    ]
}

fn to_state(bars: &[Option<Bar>]) -> Vec<ArrayRef> {
    let whole = |f: fn(&Bar) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter(
            bars.iter().map(|b| b.as_ref().map(f)),
        ))
    };
    let float = |f: fn(&Bar) -> Option<f64>| -> ArrayRef {
        Arc::new(Float64Array::from_iter(
            bars.iter().map(|b| b.as_ref().and_then(f)),
        ))
    };
    vec![
        whole(|b| b.open.0),
        float(|b| Some(b.open.1)),
        float(|b| Some(b.high)),
        float(|b| Some(b.low)),
        whole(|b| b.close.0),
        float(|b| Some(b.close.1)),
        float(|b| b.traded.map(|t| t.0)),
        float(|b| b.traded.map(|t| t.1)),
    ]
}

fn from_state(state: &[ArrayRef]) -> impl Fn(usize) -> Option<Bar> {
    let whole = |i: usize| state[i].as_primitive::<Int64Type>().clone();
    let float = |i: usize| state[i].as_primitive::<Float64Type>().clone();
    let (opened, open, high, low) = (whole(0), float(1), float(2), float(3));
    let (closed, close, volume, turnover) = (whole(4), float(5), float(6), float(7));
    move |row| {
        opened.is_valid(row).then(|| Bar {
            open: (opened.value(row), open.value(row)),
            high: high.value(row),
            low: low.value(row),
            close: (closed.value(row), close.value(row)),
            traded: volume
                .is_valid(row)
                .then(|| (volume.value(row), turnover.value(row))),
        })
    }
}

fn finished(bars: &[Option<Bar>]) -> Result<StructArray> {
    let DataType::Struct(fields) = bar_type() else {
        unreachable!()
    };
    let columns = (0..PARTS.len())
        .map(|i| {
            let part = bars.iter().map(|b| b.as_ref().and_then(|b| b.part(i)));
            Arc::new(Float64Array::from_iter(part)) as ArrayRef
        })
        .collect();
    let nulls = NullBuffer::from_iter(bars.iter().map(Option::is_some));
    Ok(StructArray::try_new(fields, columns, Some(nulls))?)
}

// ------------------------------------------------------- candlestick_agg

/// `candlestick_agg(time, price, volume)`
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Candlestick {
    signature: Signature,
}

impl Candlestick {
    pub(super) fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for Candlestick {
    fn name(&self) -> &str {
        "candlestick_agg"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        let number = |t: &DataType| t.is_numeric() || t.is_null();
        match types {
            [time, price, volume] if number(price) && number(volume) => Ok(vec![
                time_type("candlestick_agg", time)?,
                DataType::Float64,
                DataType::Float64,
            ]),
            _ => plan_err!("use candlestick_agg(time, price, volume)"),
        }
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(bar_type())
    }

    fn state_fields(&self, _: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(state_fields())
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if args.is_distinct {
            return plan_err!("candlestick_agg cannot be used with DISTINCT");
        }
        Ok(Box::new(One(None)))
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn GroupsAccumulator>> {
        Ok(Box::new(Many(Vec::new())))
    }
}

#[derive(Debug)]
struct One(Option<Bar>);

impl Accumulator for One {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let trade = trades(values)?;
        (0..values[0].len()).for_each(|row| add(&mut self.0, trade(row)));
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let bar = from_state(states);
        (0..states[0].len()).for_each(|row| add(&mut self.0, bar(row)));
        Ok(())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        to_state(&[self.0])
            .iter()
            .map(|a| ScalarValue::try_from_array(a, 0))
            .collect()
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Struct(Arc::new(finished(&[self.0])?)))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }
}

/// One bar for each group.
#[derive(Debug)]
struct Many(Vec<Option<Bar>>);

impl GroupsAccumulator for Many {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        total: usize,
    ) -> Result<()> {
        self.0.resize(total, None);
        let trade = trades(values)?;
        for (row, group) in groups.iter().enumerate() {
            if passes(filter, row) {
                add(&mut self.0[*group], trade(row));
            }
        }
        Ok(())
    }

    fn merge_batch(&mut self, values: &[ArrayRef], groups: &[usize], total: usize) -> Result<()> {
        self.0.resize(total, None);
        let bar = from_state(values);
        for (row, group) in groups.iter().enumerate() {
            add(&mut self.0[*group], bar(row));
        }
        Ok(())
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let trade = trades(values)?;
        let rows = 0..values[0].len();
        let bars: Vec<_> = rows
            .map(|row| passes(filter, row).then(|| trade(row)).flatten())
            .collect();
        Ok(to_state(&bars))
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        Ok(to_state(&emit_to.take_needed(&mut self.0)))
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        Ok(Arc::new(finished(&emit_to.take_needed(&mut self.0))?))
    }

    fn size(&self) -> usize {
        self.0.capacity() * size_of::<Option<Bar>>()
    }
}

fn passes(filter: Option<&BooleanArray>, row: usize) -> bool {
    filter.is_none_or(|f| f.is_valid(row) && f.value(row))
}

// ------------------------------------------------------- parts of a bar

/// `open(bar)`, `high(bar)` and so on.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Part {
    name: &'static str,
    signature: Signature,
}

impl Part {
    pub(super) fn new(name: &'static str) -> Self {
        Self {
            name,
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for Part {
    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        match types {
            [t] if *t == bar_type() => Ok(types.to_vec()),
            _ => plan_err!("{} needs the result of candlestick_agg", self.name),
        }
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let bars = args.args[0].to_array(args.number_rows)?;
        let bars = bars.as_struct();
        let Some(part) = bars.column_by_name(self.name) else {
            return exec_err!("{} needs the result of candlestick_agg", self.name);
        };
        let part = part.as_primitive::<Float64Type>();
        let nulls = NullBuffer::union(part.nulls(), bars.nulls());
        let part = Float64Array::new(part.values().clone(), nulls);
        Ok(ColumnarValue::Array(Arc::new(part)))
    }
}

// --------------------------------------------------------- first and last

/// `first(value, time)` and `last(value, time)`: another way to write
/// `first_value(value ORDER BY time, value)`, which decides ties.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Edge {
    last: bool,
    signature: Signature,
}

impl Edge {
    pub(super) fn new(last: bool) -> Self {
        Self {
            last,
            signature: Signature::any(2, Volatility::Immutable),
        }
    }
}

impl AggregateUDFImpl for Edge {
    fn name(&self) -> &str {
        if self.last {
            "last"
        } else {
            "first"
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        Ok(types[0].clone())
    }

    fn accumulator(&self, _: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        let name = self.name();
        plan_err!("{name}(value, time) cannot be used with OVER; use {name}_value(value) there")
    }

    fn simplify(&self) -> Option<AggregateFunctionSimplification> {
        let last = self.last;
        Some(Box::new(move |call: AggregateFunction, _: &_| {
            let name = if last { "last" } else { "first" };
            let mut params = call.params;
            if params.distinct || !params.order_by.is_empty() || params.null_treatment.is_some() {
                return plan_err!(
                    "{name}(value, time) takes no DISTINCT, ORDER BY or IGNORE NULLS"
                );
            }
            let (Some(time), Some(value)) = (params.args.pop(), params.args.pop()) else {
                return plan_err!("use {name}(value, time)");
            };
            let known = time.clone().is_not_null().and(value.clone().is_not_null());
            params.filter = Some(Box::new(match params.filter {
                Some(filter) => filter.and(known),
                None => known,
            }));
            params.order_by = [time, value.clone()]
                .map(|e| Sort::new(e, !last, false))
                .to_vec();
            params.args = vec![value];
            Ok(Expr::AggregateFunction(AggregateFunction {
                func: first_value_udaf(),
                params,
            }))
        }))
    }
}
