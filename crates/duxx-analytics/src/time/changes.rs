//! Window functions that look at the rows so far: `returns`, `log_returns`
//! and `drawdown`, and `Carry`, which gap filling uses.

use arrow::array::{Array, ArrayRef, AsArray, Float64Array};
use arrow::datatypes::{DataType, Field, FieldRef, Float64Type};
use datafusion::common::{plan_err, Result, ScalarValue};
use datafusion::logical_expr::function::{PartitionEvaluatorArgs, WindowUDFFieldArgs};
use datafusion::logical_expr::{PartitionEvaluator, Signature, Volatility, WindowUDFImpl};
use std::ops::Range;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Kind {
    /// The last value so far that is not null.
    Carry,
    Returns,
    LogReturns,
    Drawdown,
}

/// The functions that SQL can name.
pub(super) const CHANGES: [Kind; 3] = [Kind::Returns, Kind::LogReturns, Kind::Drawdown];

impl Kind {
    pub(super) fn name(self) -> &'static str {
        match self {
            Kind::Carry => "carry",
            Kind::Returns => "returns",
            Kind::LogReturns => "log_returns",
            Kind::Drawdown => "drawdown",
        }
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct Changes {
    kind: Kind,
    signature: Signature,
}

impl Changes {
    pub(super) fn new(kind: Kind) -> Self {
        let signature = match kind {
            Kind::Carry => Signature::any(1, Volatility::Immutable),
            _ => Signature::user_defined(Volatility::Immutable),
        };
        Self { kind, signature }
    }
}

impl WindowUDFImpl for Changes {
    fn name(&self) -> &str {
        self.kind.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        match types {
            [t] if t.is_numeric() || t.is_null() => Ok(vec![DataType::Float64]),
            _ => plan_err!("{} needs one number, the price", self.name()),
        }
    }

    fn field(&self, args: WindowUDFFieldArgs) -> Result<FieldRef> {
        let kind = match self.kind {
            Kind::Carry => args.input_fields()[0].data_type().clone(),
            _ => DataType::Float64,
        };
        Ok(Arc::new(Field::new(args.name(), kind, true)))
    }

    fn partition_evaluator(
        &self,
        _: PartitionEvaluatorArgs,
    ) -> Result<Box<dyn PartitionEvaluator>> {
        Ok(match self.kind {
            Kind::Carry => Box::new(Carry(None)),
            kind => Box::new(Prices { kind, before: None }),
        })
    }
}

#[derive(Debug)]
struct Carry(Option<ScalarValue>);

impl PartitionEvaluator for Carry {
    fn supports_bounded_execution(&self) -> bool {
        true
    }

    fn is_causal(&self) -> bool {
        true
    }

    fn evaluate(&mut self, values: &[ArrayRef], range: &Range<usize>) -> Result<ScalarValue> {
        let now = ScalarValue::try_from_array(&values[0], range.start)?;
        if !now.is_null() || self.0.is_none() {
            self.0 = Some(now.clone());
        }
        Ok(self.0.clone().unwrap_or(now))
    }
}

/// `before` is the last price, or the highest one for `drawdown`.
#[derive(Debug)]
struct Prices {
    kind: Kind,
    before: Option<f64>,
}

impl Prices {
    /// Null and NaN are no price: they give null and are passed over. A
    /// change from a price of zero or less has no meaning and is null too.
    fn next(&mut self, price: Option<f64>) -> Option<f64> {
        let price = price.filter(|p| !p.is_nan())?;
        let before = self.before.replace(price);
        match self.kind {
            Kind::Drawdown => {
                let peak = before.map_or(price, |b| b.max(price));
                self.before = Some(peak);
                (peak > 0.0).then_some(price / peak - 1.0)
            }
            Kind::LogReturns => before
                .filter(|b| *b > 0.0 && price > 0.0)
                .map(|b| (price / b).ln()),
            _ => before.filter(|b| *b > 0.0).map(|b| price / b - 1.0),
        }
    }
}

fn price(prices: &Float64Array, row: usize) -> Option<f64> {
    prices.is_valid(row).then(|| prices.value(row))
}

impl PartitionEvaluator for Prices {
    fn supports_bounded_execution(&self) -> bool {
        true
    }

    fn is_causal(&self) -> bool {
        true
    }

    fn evaluate(&mut self, values: &[ArrayRef], range: &Range<usize>) -> Result<ScalarValue> {
        let prices = values[0].as_primitive::<Float64Type>();
        Ok(ScalarValue::Float64(self.next(price(prices, range.start))))
    }

    fn evaluate_all(&mut self, values: &[ArrayRef], rows: usize) -> Result<ArrayRef> {
        let prices = values[0].as_primitive::<Float64Type>();
        let all: Float64Array = (0..rows).map(|r| self.next(price(prices, r))).collect();
        Ok(Arc::new(all))
    }
}
