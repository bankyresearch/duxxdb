//! SQL functions for data with a time in it. They are ordinary functions, so
//! they work on every kind of table, and the limits of the engine apply.

mod bars;
mod bucket;
mod changes;
mod gapfill;

pub(crate) use gapfill::{most_buckets, rewrite, GRID};

use datafusion::common::Result;
use datafusion::execution::FunctionRegistry;
use datafusion::logical_expr::{AggregateUDF, ScalarUDF, WindowUDF};
use std::sync::Arc;

pub(crate) fn register(functions: &mut dyn FunctionRegistry) -> Result<()> {
    let mut scalars = vec![ScalarUDF::new_from_impl(bucket::TimeBucket::new())];
    scalars.extend(bars::PARTS.map(|p| ScalarUDF::new_from_impl(bars::Part::new(p))));
    scalars.extend(gapfill::MARKERS.map(|m| ScalarUDF::new_from_impl(gapfill::Marker::new(m))));
    for f in scalars {
        functions.register_udf(Arc::new(f))?;
    }
    for f in [
        AggregateUDF::new_from_impl(bars::Candlestick::new()),
        AggregateUDF::new_from_impl(bars::Edge::new(false)),
        AggregateUDF::new_from_impl(bars::Edge::new(true)),
    ] {
        functions.register_udaf(Arc::new(f))?;
    }
    for kind in changes::CHANGES {
        let f = WindowUDF::new_from_impl(changes::Changes::new(kind));
        functions.register_udwf(Arc::new(f))?;
    }
    Ok(())
}
