//! `time_bucket`: the start of the bucket that a time is in.
//!
//! Everything is counted in units of the time column, so that no value is
//! rounded. A bucket has a number; `start` gives its first moment on the
//! clock, and with a time zone that clock is the one on the wall there.

use arrow::array::timezone::Tz;
use arrow::array::{
    Array, ArrayRef, AsArray, PrimitiveArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray,
};
use arrow::compute::cast;
use arrow::compute::kernels::cast_utils::parse_interval_month_day_nano;
use arrow::datatypes::{DataType, Field, FieldRef, Int64Type, IntervalUnit, TimeUnit};
use chrono::{DateTime, Datelike, NaiveDate, Offset, TimeZone};
use datafusion::common::{exec_datafusion_err, exec_err, plan_err, Result, ScalarValue};
use datafusion::logical_expr::sort_properties::{ExprProperties, SortProperties};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use std::sync::Arc;

const DAY: i64 = 86_400;
/// Monday, 3 January 2000, in days since 1970. Weeks start on Mondays.
const MONDAY: i64 = 10_959;
/// January 2000, in months since year 0.
const JANUARY: i64 = 2000 * 12;

pub(super) fn per_second(unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    }
}

#[derive(Debug, Clone)]
enum Width {
    /// Months, and where in the month a bucket starts.
    Months {
        months: i64,
        first: i64,
        into: i64,
    },
    Span {
        span: i64,
        origin: i64,
    },
}

#[derive(Debug, Clone)]
enum Zone {
    /// Always this far from UTC.
    Fixed(i64),
    /// With changes of the clock.
    Named(Tz),
}

#[derive(Debug, Clone)]
pub(super) struct Buckets {
    width: Width,
    zone: Zone,
    /// Units in a second.
    second: i64,
    /// Buckets of less than a day start again when an hour is repeated.
    /// Longer ones do not.
    short: bool,
}

impl Buckets {
    /// `zone` is `None` for UTC. `origin` is a moment on the clock of the
    /// zone, in units.
    pub(super) fn new(
        width: &ScalarValue,
        unit: TimeUnit,
        zone: Option<&str>,
        origin: Option<&ScalarValue>,
    ) -> Result<Self> {
        let second = per_second(unit);
        let zone = parse_zone(zone, second)?;
        let mut out = Self {
            width: Width::Span { span: 1, origin: 0 },
            zone,
            second,
            short: false,
        };
        let origin = origin.map(|o| out.origin(o)).transpose()?;
        let (months, days, nanos) = parse_width(width)?;
        let bad = || exec_datafusion_err!("the width of a time bucket is too large");
        if months != 0 {
            if days != 0 || nanos != 0 {
                return exec_err!(
                    "the width of a time bucket cannot mix months with days or hours"
                );
            }
            if months < 0 {
                return exec_err!("the width of a time bucket must be greater than zero");
            }
            let (first, into) = match origin {
                None => (JANUARY, 0),
                Some(o) => {
                    let (month, start) = out.month(o).ok_or_else(bad)?;
                    (month, o - start)
                }
            };
            if into >= 28 * DAY * second {
                return exec_err!(
                    "buckets of months cannot start after day 28, which some months do not have"
                );
            }
            out.width = Width::Months {
                months,
                first,
                into,
            };
            return Ok(out);
        }
        let nanos = i128::from(days) * i128::from(DAY) * 1_000_000_000 + i128::from(nanos);
        if nanos <= 0 {
            return exec_err!("the width of a time bucket must be greater than zero");
        }
        let step = i128::from(1_000_000_000 / second);
        if nanos % step != 0 {
            return exec_err!("the width of a time bucket is finer than the times in the column");
        }
        let span = i64::try_from(nanos / step).map_err(|_| bad())?;
        let origin = origin.unwrap_or(MONDAY * DAY * second);
        out.width = Width::Span { span, origin };
        out.short = span < DAY * second;
        Ok(out)
    }

    fn origin(&self, value: &ScalarValue) -> Result<i64> {
        let (value, unit, zone) = match value {
            ScalarValue::TimestampSecond(Some(v), z) => (*v, TimeUnit::Second, z),
            ScalarValue::TimestampMillisecond(Some(v), z) => (*v, TimeUnit::Millisecond, z),
            ScalarValue::TimestampMicrosecond(Some(v), z) => (*v, TimeUnit::Microsecond, z),
            ScalarValue::TimestampNanosecond(Some(v), z) => (*v, TimeUnit::Nanosecond, z),
            _ => return exec_err!("the origin of a time bucket must be a time that is not null"),
        };
        let all = i128::from(value) * i128::from(self.second);
        let per = i128::from(per_second(unit));
        if all % per != 0 {
            return exec_err!("the origin of a time bucket is finer than the times in the column");
        }
        let origin = i64::try_from(all / per).ok().and_then(|o| match zone {
            // A moment, which has a time on the clock of the zone.
            Some(_) => o.checked_add(self.offset(o)?),
            None => Some(o),
        });
        origin.ok_or_else(out_of_range)
    }

    // ------------------------------------------------------- on the clock

    /// The month that a time is in, and its first moment.
    fn month(&self, at: i64) -> Option<(i64, i64)> {
        let day = self.second * DAY;
        let date = date(at.div_euclid(day))?;
        let month = i64::from(date.year()) * 12 + i64::from(date.month0());
        Some((month, self.month_start(month)?))
    }

    fn month_start(&self, month: i64) -> Option<i64> {
        let year = i32::try_from(month.div_euclid(12)).ok()?;
        let date = NaiveDate::from_ymd_opt(year, month.rem_euclid(12) as u32 + 1, 1)?;
        let days = date.signed_duration_since(NaiveDate::default()).num_days();
        days.checked_mul(DAY * self.second)
    }

    /// The number of the bucket that a time on the clock is in.
    #[inline]
    fn index(&self, at: i64) -> Option<i64> {
        match self.width {
            Width::Span { span, origin } => Some(at.checked_sub(origin)?.div_euclid(span)),
            Width::Months {
                months,
                first,
                into,
            } => {
                let (month, _) = self.month(at.checked_sub(into)?)?;
                Some((month - first).div_euclid(months))
            }
        }
    }

    #[inline]
    fn start(&self, index: i64) -> Option<i64> {
        match self.width {
            Width::Span { span, origin } => index.checked_mul(span)?.checked_add(origin),
            Width::Months {
                months,
                first,
                into,
            } => {
                let month = index.checked_mul(months)?.checked_add(first)?;
                self.month_start(month)?.checked_add(into)
            }
        }
    }

    // --------------------------------------------------- moments and zones

    /// How far the clock is ahead of UTC at a moment.
    fn offset(&self, at: i64) -> Option<i64> {
        match &self.zone {
            Zone::Fixed(offset) => Some(*offset),
            Zone::Named(zone) => {
                let utc = DateTime::from_timestamp(at.div_euclid(self.second), 0)?.naive_utc();
                let offset = zone.offset_from_utc_datetime(&utc).fix();
                Some(i64::from(offset.local_minus_utc()) * self.second)
            }
        }
    }

    /// The first moment after `from`, and up to `to`, with the offset of `to`.
    fn change(&self, from: i64, to: i64) -> Option<i64> {
        let after = self.offset(to)?;
        // Clocks change on whole seconds.
        let (mut before, mut at) = (from.div_euclid(self.second), to.div_euclid(self.second));
        while at - before > 1 {
            let middle = before + (at - before) / 2;
            if self.offset(middle * self.second)? == after {
                at = middle;
            } else {
                before = middle;
            }
        }
        Some(at * self.second)
    }

    /// The first moment at which the clock shows `clock` or later.
    fn reach(&self, clock: i64) -> Option<i64> {
        let around = 36 * 3600 * self.second;
        let (from, to) = (clock.checked_sub(around)?, clock.checked_add(around)?);
        let (before, after) = (self.offset(from)?, self.offset(to)?);
        let early = clock.checked_sub(before)?;
        if before == after {
            return Some(early);
        }
        let change = self.change(from, to)?;
        Some(if early < change {
            early
        } else if clock < change + after {
            change // jumped over
        } else {
            clock - after
        })
    }

    /// The bucket that a moment is in, up to the start of the next one.
    ///
    /// A bucket starts when the clock reaches a multiple of the width, or
    /// jumps over it. If the clock goes back and reaches it again, a bucket
    /// shorter than a day starts again as well.
    pub(super) fn around(&self, at: i64) -> Option<(i64, i64)> {
        if let Zone::Fixed(offset) = self.zone {
            let index = self.index(at.checked_add(offset)?)?;
            let end = self.start(index + 1)?;
            return Some((self.start(index)?.checked_sub(offset)?, end - offset));
        }
        if self.short {
            let start = self.short_start(at)?;
            return Some((start, self.short_end(start)?));
        }
        let mut index = self.index(at.checked_add(self.offset(at)?)?)?;
        let mut start = self.reach(self.start(index)?)?;
        loop {
            index += 1;
            let end = self.reach(self.start(index)?)?;
            if at < end {
                return Some((start, end));
            }
            start = end; // reached before the clock went back
        }
    }

    fn short_start(&self, at: i64) -> Option<i64> {
        let offset = self.offset(at)?;
        let clock = self.start(self.index(at.checked_add(offset)?)?)?;
        let start = clock.checked_sub(offset)?;
        if self.offset(start)? == offset {
            return Some(start);
        }
        let change = self.change(start, at)?;
        let before = self.offset(change - 1)?;
        let shown = change + before; // where the clock would have gone on
        if offset > before && clock >= shown {
            return Some(change); // jumped over
        }
        if offset > before {
            return Some(clock - before);
        }
        Some(self.start(self.index(shown - 1)?)? - before)
    }

    fn short_end(&self, start: i64) -> Option<i64> {
        let offset = self.offset(start)?;
        let clock = self.start(self.index(start + offset)? + 1)?;
        let end = clock.checked_sub(offset)?;
        let after = self.offset(end)?;
        if after == offset {
            return Some(end);
        }
        let change = self.change(start, end)?;
        let shown = change + after;
        Some(if after < offset {
            self.start(self.index(shown - 1)? + 1)? - after
        } else if clock < shown {
            change
        } else {
            clock - after
        })
    }

    pub(super) fn all(&self, times: &PrimitiveArray<Int64Type>) -> Result<Vec<i64>> {
        let mut out = Vec::with_capacity(times.len());
        if let (Zone::Fixed(offset), Width::Span { span, origin }) = (&self.zone, &self.width) {
            let shift = origin.checked_sub(*offset).ok_or_else(out_of_range)?;
            for (i, at) in times.values().iter().enumerate() {
                let start = at
                    .checked_sub(shift)
                    .and_then(|x| x.checked_sub(x.rem_euclid(*span)))
                    .and_then(|x| x.checked_add(shift));
                match start {
                    Some(start) => out.push(start),
                    None if times.is_null(i) => out.push(0),
                    None => return Err(out_of_range()),
                }
            }
            return Ok(out);
        }
        // Times next to each other are mostly in the same bucket.
        let mut last = (0, 0);
        for (i, at) in times.values().iter().enumerate() {
            if times.is_null(i) {
                out.push(0);
                continue;
            }
            if !(last.0 <= *at && *at < last.1) {
                last = self.around(*at).ok_or_else(out_of_range)?;
            }
            out.push(last.0);
        }
        Ok(out)
    }
}

pub(super) fn out_of_range() -> datafusion::error::DataFusionError {
    exec_datafusion_err!("a time is too far in the past or future for this bucket")
}

fn date(days: i64) -> Option<NaiveDate> {
    NaiveDate::default().checked_add_signed(chrono::TimeDelta::try_days(days)?)
}

fn parse_zone(zone: Option<&str>, second: i64) -> Result<Zone> {
    let Some(name) = zone else {
        return Ok(Zone::Fixed(0));
    };
    let Ok(zone) = name.parse::<Tz>() else {
        return exec_err!("unknown time zone '{name}'");
    };
    if name.starts_with(['+', '-']) || name.eq_ignore_ascii_case("utc") {
        let offset = zone.offset_from_utc_datetime(&Default::default()).fix();
        return Ok(Zone::Fixed(i64::from(offset.local_minus_utc()) * second));
    }
    Ok(Zone::Named(zone))
}

/// Months, days and nanoseconds.
fn parse_width(width: &ScalarValue) -> Result<(i64, i64, i64)> {
    let parsed = match width {
        ScalarValue::Utf8(Some(text)) => parse_interval_month_day_nano(&without_quarters(text))
            .map_err(|_| {
                exec_datafusion_err!("'{text}' is not the width of a time bucket, like '5 minutes'")
            })?,
        ScalarValue::IntervalMonthDayNano(Some(v)) => *v,
        _ => return exec_err!("a time bucket needs a width that is not null"),
    };
    Ok((parsed.months.into(), parsed.days.into(), parsed.nanoseconds))
}

/// Arrow does not know quarters.
fn without_quarters(text: &str) -> String {
    let mut words: Vec<String> = text.split_whitespace().map(String::from).collect();
    for i in 1..words.len() {
        if matches!(words[i].to_lowercase().as_str(), "quarter" | "quarters") {
            let months = words[i - 1].parse::<i32>().ok();
            if let Some(months) = months.and_then(|n| n.checked_mul(3)) {
                words[i - 1] = months.to_string();
                words[i] = "months".into();
            }
        }
    }
    words.join(" ")
}

// ------------------------------------------------------------- arguments

pub(super) fn is_text(t: &DataType) -> bool {
    matches!(t, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
}

pub(super) fn width_type(name: &str, t: &DataType) -> Result<DataType> {
    match t {
        t if is_text(t) => Ok(DataType::Utf8),
        DataType::Interval(_) => Ok(DataType::Interval(IntervalUnit::MonthDayNano)),
        t => plan_err!("the first argument of {name} is a width like '5 minutes', not {t}"),
    }
}

/// Dates become times at midnight.
pub(super) fn time_type(name: &str, t: &DataType) -> Result<DataType> {
    match t {
        DataType::Timestamp(..) => Ok(t.clone()),
        DataType::Date32 | DataType::Date64 | DataType::Null => {
            Ok(DataType::Timestamp(TimeUnit::Microsecond, None))
        }
        t => plan_err!("{name} needs a timestamp or a date, not {t}"),
    }
}

pub(super) fn constant<'a>(name: &str, value: &'a ColumnarValue) -> Result<&'a ScalarValue> {
    match value {
        ColumnarValue::Scalar(s) => Ok(s),
        ColumnarValue::Array(_) => {
            exec_err!("the width, zone and origin of {name} must be the same for all rows")
        }
    }
}

/// The unit of a column of times and the zone to use: the one asked for, or
/// that of the column.
pub(super) fn unit_and_zone<'a>(
    times: &'a DataType,
    zone: Option<&'a ScalarValue>,
) -> Result<(TimeUnit, Option<&'a str>)> {
    let DataType::Timestamp(unit, own) = times else {
        return exec_err!("times expected, not {times}");
    };
    let zone = match zone {
        None => own.as_deref(),
        Some(ScalarValue::Utf8(Some(zone))) => Some(zone.as_str()),
        Some(_) => return exec_err!("the time zone of a time bucket must not be null"),
    };
    Ok((*unit, zone))
}

pub(super) fn whole_numbers(times: &ArrayRef) -> Result<PrimitiveArray<Int64Type>> {
    Ok(cast(times, &DataType::Int64)?.as_primitive().clone())
}

/// The reverse of `whole_numbers`.
pub(super) fn times(
    numbers: PrimitiveArray<Int64Type>,
    unit: TimeUnit,
    zone: Option<Arc<str>>,
) -> ArrayRef {
    let (_, values, nulls) = numbers.into_parts();
    match unit {
        TimeUnit::Second => {
            Arc::new(TimestampSecondArray::new(values, nulls).with_timezone_opt(zone))
        }
        TimeUnit::Millisecond => {
            Arc::new(TimestampMillisecondArray::new(values, nulls).with_timezone_opt(zone))
        }
        TimeUnit::Microsecond => {
            Arc::new(TimestampMicrosecondArray::new(values, nulls).with_timezone_opt(zone))
        }
        TimeUnit::Nanosecond => {
            Arc::new(TimestampNanosecondArray::new(values, nulls).with_timezone_opt(zone))
        }
    }
}

// -------------------------------------------------------------- function

pub(super) const TIME_BUCKET: &str = "time_bucket";

/// `time_bucket(width, time [, zone] [, origin])`
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct TimeBucket {
    signature: Signature,
}

impl TimeBucket {
    pub(super) fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for TimeBucket {
    fn name(&self) -> &str {
        TIME_BUCKET
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        let (Some(width), Some(time), 2..=4) = (types.first(), types.get(1), types.len()) else {
            return plan_err!(
                "use {TIME_BUCKET}(width, time), and then a time zone, an origin or both"
            );
        };
        let mut out = vec![
            width_type(TIME_BUCKET, width)?,
            time_type(TIME_BUCKET, time)?,
        ];
        for (i, t) in types.iter().enumerate().skip(2) {
            out.push(match t {
                t if is_text(t) && i == 2 => DataType::Utf8,
                _ if i + 1 < types.len() => {
                    return plan_err!("the time zone of {TIME_BUCKET} comes before the origin")
                }
                t => time_type("the origin of time_bucket", t)?,
            });
        }
        Ok(out)
    }

    fn return_type(&self, types: &[DataType]) -> Result<DataType> {
        Ok(types[1].clone())
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let time = &args.arg_fields[1];
        let field = Field::new(TIME_BUCKET, time.data_type().clone(), time.is_nullable());
        Ok(Arc::new(field))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let (mut zone, mut origin) = (None, None);
        for arg in &args.args[2..] {
            let value = constant(TIME_BUCKET, arg)?;
            match value.data_type() {
                DataType::Utf8 => zone = Some(value),
                _ => origin = Some(value),
            }
        }
        let kind = args.args[1].data_type();
        let (unit, zone) = unit_and_zone(&kind, zone)?;
        let buckets = Buckets::new(constant(TIME_BUCKET, &args.args[0])?, unit, zone, origin)?;
        let DataType::Timestamp(_, own) = &kind else {
            unreachable!("checked by unit_and_zone")
        };
        let find = |array: &ArrayRef| -> Result<ArrayRef> {
            let input = whole_numbers(array)?;
            let starts = PrimitiveArray::new(buckets.all(&input)?.into(), input.nulls().cloned());
            Ok(times(starts, unit, own.clone()))
        };
        Ok(match &args.args[1] {
            ColumnarValue::Array(array) => ColumnarValue::Array(find(array)?),
            ColumnarValue::Scalar(s) => {
                let one = find(&s.to_array()?)?;
                ColumnarValue::Scalar(ScalarValue::try_from_array(&one, 0)?)
            }
        })
    }

    /// Later times are never in earlier buckets.
    fn output_ordering(&self, inputs: &[ExprProperties]) -> Result<SortProperties> {
        let constant = |p: &ExprProperties| p.sort_properties == SortProperties::Singleton;
        let others = inputs
            .iter()
            .enumerate()
            .all(|(i, p)| i == 1 || constant(p));
        Ok(if others {
            inputs[1].sort_properties
        } else {
            SortProperties::Unordered
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> i64 {
        DateTime::parse_from_rfc3339(text).unwrap().timestamp()
    }

    fn buckets(width: &str, zone: Option<&str>) -> Buckets {
        let width = ScalarValue::Utf8(Some(width.into()));
        Buckets::new(&width, TimeUnit::Second, zone, None).unwrap()
    }

    /// Follows the clock minute by minute and notes where buckets start.
    fn follow(width: &str, zone: &str, from: i64, to: i64) {
        let buckets = buckets(width, Some(zone));
        let tz: Tz = zone.parse().unwrap();
        let clock = |at: i64| {
            let local = tz.from_utc_datetime(&DateTime::from_timestamp(at, 0).unwrap().naive_utc());
            local.naive_local().and_utc().timestamp()
        };
        let number = |clock: i64| buckets.index(clock).unwrap();
        let mut start = None;
        let mut most = number(clock(from - 60));
        for at in (from..to).step_by(60) {
            let (was, now) = (clock(at - 60), clock(at));
            let starts = if buckets.short {
                number(now) > number(was) || buckets.start(number(now)) == Some(now)
            } else {
                number(now) > most
            };
            most = most.max(number(now));
            if starts {
                if let Some(start) = start {
                    let end = buckets.around(start).unwrap().1;
                    assert_eq!(end, at, "{width} {zone}: the end of {start}");
                }
                start = Some(at);
            }
            if let Some(start) = start {
                let found = buckets.around(at).unwrap().0;
                assert_eq!(found, start, "{width} {zone} at {at}");
            }
        }
    }

    #[test]
    fn buckets_follow_the_clock_on_the_wall() {
        let zones = [
            ("America/New_York", "2024-03-07T00:00:00Z"),
            ("America/New_York", "2024-10-31T00:00:00Z"),
            ("Europe/London", "2024-10-24T00:00:00Z"),
            ("Asia/Kolkata", "2024-03-07T00:00:00Z"),
            // Half an hour back and forth.
            ("Australia/Lord_Howe", "2024-04-04T00:00:00Z"),
            ("Australia/Lord_Howe", "2024-10-03T00:00:00Z"),
            // Midnight does not exist, and midnight comes twice.
            ("America/Havana", "2024-03-08T00:00:00Z"),
            ("America/Havana", "2024-11-01T00:00:00Z"),
            // One minute past midnight goes back to the day before.
            ("America/St_Johns", "2006-10-27T00:00:00Z"),
            // A whole day does not exist.
            ("Pacific/Apia", "2011-12-28T00:00:00Z"),
        ];
        let widths = [
            "1 minute",
            "15 minutes",
            "45 minutes",
            "1 hour",
            "90 minutes",
            "2 hours",
            "7 hours",
            "12 hours",
            "1 day",
            "36 hours",
            "2 days",
            "1 week",
        ];
        for (zone, from) in zones {
            for width in widths {
                follow(width, zone, at(from), at(from) + 9 * DAY);
            }
        }
        for zone in ["America/New_York", "Asia/Kolkata", "America/Havana"] {
            for width in ["1 month", "1 quarter", "1 year"] {
                let from = at("2023-12-20T00:00:00Z");
                follow(width, zone, from, from + 390 * DAY);
            }
        }
    }

    #[test]
    fn extreme_times_give_an_error_or_a_bucket_but_never_a_panic() {
        for unit in [
            TimeUnit::Second,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ] {
            for zone in [None, Some("Asia/Kolkata"), Some("+05:30")] {
                for width in [
                    "1 minute",
                    "1 day",
                    "1 month",
                    "200000000 years",
                    "100000 days",
                ] {
                    let width = ScalarValue::Utf8(Some(width.into()));
                    let Ok(b) = Buckets::new(&width, unit, zone, None) else {
                        continue;
                    };
                    for t in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX] {
                        if let Some((start, end)) = b.around(t) {
                            assert!(start <= t && t < end);
                        }
                        let _ = b.all(&PrimitiveArray::from(vec![t]));
                    }
                }
            }
        }
    }
}
