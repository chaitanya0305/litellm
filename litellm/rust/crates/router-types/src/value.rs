use std::fmt;

use serde::Deserialize;

/// A typed value, or the text a config spells in its place: an `os.environ/NAME` reference
/// the secrets layer resolves later, or a word Python's coercion reads the value from.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Spelled<T> {
    Value(T),
    Text(String),
}

/// A number Python reads off text: `float(text)` for a float, `int(text)` for an integer.
pub trait PythonNumber: Copy {
    fn from_text(text: &str) -> Option<Self>;
}

impl PythonNumber for f64 {
    fn from_text(text: &str) -> Option<Self> {
        litellm_python_compat::number::float(text)
    }
}

impl PythonNumber for i64 {
    fn from_text(text: &str) -> Option<Self> {
        litellm_python_compat::number::int(text).and_then(|integer| i64::try_from(&integer).ok())
    }
}

impl<T: PythonNumber> Spelled<T> {
    /// The number a config spells, as Python reads it off one: the value, or the text as Python
    /// reads it, and `None` where that raises or the integer does not fit (an unresolved
    /// `os.environ/` reference included).
    pub fn lax(&self) -> Option<T> {
        match self {
            Self::Value(value) => Some(*value),
            Self::Text(text) => T::from_text(text),
        }
    }
}

impl<T: fmt::Display> fmt::Display for Spelled<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value(value) => value.fmt(formatter),
            Self::Text(text) => formatter.write_str(text),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::Spelled;

    #[rstest]
    #[case::a_number(Spelled::Value(1.5), Some(1.5))]
    #[case::text_that_spells_one(Spelled::Text("10".into()), Some(10.0))]
    #[case::padded_text(Spelled::Text(" 2.5 ".into()), Some(2.5))]
    #[case::digits_grouped_as_python_allows(Spelled::Text("1_000".into()), Some(1000.0))]
    #[case::an_unresolved_reference(Spelled::Text("os.environ/TPM".into()), None)]
    #[case::a_word(Spelled::Text("ten".into()), None)]
    fn a_spelled_number_reads_as_pythons_float(
        #[case] spelled: Spelled<f64>,
        #[case] read: Option<f64>,
    ) {
        assert_eq!(spelled.lax(), read);
    }

    #[rstest]
    #[case::a_number(Spelled::Value(-1), Some(-1))]
    #[case::signed_text(Spelled::Text(" -1 ".into()), Some(-1))]
    #[case::digits_grouped_as_python_allows(Spelled::Text("1_0".into()), Some(10))]
    #[case::a_fraction(Spelled::Text("1.5".into()), None)]
    #[case::a_word(Spelled::Text("last".into()), None)]
    fn a_spelled_integer_reads_as_pythons_int(
        #[case] spelled: Spelled<i64>,
        #[case] read: Option<i64>,
    ) {
        assert_eq!(spelled.lax(), read);
    }
}
