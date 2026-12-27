//! Delimited text, read by the grammar of RFC 4180 (Shafranovich, IETF 2005) with any
//! separator in place of its comma.

use std::borrow::Cow;

use crate::{Column, DataType, DictColumn, Error, Table};

struct Field<'a> {
    text: Cow<'a, str>,
    /// An empty quoted field is the empty string; an empty unquoted one is null.
    quoted: bool,
    /// The physical line the field starts on, counted from 1.
    line: usize,
}

struct Records<'a> {
    rest: &'a str,
    separator: &'a str,
    line: usize,
}

impl<'a> Records<'a> {
    fn new(text: &'a str, separator: &'a str) -> Result<Self, Error> {
        if separator.is_empty() || separator.contains(['"', '\r', '\n']) {
            return Err(Error::InvalidSeparator(separator.to_owned()));
        }
        let rest = text.strip_prefix('\u{feff}').unwrap_or(text);
        Ok(Records { rest, separator, line: 1 })
    }

    fn error(&self, line: usize, message: impl Into<String>) -> Error {
        Error::Csv { line, message: message.into() }
    }

    /// Where an unquoted field ends: at the separator or a line ending, found in one pass,
    /// so a wide line is not scanned once per field.
    fn end_of_unquoted(&self) -> usize {
        let first = self.separator.chars().next().expect("the separator is not empty");
        let mut from = 0;
        while let Some(at) = self.rest[from..].find(['\n', first]).map(|at| from + at) {
            if self.rest[at..].starts_with(['\n']) || self.rest[at..].starts_with(self.separator) {
                return at;
            }
            from = at + first.len_utf8();
        }
        self.rest.len()
    }

    fn field(&mut self) -> Result<Field<'a>, Error> {
        let line = self.line;
        let Some(quoted) = self.rest.strip_prefix('"') else {
            let end = self.end_of_unquoted();
            let text = &self.rest[..end];
            let text = text.strip_suffix('\r').filter(|_| self.rest[end..].starts_with('\n'));
            let text = text.unwrap_or(&self.rest[..end]);
            if text.contains('"') {
                return Err(self.error(line, format!("a quote inside the unquoted field `{text}`")));
            }
            self.rest = &self.rest[end..];
            return Ok(Field { text: Cow::Borrowed(text), quoted: false, line });
        };
        let mut text = String::new();
        let mut rest = quoted;
        loop {
            let Some(at) = rest.find('"') else {
                return Err(self.error(line, "a quoted field with no closing quote"));
            };
            text.push_str(&rest[..at]);
            self.line += rest[..at].matches('\n').count();
            rest = &rest[at + 1..];
            match rest.strip_prefix('"') {
                Some(after) => {
                    text.push('"');
                    rest = after;
                }
                None => break,
            }
        }
        self.rest = rest;
        if !(rest.is_empty()
            || rest.starts_with(self.separator)
            || rest.starts_with('\n')
            || rest.starts_with("\r\n"))
        {
            return Err(self.error(self.line, "text after a closing quote"));
        }
        Ok(Field { text: Cow::Owned(text), quoted: true, line })
    }

    fn record(&mut self) -> Result<Vec<Field<'a>>, Error> {
        let mut fields = vec![self.field()?];
        while let Some(rest) = self.rest.strip_prefix(self.separator) {
            self.rest = rest;
            fields.push(self.field()?);
        }
        let rest = self.rest.strip_prefix('\r').unwrap_or(self.rest);
        if let Some(rest) = rest.strip_prefix('\n') {
            self.rest = rest;
            self.line += 1;
        }
        Ok(fields)
    }
}

impl<'a> Iterator for Records<'a> {
    type Item = Result<Vec<Field<'a>>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        (!self.rest.is_empty()).then(|| self.record())
    }
}

/// The fields of the first record of delimited text, read as `Table::from_csv` reads it:
/// the names in a header file, or atop a data file, for finding a field's position by name.
///
/// ```
/// use equatorium::{DataType, Table, csv_header};
/// let names = csv_header("sku|name|units\n", "|")?;
/// let at = |name| names.iter().position(|n| n == name).expect("in the header file");
/// let schema = [(at("units"), "units", DataType::I64)];
/// let table = Table::from_csv("7|pear|3\n9|fig|5\n", "|", false, &schema)?;
/// assert_eq!(table.rows(), 2);
/// # Ok::<(), equatorium::Error>(())
/// ```
pub fn csv_header(text: &str, separator: &str) -> Result<Vec<String>, Error> {
    let first = Records::new(text, separator)?.next();
    let first = first.ok_or(Error::Csv { line: 1, message: "no header".into() })??;
    Ok(first.into_iter().map(|field| field.text.into_owned()).collect())
}

enum Values<'a> {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str(Vec<Cow<'a, str>>),
}

impl Table {
    /// A table from delimited text. `schema` lists the columns to load, in the table's
    /// order: the field each comes from, counted from 0, its name and its type. Other
    /// fields are skipped. With `header`, the first record is skipped; its names are not
    /// read, so a file with a header and one without load by the same schema. Fields are
    /// split at `separator`, any string without a quote or a line ending; a field in
    /// quotes may hold the separator, line endings, and `""` for a quote. An empty unquoted
    /// field is null; `""` is the empty string. Spaces and tabs around a number are
    /// ignored. Every record has as many fields as the first.
    ///
    /// ```
    /// use equatorium::{Column, DataType, Table};
    /// let text = "sku|name|price|units\n7|\"pear|green\"|1.5|3\n9|fig||\n";
    /// let schema = [(1, "name", DataType::Str), (3, "units", DataType::I64)];
    /// let table = Table::from_csv(text, "|", true, &schema)?;
    /// assert_eq!(table.name(1), "units");
    /// assert_eq!(table.column(1), &Column::I64(vec![3, 0]));
    /// assert!(!table.is_valid(1, 1));
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn from_csv(
        text: &str,
        separator: &str,
        header: bool,
        schema: &[(usize, &str, DataType)],
    ) -> Result<Table, Error> {
        let mut records = Records::new(text, separator)?.peekable();
        let width = match records.peek() {
            None if header => return Err(Error::Csv { line: 1, message: "no header".into() }),
            None => 0,
            Some(Err(_)) => return Err(records.next().and_then(Result::err).expect("peeked")),
            Some(Ok(first)) => first.len(),
        };
        if let Some(&(at, name, _)) = schema.iter().find(|&&(at, _, _)| at >= width && width > 0) {
            let message = format!("column `{name}` is field {at} of {width}, from 0");
            return Err(Error::Csv { line: 1, message });
        }
        if header {
            records.next();
        }
        let mut columns: Vec<(Values, Vec<bool>)> = (schema.iter())
            .map(|&(_, _, ty)| match ty {
                DataType::I64 => Values::I64(Vec::new()),
                DataType::F64 => Values::F64(Vec::new()),
                DataType::Str => Values::Str(Vec::new()),
            })
            .map(|values| (values, Vec::new()))
            .collect();
        for record in records {
            let record = record?;
            let line = record[0].line;
            if record.len() != width {
                let message = format!("{} fields, expected {width}", record.len());
                return Err(Error::Csv { line, message });
            }
            for (&(at, name, _), (values, valid)) in schema.iter().zip(&mut columns) {
                let field = &record[at];
                let null = field.text.is_empty() && !field.quoted;
                valid.push(!null);
                let number = field.text.trim_matches([' ', '\t']);
                let wrong = |kind| Error::Csv {
                    line: field.line,
                    message: format!("column `{name}`: `{}` is not {kind}", field.text),
                };
                match values {
                    Values::I64(v) if null => v.push(0),
                    Values::I64(v) => v.push(number.parse().map_err(|_| wrong("an integer"))?),
                    Values::F64(v) if null => v.push(0.0),
                    Values::F64(v) => v.push(number.parse().map_err(|_| wrong("a number"))?),
                    Values::Str(v) => v.push(field.text.clone()),
                }
            }
        }
        let columns = schema.iter().zip(columns).map(|(&(_, name, _), (values, valid))| {
            let column = match values {
                Values::I64(v) => Column::I64(v),
                Values::F64(v) => Column::F64(v),
                Values::Str(v) => Column::Dict(DictColumn::from_strs(v)?),
            };
            Ok((name, column, Some(valid)))
        });
        Table::with_nulls(columns.collect::<Result<_, Error>>()?)
    }
}
