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

enum Values<'a> {
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str(Vec<Cow<'a, str>>),
}

impl Table {
    /// A table from delimited text: the first record names the columns, and `schema`
    /// picks the ones to load, their types and their order. Other columns are skipped.
    /// Fields are split at `separator`, any string without a quote or a line ending; a
    /// field in quotes may hold the separator, line endings, and `""` for a quote. An
    /// empty unquoted field is null; `""` is the empty string. Spaces and tabs around a
    /// number are ignored.
    ///
    /// ```
    /// use equatorium::{Column, DataType, Table};
    /// let text = "sku|name|price|units\n7|\"pear|green\"|1.5|3\n9|fig||\n";
    /// let schema = [("name", DataType::Str), ("units", DataType::I64)];
    /// let table = Table::from_csv(text, "|", &schema)?;
    /// assert_eq!(table.name(1), "units");
    /// assert_eq!(table.column(1), &Column::I64(vec![3, 0]));
    /// assert!(!table.is_valid(1, 1));
    /// # Ok::<(), equatorium::Error>(())
    /// ```
    pub fn from_csv(
        text: &str,
        separator: &str,
        schema: &[(&str, DataType)],
    ) -> Result<Table, Error> {
        if separator.is_empty() || separator.contains(['"', '\r', '\n']) {
            return Err(Error::InvalidSeparator(separator.to_owned()));
        }
        let rest = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut records = Records { rest, separator, line: 1 };
        let header =
            records.next().ok_or(Error::Csv { line: 1, message: "no header".into() })??;
        let names: Vec<&str> = header.iter().map(|field| &*field.text).collect();
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(Error::DuplicateColumn((*name).to_owned()));
            }
        }
        let at = schema.iter().map(|&(name, _)| {
            names.iter().position(|&n| n == name).ok_or_else(|| Error::UnknownColumn(name.into()))
        });
        let at: Vec<usize> = at.collect::<Result<_, _>>()?;
        let mut columns: Vec<(Values, Vec<bool>)> = (schema.iter())
            .map(|&(_, ty)| match ty {
                DataType::I64 => Values::I64(Vec::new()),
                DataType::F64 => Values::F64(Vec::new()),
                DataType::Str => Values::Str(Vec::new()),
            })
            .map(|values| (values, Vec::new()))
            .collect();
        let width = header.len();
        for record in records {
            let mut record = record?;
            if record.len() != width {
                let message = format!("{} fields, expected {width}", record.len());
                return Err(Error::Csv { line: record[0].line, message });
            }
            for ((&field, (values, valid)), &(name, _)) in at.iter().zip(&mut columns).zip(schema) {
                let field = &mut record[field];
                let text = std::mem::take(&mut field.text);
                let null = text.is_empty() && !field.quoted;
                valid.push(!null);
                let number = text.trim_matches([' ', '\t']);
                let wrong = |kind| Error::Csv {
                    line: field.line,
                    message: format!("column `{name}`: `{text}` is not {kind}"),
                };
                match values {
                    Values::I64(v) if null => v.push(0),
                    Values::I64(v) => v.push(number.parse().map_err(|_| wrong("an integer"))?),
                    Values::F64(v) if null => v.push(0.0),
                    Values::F64(v) => v.push(number.parse().map_err(|_| wrong("a number"))?),
                    Values::Str(v) => v.push(text),
                }
            }
        }
        let columns = schema.iter().zip(columns).map(|(&(name, _), (values, valid))| {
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
