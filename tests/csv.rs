use equatorium::{Column, DataType, Error, Table, csv_header};

const SEPARATORS: [&str; 6] = [",", "|", "\t", ";", "||", "::"];

fn strs(table: &Table, column: usize) -> Vec<Option<&str>> {
    let Column::Dict(d) = table.column(column) else { panic!("not a string column") };
    let rows = d.codes().iter().enumerate();
    rows.map(|(row, &code)| table.is_valid(column, row).then(|| &*d.values()[code as usize]))
        .collect()
}

fn ints(table: &Table, column: usize) -> Vec<Option<i64>> {
    let Column::I64(v) = table.column(column) else { panic!("not an integer column") };
    v.iter().enumerate().map(|(row, &x)| table.is_valid(column, row).then_some(x)).collect()
}

fn line_of(result: Result<Table, Error>) -> usize {
    match result {
        Err(Error::Csv { line, .. }) => line,
        other => panic!("expected a CSV error, got {other:?}"),
    }
}

#[test]
fn quotes_hold_separators_quotes_and_line_endings() {
    let text = "a|b\n\"x|y\"|\"say \"\"hi\"\"\"\n\"two\r\nlines\"|plain\n";
    let schema = [(0, "a", DataType::Str), (1, "b", DataType::Str)];
    let table = Table::from_csv(text, "|", true, &schema).unwrap();
    assert_eq!(strs(&table, 0), [Some("x|y"), Some("two\r\nlines")]);
    assert_eq!(strs(&table, 1), [Some("say \"hi\""), Some("plain")]);
}

#[test]
fn crlf_lf_a_byte_order_mark_and_no_final_line_ending() {
    let text = "\u{feff}id,n\r\n1,2\n3,4";
    let schema = [(0, "id", DataType::I64), (1, "n", DataType::I64)];
    let table = Table::from_csv(text, ",", true, &schema).unwrap();
    assert_eq!(ints(&table, 0), [Some(1), Some(3)]);
    assert_eq!(ints(&table, 1), [Some(2), Some(4)]);
}

#[test]
fn an_empty_field_is_null_and_quoted_empty_is_the_empty_string() {
    let text = "s,n\n,\n\"\",5\n";
    let schema = [(0, "s", DataType::Str), (1, "n", DataType::I64)];
    let table = Table::from_csv(text, ",", true, &schema).unwrap();
    assert_eq!(strs(&table, 0), [None, Some("")]);
    assert_eq!(ints(&table, 1), [None, Some(5)]);
    let quoted_number = Table::from_csv("n\n\"\"\n", ",", true, &[(0, "n", DataType::I64)]);
    assert_eq!(line_of(quoted_number), 2);
}

#[test]
fn the_schema_picks_orders_and_repeats_fields_and_numbers_are_trimmed() {
    let text = "a;b;c\n 1 ;x;\t2.5\n";
    let schema = [(2, "c", DataType::F64), (0, "a", DataType::I64), (0, "a2", DataType::Str)];
    let table = Table::from_csv(text, ";", true, &schema).unwrap();
    assert_eq!((table.width(), table.name(0), table.name(1)), (3, "c", "a"));
    assert_eq!(table.column(0), &Column::F64(vec![2.5]));
    assert_eq!(ints(&table, 1), [Some(1)]);
    assert_eq!(strs(&table, 2), [Some(" 1 ")]);
}

#[test]
fn without_a_header_the_first_record_is_data() {
    let text = "7|pear|3\n9|fig|\n";
    let schema = [(2, "units", DataType::I64), (0, "sku", DataType::I64)];
    let table = Table::from_csv(text, "|", false, &schema).unwrap();
    assert_eq!(ints(&table, 0), [Some(3), None]);
    assert_eq!(ints(&table, 1), [Some(7), Some(9)]);
    let with = Table::from_csv(text, "|", true, &schema).unwrap();
    assert_eq!(ints(&with, 1), [Some(9)]);
    assert_eq!(Table::from_csv("", "|", false, &schema).unwrap().rows(), 0);
}

#[test]
fn a_header_file_gives_the_names_by_position() {
    let names = csv_header("\u{feff}id||\"a||b\"||\r\n1||2||3\n", "||").unwrap();
    assert_eq!(names, ["id", "a||b", ""]);
    assert_eq!(csv_header("", ",").unwrap_err().to_string(), "line 1: no header");
    assert_eq!(csv_header("a\n", "").unwrap_err(), Error::InvalidSeparator(String::new()));
}

#[test]
fn a_header_alone_is_an_empty_table() {
    let table = Table::from_csv("a||b\n", "||", true, &[(1, "b", DataType::F64)]).unwrap();
    assert_eq!(table.rows(), 0);
}

#[test]
fn errors_name_the_physical_line() {
    let schema = [(0, "a", DataType::Str), (1, "n", DataType::I64)];
    // The bad number is on line 4: the quoted field before it spans lines 2 and 3.
    assert_eq!(line_of(Table::from_csv("a,n\n\"x\ny\",1\nz,1 000\n", ",", true, &schema)), 4);
    let err = Table::from_csv("a,n\nx,12,50\n", ",", true, &schema).unwrap_err();
    assert_eq!(err.to_string(), "line 2: 3 fields, expected 2");
    let err = Table::from_csv("a,n\nx,$5\n", ",", true, &schema).unwrap_err();
    assert_eq!(err.to_string(), "line 2: column `n`: `$5` is not an integer");
    assert_eq!(line_of(Table::from_csv("a,n\nx\"y,1\n", ",", true, &schema)), 2);
    assert_eq!(line_of(Table::from_csv("a,n\n\"x\"y,1\n", ",", true, &schema)), 2);
    assert_eq!(line_of(Table::from_csv("a,n\n\"x,1\n", ",", true, &schema)), 2);
    assert_eq!(line_of(Table::from_csv("x,$5\n", ",", false, &schema)), 1);
    let err = Table::from_csv("", ",", true, &schema).unwrap_err();
    assert_eq!(err.to_string(), "line 1: no header");
}

#[test]
fn schema_and_separator_errors() {
    // Checked at the first record, whether or not any data follows it.
    let err = Table::from_csv("a\n", ",", true, &[(1, "b", DataType::I64)]).unwrap_err();
    assert_eq!(err.to_string(), "line 1: column `b` is field 1 of 1, from 0");
    let twice = [(0, "a", DataType::I64), (0, "a", DataType::Str)];
    let err = Table::from_csv("a\n1\n", ",", true, &twice).unwrap_err();
    assert_eq!(err, Error::DuplicateColumn("a".into()));
    for bad in ["", "\"", "\n", ",\r"] {
        let err = Table::from_csv("a\n1\n", bad, true, &[(0, "a", DataType::I64)]).unwrap_err();
        assert_eq!(err, Error::InvalidSeparator(bad.into()));
    }
}

/// xorshift64*, seeded per case, so a failing seed names its table.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as usize % n
    }
}

enum Generated {
    I64(Vec<Option<i64>>),
    F64(Vec<Option<f64>>),
    Str(Vec<Option<String>>),
}

/// Strings built from the characters the grammar treats specially, and every separator.
fn string(rng: &mut Rng) -> String {
    let parts = ["a", " ", "\"", ",", "|", "\t", ";", ":", "\n", "\r\n", "\r", "\u{feff}", "e"];
    (0..rng.below(6)).map(|_| parts[rng.below(parts.len())]).collect()
}

fn number(rng: &mut Rng) -> f64 {
    let special = [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MIN_POSITIVE];
    match rng.below(4) {
        0 => special[rng.below(special.len())],
        1 => f64::from_bits(rng.0),
        _ => (rng.below(1 << 20) as f64 - 5e5) / 64.0,
    }
}

fn generated(rng: &mut Rng, rows: usize) -> Generated {
    let null_rate = [0, 1, 4, 64][rng.below(4)];
    let null = |rng: &mut Rng| null_rate > 0 && rng.below(64) < null_rate;
    match rng.below(3) {
        0 => Generated::I64(
            (0..rows)
                .map(|_| {
                    let edge = [i64::MIN, i64::MAX, 0, -1][rng.below(4)];
                    let x = if rng.below(4) == 0 { edge } else { rng.below(2001) as i64 - 1000 };
                    (!null(rng)).then_some(x)
                })
                .collect(),
        ),
        1 => Generated::F64((0..rows).map(|_| (!null(rng)).then(|| number(rng))).collect()),
        _ => Generated::Str((0..rows).map(|_| (!null(rng)).then(|| string(rng))).collect()),
    }
}

fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// The field a writer could put for a value: numbers padded or quoted at random, a string
/// unquoted when that reads back the same. A string holding any character of the
/// separator is quoted: `|` before a `||` separator would end the field early.
fn field(rng: &mut Rng, separator: &str, value: Option<String>, is_str: bool) -> String {
    let Some(value) = value else { return String::new() };
    if is_str {
        let plain = !value.is_empty()
            && !value.contains(['"', '\n', '\r'])
            && !value.contains(|c| separator.contains(c))
            && !value.starts_with('\u{feff}');
        return if plain && rng.below(2) == 0 { value } else { quote(&value) };
    }
    match rng.below(4) {
        0 => quote(&value),
        1 => {
            let pad = if separator.contains('\t') { " " } else { " \t" };
            format!("{pad}{value} ")
        }
        _ => value,
    }
}

#[test]
fn generated_tables_read_back_as_written() {
    for seed in 0..500_u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let separator = SEPARATORS[rng.below(SEPARATORS.len())];
        let rows = [0, 1, 2, 17, 300][rng.below(5)];
        let columns: Vec<Generated> =
            (0..1 + rng.below(5)).map(|_| generated(&mut rng, rows)).collect();
        let header = rng.below(2) == 0;
        let mut lines: Vec<String> = Vec::new();
        if header {
            lines.push(
                (0..columns.len()).map(|c| format!("c{c}")).collect::<Vec<_>>().join(separator),
            );
        }
        for row in 0..rows {
            let fields: Vec<String> = (columns.iter())
                .map(|column| match column {
                    Generated::I64(v) => {
                        field(&mut rng, separator, v[row].map(|x| x.to_string()), false)
                    }
                    Generated::F64(v) => {
                        field(&mut rng, separator, v[row].map(|x| x.to_string()), false)
                    }
                    Generated::Str(v) => field(&mut rng, separator, v[row].clone(), true),
                })
                .collect();
            lines.push(fields.join(separator));
        }
        let ending = ["\n", "\r\n"][rng.below(2)];
        let mut text = if rng.below(4) == 0 { "\u{feff}".to_owned() } else { String::new() };
        text += &lines.join(ending);
        // An empty last line is a record only if a line ending follows it, and a line
        // ending alone is a record.
        if lines.last().is_some_and(|last| last.is_empty() || rng.below(2) == 0) {
            text += ending;
        }
        // Some of the fields, in a random order.
        let mut picked: Vec<usize> = (0..columns.len()).collect();
        for i in (1..picked.len()).rev() {
            picked.swap(i, rng.below(i + 1));
        }
        picked.truncate(1 + rng.below(columns.len()));
        let names: Vec<String> = picked.iter().map(|at| format!("t{at}")).collect();
        let schema: Vec<(usize, &str, DataType)> = (picked.iter().zip(&names))
            .map(|(&at, name)| {
                let ty = match columns[at] {
                    Generated::I64(_) => DataType::I64,
                    Generated::F64(_) => DataType::F64,
                    Generated::Str(_) => DataType::Str,
                };
                (at, name.as_str(), ty)
            })
            .collect();
        let table = Table::from_csv(&text, separator, header, &schema)
            .unwrap_or_else(|e| panic!("seed {seed}: {e}\n{text:?}"));
        assert_eq!(table.rows(), rows, "seed {seed}: {text:?}");
        for (c, &at) in picked.iter().enumerate() {
            match (&columns[at], table.column(c)) {
                (Generated::I64(v), Column::I64(_)) => {
                    assert_eq!(&ints(&table, c), v, "seed {seed}, column {c}");
                }
                (Generated::F64(v), Column::F64(read)) => {
                    // Text has one NaN, so a NaN's payload is not kept.
                    let bits = |x: f64| if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() };
                    let read = (0..rows).map(|row| table.is_valid(c, row).then(|| bits(read[row])));
                    let v: Vec<_> = v.iter().map(|x| x.map(bits)).collect();
                    assert_eq!(read.collect::<Vec<_>>(), v, "seed {seed}, column {c}");
                }
                (Generated::Str(v), Column::Dict(_)) => {
                    let v: Vec<_> = v.iter().map(Option::as_deref).collect();
                    assert_eq!(strs(&table, c), v, "seed {seed}, column {c}");
                }
                _ => panic!("seed {seed}: column {c} has the wrong type"),
            }
        }
    }
}
