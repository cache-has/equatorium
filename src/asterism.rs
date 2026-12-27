//! A fact table and the dimensions its foreign keys refer to: a star, one level deep.

use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::{Range, RangeInclusive};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::hash::IntMap;
use crate::result::Built;
use crate::{BoundAgg, Column, DataType, Error, Plan, Query, ResultSet, Table, Values};

/// The queryable model: a fact table, and for each foreign key of it a dimension table
/// with one row per member. A query names a fact column by its name and a dimension's
/// attribute as `dimension.attribute`; the engine follows the keys.
///
/// The columns are numbered once, across the tables: the fact table's first, then each
/// dimension's in turn. A plan refers to them by that number.
///
/// A fact row whose foreign key is null, or holds a key its dimension lacks, keeps its
/// measures, and that dimension's attributes are null for it, so a total is the same
/// whatever dimension it is grouped by.
///
/// ```
/// use equatorium::{Aggregate, Asterism, Backend, Column, DictColumn, Query, Reference, Table, Value, bind};
///
/// let sales = Table::new(vec![
///     ("store", Column::I64(vec![1, 2, 1, 9])),
///     ("units", Column::I64(vec![5, 7, 3, 4])),
/// ])?;
/// let stores = Table::new(vec![
///     ("id", Column::I64(vec![1, 2])),
///     ("region", Column::Dict(DictColumn::from_strs(["north", "south"])?)),
/// ])?;
/// let asterism = Asterism::new(sales, vec![("store", stores, "id", "store")])?;
/// let query = Query::new().group_by("store.region").aggregate(Aggregate::Sum("units".into()));
/// let result = Reference.execute(&asterism, &bind(&asterism, &query)?)?;
/// assert_eq!(result.rows(), [
///     vec![Value::Str("north".into()), Value::I64(8)],
///     vec![Value::Str("south".into()), Value::I64(7)],
///     // Store 9 is not in the dimension.
///     vec![Value::Null, Value::I64(4)],
/// ]);
/// # Ok::<(), equatorium::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Asterism {
    fact: Table,
    dimensions: Vec<Dimension>,
    /// Of every column, by its number: the fact table's names, then `dimension.attribute`.
    names: Vec<String>,
    /// Of every column, by its number: the dimension it is in (`None` for the fact table)
    /// and its index there.
    sources: Vec<(Option<usize>, usize)>,
    hierarchies: Vec<Hierarchy>,
    /// Unique to this asterism and its clones, which hold the same rows, as tables never
    /// change: what a result names to say where it came from. An address would not do, as
    /// a result outlives its asterism and a new one may take the address.
    id: u64,
}

/// Two asterisms of the same tables and hierarchies are equal, whatever their ids.
impl PartialEq for Asterism {
    fn eq(&self, other: &Self) -> bool {
        let Self { fact, dimensions, names, sources, hierarchies, id: _ } = self;
        (fact, dimensions, names, sources, hierarchies)
            == (&other.fact, &other.dimensions, &other.names, &other.sources, &other.hierarchies)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dimension {
    name: String,
    /// With one row more, all null, if some fact row has no member here: a missing
    /// member's attributes are that row's.
    pub(crate) table: Table,
    /// Its column of keys, each unique and not null.
    pub(crate) key: usize,
    /// The fact table's column that refers to `key`.
    pub(crate) foreign_key: usize,
    /// For each fact row, the row of `table` that is its member, the row of nulls where it
    /// has none (Valduriez 1987, a join index): found once, as the tables never change.
    pub(crate) positions: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
struct Hierarchy {
    /// `dimension.hierarchy`.
    name: String,
    /// Coarsest first, by name and by column number.
    levels: Vec<String>,
    columns: Vec<usize>,
    /// For each level but the coarsest, a member row with each of its values, kept from
    /// the check: the dependency it checked makes any such member's coarser values those
    /// of every member with that value.
    members: Vec<Members>,
}

/// Of each value of a level, a row of the dimension's table that has it.
#[derive(Debug, Clone, PartialEq)]
enum Members {
    I64(IntMap<u32>),
    /// By the level's code: codes are dense, so a vector, `u32::MAX` where no member has it.
    Str(Vec<u32>),
}

/// A key of either type, compared by value: string keys are matched by their strings, so
/// the two tables' dictionaries need not agree.
#[derive(PartialEq, Eq, Hash)]
pub(crate) enum KeyValue<'a> {
    I64(i64),
    Str(&'a str),
}

impl<'a> KeyValue<'a> {
    /// `None` for a null.
    pub(crate) fn at(table: &'a Table, column: usize, row: usize) -> Option<Self> {
        table.is_valid(column, row).then(|| match table.column(column) {
            Column::I64(v) => KeyValue::I64(v[row]),
            Column::Dict(d) => KeyValue::Str(&d.values()[d.codes()[row] as usize]),
            Column::F64(_) => unreachable!("keys and levels are never floats"),
        })
    }
}

/// Of a hierarchy's levels, the finest a query's keys name.
fn finest(levels: &[String], keys: &[String]) -> Option<usize> {
    levels.iter().rposition(|level| keys.contains(level))
}

/// The values that rows `rows` read: in place without positions, else copied through them.
pub(crate) fn window<'a, T: Copy>(
    values: &'a [T],
    positions: Option<&[u32]>,
    rows: Range<usize>,
) -> Cow<'a, [T]> {
    match positions {
        None => Cow::Borrowed(&values[rows]),
        Some(positions) => positions[rows].iter().map(|&p| values[p as usize]).collect(),
    }
}

impl From<Table> for Asterism {
    /// A table alone: an asterism with no dimensions.
    fn from(fact: Table) -> Self {
        Self::new::<String>(fact, vec![]).expect("a table without dimensions has nothing to check")
    }
}

impl Asterism {
    /// Each dimension is `(name, table, key, foreign_key)`: its table's column of keys and
    /// the fact table's column that refers to it, both integers or both strings. The keys
    /// of a dimension must be unique and not null.
    pub fn new<N: Into<String>>(
        fact: Table,
        dimensions: Vec<(N, Table, &str, &str)>,
    ) -> Result<Self, Error> {
        let mut names: Vec<String> = (0..fact.width()).map(|c| fact.name(c).to_owned()).collect();
        let mut sources: Vec<_> = (0..fact.width()).map(|c| (None, c)).collect();
        let mut built = Vec::with_capacity(dimensions.len());
        for (d, (name, table, key, foreign_key)) in dimensions.into_iter().enumerate() {
            let name = name.into();
            if built.iter().any(|d: &Dimension| d.name == name) {
                return Err(Error::DuplicateDimension(name));
            }
            let (key, foreign_key) = (table.index_of(key)?, fact.index_of(foreign_key)?);
            let types = (table.column(key).data_type(), fact.column(foreign_key).data_type());
            if types.0 != types.1 || types.0 == DataType::F64 {
                return Err(Error::TypeMismatch(format!(
                    "dimension `{name}` has a key of {:?}, its foreign key is {:?}",
                    types.0, types.1
                )));
            }
            let mut members = HashMap::with_capacity(table.rows());
            for row in 0..table.rows() {
                let value = KeyValue::at(&table, key, row).ok_or_else(|| {
                    Error::InvalidKey(format!("dimension `{name}` has a null key at row {row}"))
                })?;
                if members.insert(value, row).is_some() {
                    return Err(Error::InvalidKey(format!(
                        "dimension `{name}` has the key of row {row} twice"
                    )));
                }
            }
            // The row of nulls, if there is to be one, comes after the last member.
            let nulls = u32::try_from(table.rows()).ok().filter(|&rows| rows < u32::MAX);
            let nulls = nulls.ok_or_else(|| {
                Error::Unsupported(format!("dimension `{name}` has over 2^32 - 2 members"))
            })?;
            let member = |row| Some(*members.get(&KeyValue::at(&fact, foreign_key, row)?)? as u32);
            let positions: Vec<u32> =
                (0..fact.rows()).map(|row| member(row).unwrap_or(nulls)).collect();
            let missing = positions.contains(&nulls);
            let table = if missing { table.with_null_row() } else { table };
            for c in 0..table.width() {
                names.push(format!("{name}.{}", table.name(c)));
                sources.push((Some(d), c));
            }
            built.push(Dimension { name, table, key, foreign_key, positions });
        }
        for (i, name) in names.iter().enumerate() {
            if names[..i].contains(name) {
                return Err(Error::DuplicateColumn(name.clone()));
            }
        }
        static IDS: AtomicU64 = AtomicU64::new(0);
        let id = IDS.fetch_add(1, Ordering::Relaxed);
        Ok(Self { fact, dimensions: built, names, sources, hierarchies: vec![], id })
    }

    /// Declares a hierarchy of one dimension: its levels by name, coarsest first, as Gray
    /// et al. (1997) write `ROLLUP(year, month, day)`. Its name is the dimension's,
    /// `dimension.name`.
    ///
    /// Each member with a value at a level has one value, possibly null, at the level
    /// above, checked here as the tables never change. A member null at a level is not
    /// constrained above it: a city not known may lie in any region.
    ///
    /// ```
    /// use equatorium::{Asterism, Column, DictColumn, Error, Table};
    ///
    /// let strings = |s: &[&str]| Column::Dict(DictColumn::from_strs(s).unwrap());
    /// let stores = Table::new(vec![
    ///     ("id", Column::I64(vec![1, 2, 3])),
    ///     ("city", strings(&["York", "Leeds", "York"])),
    ///     ("region", strings(&["north", "north", "south"])),
    /// ])?;
    /// let sales = Table::new(vec![("store", Column::I64(vec![1, 2, 3]))])?;
    /// let asterism = Asterism::new(sales, vec![("store", stores, "id", "store")])?;
    /// let by_store = asterism.clone().with_hierarchy("geography", &["store.region", "store.id"])?;
    /// assert_eq!(by_store.hierarchy("store.geography").unwrap(), ["store.region", "store.id"]);
    /// // York is in two regions, at rows 0 and 2.
    /// let by_city = asterism.with_hierarchy("geography", &["store.region", "store.city"]);
    /// assert_eq!(by_city, Err(Error::NotAHierarchy {
    ///     finer: "store.city".into(),
    ///     coarser: "store.region".into(),
    ///     rows: [0, 2],
    /// }));
    /// # Ok::<(), Error>(())
    /// ```
    pub fn with_hierarchy(mut self, name: &str, levels: &[&str]) -> Result<Self, Error> {
        let invalid = |why: String| Err(Error::InvalidHierarchy(format!("`{name}`: {why}")));
        let columns = levels.iter().map(|&l| self.index_of(l)).collect::<Result<Vec<_>, _>>()?;
        let Some(&first) = columns.first() else { return invalid("no levels".into()) };
        let Some(d) = self.sources[first].0 else {
            return invalid(format!("`{}` is a fact column", levels[0]));
        };
        for (i, &c) in columns.iter().enumerate() {
            if self.sources[c].0 != Some(d) {
                return invalid(format!(
                    "`{}` is not in dimension `{}`",
                    levels[i], self.dimensions[d].name
                ));
            }
            if self.column(c).data_type() == DataType::F64 {
                return Err(Error::TypeMismatch(format!("level `{}` is a float", levels[i])));
            }
            if columns[..i].contains(&c) {
                return invalid(format!("`{}` is a level twice", levels[i]));
            }
        }
        let name = format!("{}.{name}", self.dimensions[d].name);
        if self.hierarchies.iter().any(|h| h.name == name) {
            return invalid("declared twice".into());
        }
        let table = &self.dimensions[d].table;
        let mut members = Vec::with_capacity(columns.len() - 1);
        for pair in columns.windows(2) {
            let ((_, coarser), (_, finer)) = (self.sources[pair[0]], self.sources[pair[1]]);
            let mut above = HashMap::with_capacity(table.rows());
            for row in 0..table.rows() {
                let Some(value) = KeyValue::at(table, finer, row) else { continue };
                let coarse = KeyValue::at(table, coarser, row);
                match above.get(&value) {
                    None => {
                        above.insert(value, (coarse, row));
                    }
                    Some((seen, first)) if *seen != coarse => {
                        return Err(Error::NotAHierarchy {
                            finer: self.names[pair[1]].clone(),
                            coarser: self.names[pair[0]].clone(),
                            rows: [*first, row],
                        });
                    }
                    Some(_) => {}
                }
            }
            let rows = above.into_iter().map(|(value, (_, row))| (value, row as u32));
            members.push(match table.column(finer) {
                Column::Dict(d) => {
                    let mut by_code = vec![u32::MAX; d.values().len()];
                    for (_, row) in rows {
                        by_code[d.codes()[row as usize] as usize] = row;
                    }
                    Members::Str(by_code)
                }
                _ => Members::I64(
                    rows.map(|(value, row)| match value {
                        KeyValue::I64(v) => (v, row),
                        KeyValue::Str(_) => unreachable!("an integer column has integer values"),
                    })
                    .collect(),
                ),
            });
        }
        let levels = levels.iter().map(|&l| l.to_owned()).collect();
        self.hierarchies.push(Hierarchy { name, levels, columns, members });
        Ok(self)
    }

    /// A hierarchy's levels, coarsest first, by its name `dimension.hierarchy`.
    pub fn hierarchy(&self, name: &str) -> Option<&[String]> {
        self.hierarchies.iter().find(|h| h.name == name).map(|h| &h.levels[..])
    }

    /// The query one level finer in a hierarchy: its next level after the finest the query
    /// groups by is added after that key, keeping the coarser ones, as Gray et al. (1997)
    /// drill down from a sub-total; the coarsest level is added last if the query groups by
    /// none. Filters and aggregates stay.
    ///
    /// ```
    /// use equatorium::{Aggregate, Asterism, Column, DictColumn, Error, Query, Table};
    ///
    /// let strings = |s: &[&str]| Column::Dict(DictColumn::from_strs(s).unwrap());
    /// let stores = Table::new(vec![
    ///     ("id", Column::I64(vec![1, 2])),
    ///     ("city", strings(&["York", "Bath"])),
    ///     ("region", strings(&["north", "south"])),
    /// ])?;
    /// let sales = Table::new(vec![("store", Column::I64(vec![1, 2, 1]))])?;
    /// let asterism = Asterism::new(sales, vec![("store", stores, "id", "store")])?
    ///     .with_hierarchy("geography", &["store.region", "store.city"])?;
    /// let total = Query::new().aggregate(Aggregate::Count);
    /// let by_region = asterism.drill_down(&total, "store.geography")?;
    /// assert_eq!(by_region.group_by, ["store.region"]);
    /// let by_city = asterism.drill_down(&by_region, "store.geography")?;
    /// assert_eq!(by_city.group_by, ["store.region", "store.city"]);
    /// assert!(matches!(asterism.drill_down(&by_city, "store.geography"), Err(Error::NoLevel(_))));
    /// assert_eq!(asterism.roll_up(&by_city, "store.geography")?, by_region);
    /// # Ok::<(), Error>(())
    /// ```
    pub fn drill_down(&self, query: &Query, hierarchy: &str) -> Result<Query, Error> {
        let levels = self.levels(hierarchy)?;
        let mut query = query.clone();
        let keys = &mut query.group_by;
        match finest(levels, keys) {
            None => keys.push(levels[0].clone()),
            Some(i) => {
                let next = levels.get(i + 1).ok_or_else(|| {
                    Error::NoLevel(format!("`{}` is the finest of `{hierarchy}`", levels[i]))
                })?;
                let at = keys.iter().rposition(|k| *k == levels[i]).expect("`finest` found it");
                keys.insert(at + 1, next.clone());
            }
        }
        Ok(query)
    }

    /// The query one level coarser in a hierarchy: the finest level the query groups by
    /// becomes the level above it, or is removed where that is a key already or there is
    /// none above (Gray et al.'s ALL for this dimension). `roll_up` of `drill_down` is the
    /// query again. Every key of the finest level goes.
    pub fn roll_up(&self, query: &Query, hierarchy: &str) -> Result<Query, Error> {
        let levels = self.levels(hierarchy)?;
        let mut query = query.clone();
        let keys = &mut query.group_by;
        let i = finest(levels, keys).ok_or_else(|| {
            Error::NoLevel(format!("the query groups by no level of `{hierarchy}`"))
        })?;
        let at = keys.iter().position(|k| *k == levels[i]).expect("`finest` found it");
        keys.retain(|k| *k != levels[i]);
        if i > 0 && !keys.contains(&levels[i - 1]) {
            keys.insert(at, levels[i - 1].clone());
        }
        Ok(query)
    }

    /// Key column `coarser`, a level of a hierarchy, for each group of `result`, read from
    /// the result's key at the nearest finer level of that hierarchy (`keys` are its key
    /// columns) through a member with the group's value there. `None` if no key is such a
    /// level. `Err` says why a group cannot be mapped: a null finer value, or a null at a
    /// level between, may lie under several values above, as a member null at a level is
    /// not constrained above it.
    pub(crate) fn level_above(
        &self,
        coarser: usize,
        keys: &[usize],
        result: &ResultSet,
    ) -> Option<Result<Built, String>> {
        let (h, top, finer, at) = self.hierarchies.iter().find_map(|h| {
            let top = h.columns.iter().position(|&c| c == coarser)?;
            let at = |l: usize| keys.iter().position(|&k| k == h.columns[l]).map(|at| (l, at));
            let (finer, at) = (top + 1..h.columns.len()).find_map(at)?;
            Some((h, top, finer, at))
        })?;
        let (table, _) = self.table(coarser);
        let column = |level: usize| self.sources[h.columns[level]].1;
        let (values, valid) = (&result.values()[at], result.validity(at));
        let mut rows = Vec::with_capacity(result.len());
        for group in 0..result.len() {
            if valid.is_some_and(|valid| !valid[group]) {
                return Some(Err(format!(
                    "a group null at `{}` may lie under several values of `{}`",
                    h.levels[finer], h.levels[top]
                )));
            }
            let row = match (&h.members[finer - 1], values, table.column(column(finer))) {
                (Members::I64(members), Values::I64(v), _) => members.get(&v[group]).copied(),
                (Members::Str(by_code), Values::Str(d), Column::Dict(level)) => {
                    let code = level.code_of(&d.values()[d.codes()[group] as usize]);
                    code.map(|c| by_code[c as usize]).filter(|&row| row != u32::MAX)
                }
                _ => unreachable!("a result's key has its column's type"),
            };
            let Some(row) = row.map(|row| row as usize) else {
                return Some(Err(format!("no member has group {group}'s `{}`", h.levels[finer])));
            };
            if let Some(l) = (top + 1..finer).find(|&l| !table.is_valid(column(l), row)) {
                return Some(Err(format!(
                    "members null at `{}` may lie under several values of `{}`",
                    h.levels[l], h.levels[top]
                )));
            }
            rows.push(row);
        }
        let above = column(top);
        let mapped = match table.column(above) {
            Column::I64(v) => Values::I64(rows.iter().map(|&r| v[r]).collect()),
            Column::Dict(d) => Values::Str(d.sharing(rows.iter().map(|&r| d.codes()[r]).collect())),
            Column::F64(_) => unreachable!("a level is never a float"),
        };
        let valid: Vec<bool> = rows.iter().map(|&r| table.is_valid(above, r)).collect();
        Some(Ok((mapped, valid.contains(&false).then_some(valid))))
    }

    fn levels(&self, hierarchy: &str) -> Result<&[String], Error> {
        self.hierarchy(hierarchy).ok_or_else(|| Error::UnknownHierarchy(hierarchy.to_owned()))
    }

    pub fn fact(&self) -> &Table {
        &self.fact
    }

    pub(crate) fn dimensions(&self) -> &[Dimension] {
        &self.dimensions
    }

    /// A dimension's table, by its name. It has one row more than it was given, null in
    /// every column, if some fact row has no member in it: that row's attributes are a
    /// missing member's.
    pub fn dimension(&self, name: &str) -> Option<&Table> {
        self.dimensions.iter().find(|d| d.name == name).map(|d| &d.table)
    }

    /// The table a column is in, `None` for the fact table, and its index there.
    pub(crate) fn source(&self, column: usize) -> (Option<usize>, usize) {
        self.sources[column]
    }

    pub(crate) fn table(&self, column: usize) -> (&Table, usize) {
        match self.sources[column] {
            (None, c) => (&self.fact, c),
            (Some(d), c) => (&self.dimensions[d].table, c),
        }
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The fact table's rows: those a query runs over.
    pub(crate) fn rows(&self) -> usize {
        self.fact.rows()
    }

    /// Of a dimension's column, the row of its table that each fact row reads; `None` for a
    /// column of the fact table. Each is below the rows of the column's table.
    pub(crate) fn positions(&self, index: usize) -> Option<&[u32]> {
        self.sources[index].0.map(|d| &self.dimensions[d].positions[..])
    }

    /// The row of a column's table that a fact row reads.
    pub(crate) fn row_in(&self, index: usize, row: usize) -> usize {
        self.positions(index).map_or(row, |positions| positions[row] as usize)
    }

    /// Of a column's values in its own table, those that fact rows `rows` read: in place for
    /// the fact table's, copied through the positions for a dimension's.
    pub(crate) fn window<'a, T: Copy>(
        &self,
        index: usize,
        values: &'a [T],
        rows: Range<usize>,
    ) -> Cow<'a, [T]> {
        window(values, self.positions(index), rows)
    }

    /// The validity bits of a column, by the rows of its own table, if it has nulls.
    pub(crate) fn validity_words(&self, index: usize) -> Option<&[u64]> {
        let (table, c) = self.table(index);
        table.validity_words(c)
    }

    pub(crate) fn has_nulls(&self, index: usize) -> bool {
        let (table, c) = self.table(index);
        table.has_nulls(c)
    }

    pub(crate) fn any_nulls(&self) -> bool {
        self.fact.any_nulls() || self.dimensions.iter().any(|d| d.table.any_nulls())
    }

    pub(crate) fn null_key(&self, index: usize) -> Option<i64> {
        let (table, c) = self.table(index);
        table.null_key(c)
    }

    pub(crate) fn column(&self, index: usize) -> &Column {
        let (table, c) = self.table(index);
        table.column(c)
    }

    /// The range of an integer column in its own table: for a dimension's attribute, over
    /// its members, whether any fact row refers to them or not.
    pub(crate) fn range(&self, index: usize) -> Option<RangeInclusive<i64>> {
        let (table, c) = self.table(index);
        table.range(c)
    }

    pub fn name(&self, index: usize) -> &str {
        &self.names[index]
    }

    pub fn index_of(&self, name: &str) -> Result<usize, Error> {
        self.names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| Error::UnknownColumn(name.to_owned()))
    }

    /// The dimensions' columns a plan reads, each once, in order.
    pub(crate) fn read_through_keys(&self, plan: &Plan) -> Vec<usize> {
        let mut columns = plan.keys.clone();
        for measure in plan.aggs.iter().filter_map(BoundAgg::measure) {
            measure.columns(&mut columns);
        }
        if let Some(filter) = &plan.filter {
            filter.columns(&mut columns);
        }
        columns.retain(|&c| self.sources[c].0.is_some());
        columns.sort_unstable();
        columns.dedup();
        columns
    }
}
