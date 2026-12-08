use std::{collections::HashMap, hash::Hash, iter::once, ops::{Add, Div, Mul, Neg, Sub}};

pub mod zero_impls;

pub trait Zero {
    fn zero() -> Self;

    fn is_zero(&self) -> bool;
}

pub trait LinearSpace {
    type Variable: Eq + Hash + Clone;
    type Field: Add<Output=Self::Field> + Mul<Output=Self::Field> + Div<Output=Self::Field> + Sub<Output=Self::Field> + Neg<Output=Self::Field> + Copy + PartialEq + Zero;

    fn variables() -> impl Iterator<Item = Self::Variable>;
}

pub trait Equation<LS: LinearSpace> {
    fn parameter(&self, v: &LS::Variable) -> LS::Field;

    fn result(&self) -> LS::Field;

    fn to_hashmap(&self) -> HashMap<Option<LS::Variable>, LS::Field> {
        let mut map = LS::variables().map(
            |x| {
                let value = self.parameter(&x);
                (Some(x),value)
            } 
        ).collect::<HashMap<_,_>>();
        map.insert(None, self.result());
        map
    }
}

pub struct GaussianReduced<LS: LinearSpace>(Vec<HashMap<Option<LS::Variable>, LS::Field>>);

pub struct Extracted<LS: LinearSpace>(Option<HashMap<LS::Variable,LS::Field>>);

impl<LS: LinearSpace> GaussianReduced<LS> {
    pub fn extracted(&self) -> Extracted<LS> {
        let mut out: HashMap<<LS as LinearSpace>::Variable, <LS as LinearSpace>::Field> = HashMap::new();
        for row in self.0.iter().rev() {
            if let [(Some(var),coef)] = row.iter().filter(
                |(
                    col,
                    value
                )|
                ! value.is_zero() && col.as_ref().is_some_and(|x| ! out.contains_key(x))
            ).collect::<Vec<_>>().as_slice() {
                let rhs = row
                .iter().fold(LS::Field::zero(),|acc,(var, coef)|{
                    match var {
                        Some(var) => out.get(var).map_or(acc, |x| acc - *coef * *x),
                        None => acc + *coef,
                    }
                });
                out.insert(var.clone(),rhs/ **coef);
            }
            if row.iter().all(|(x,y)| x.is_some() == y.is_zero()) {
                return Extracted(None)
            }
        }
        Extracted(Some(out))
    }
}

impl<LS: LinearSpace> Extracted<LS> {
    pub fn get(&self, var: &LS::Variable) -> Option<&LS::Field> {
        match &self.0 {
            Some(x) => x.get(var),
            None => None
        }
    }

    pub fn is_consistent(&self) -> bool {
        self.0.is_some()
    }
}

pub trait System<LS: LinearSpace> {
    fn equations(&self) -> impl Iterator<Item = impl Equation<LS>>;

    fn gauss_jordan_reduction(&self) -> GaussianReduced<LS> {
        let maps = self
            .equations()
            .map(|x| x.to_hashmap())
            .collect::<Vec<_>>();
        let (mut pivoted,mut unpivoted) = LS::variables()
            .fold(
                (Vec::new(),maps),
                |(mut pivoted_maps, mut unpivoted_maps), variable| {
                    let pivot_column = &Some(variable);
                    let pivot_row_idx = unpivoted_maps
                        .iter()
                        .enumerate()
                        .filter_map(
                            |(idx,row)|{
                                if ! row[pivot_column].is_zero() {
                                    Some(idx)
                                } else {
                                    None
                                }
                            }
                        )
                        .next();
                    match pivot_row_idx {
                        None => (pivoted_maps,unpivoted_maps),
                        Some(pivot_row_idx) => {
                            let pivot_row = unpivoted_maps.remove(pivot_row_idx);
                            let pivot_value = pivot_row[pivot_column];
                            for row in unpivoted_maps.iter_mut().chain(pivoted_maps.iter_mut()) {
                                let row_value_at_pivot_column = row[pivot_column];
                                if ! row_value_at_pivot_column.is_zero() {
                                    let multiplier = row_value_at_pivot_column / pivot_value;
                                    *row = LS::variables()
                                        .map(|x|Some(x))
                                        .chain(once(None))
                                        .map(
                                            |x|{
                                                let value = row[&x] - multiplier * pivot_row[&x];
                                                (x, value)
                                            }
                                        )
                                        .collect()
                                }
                            }
                            pivoted_maps.push(pivot_row);
                            (pivoted_maps,unpivoted_maps)
                        }
                    }
                }
            );
        pivoted.append(&mut unpivoted);
        GaussianReduced(pivoted)
    }
}

impl<LS: LinearSpace, Equ: Equation<LS> + Clone> System<LS> for &[Equ] {
    fn equations(&self) -> impl Iterator<Item = impl Equation<LS>> {
        self.iter().cloned()
    }
}

impl<LS: LinearSpace> Equation<LS> for HashMap<Option<LS::Variable>, LS::Field>
{
    fn parameter(&self, v: &<LS as LinearSpace>::Variable) -> <LS as LinearSpace>::Field {
        self[&Some(v.clone())]
    }

    fn result(&self) -> <LS as LinearSpace>::Field {
        self[&None]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- exact field: rationals over i64 ----------

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Q {
        n: i64,
        d: i64,
    }

    fn gcd(a: i64, b: i64) -> i64 {
        if b == 0 { a.abs() } else { gcd(b, a % b) }
    }

    impl Q {
        fn new(n: i64, d: i64) -> Self {
            assert!(d != 0, "zero denominator");
            let g = gcd(n, d).max(1);
            let s = if d < 0 { -1 } else { 1 };
            Q { n: s * n / g, d: s * d / g }
        }
    }

    fn q(n: i64) -> Q {
        Q::new(n, 1)
    }

    impl Add for Q {
        type Output = Q;
        fn add(self, o: Q) -> Q {
            Q::new(self.n * o.d + o.n * self.d, self.d * o.d)
        }
    }
    impl Sub for Q {
        type Output = Q;
        fn sub(self, o: Q) -> Q {
            self + -o
        }
    }
    impl Mul for Q {
        type Output = Q;
        fn mul(self, o: Q) -> Q {
            Q::new(self.n * o.n, self.d * o.d)
        }
    }
    impl Div for Q {
        type Output = Q;
        fn div(self, o: Q) -> Q {
            Q::new(self.n * o.d, self.d * o.n)
        }
    }
    impl Neg for Q {
        type Output = Q;
        fn neg(self) -> Q {
            Q { n: -self.n, d: self.d }
        }
    }
    impl Zero for Q {
        fn zero() -> Self {
            q(0)
        }
        fn is_zero(&self) -> bool {
            self.n == 0
        }
    }

    // ---------- a three-variable space ----------

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum V {
        X,
        Y,
        Z,
    }

    struct Xyz;

    impl LinearSpace for Xyz {
        type Variable = V;
        type Field = Q;
        fn variables() -> impl Iterator<Item = V> {
            [V::X, V::Y, V::Z].into_iter()
        }
    }

    type Row = HashMap<Option<V>, Q>;

    /// Builds `sum(coef * var) = rhs`; variables not listed get coefficient 0.
    fn eq(terms: &[(V, i64)], rhs: i64) -> Row {
        let mut row: Row = Xyz::variables().map(|v| (Some(v), q(0))).collect();
        for &(v, c) in terms {
            row.insert(Some(v), q(c));
        }
        row.insert(None, q(rhs));
        row
    }

    /// Same variables as `Xyz`, but pivoted in the opposite order.
    struct Zyx;

    impl LinearSpace for Zyx {
        type Variable = V;
        type Field = Q;
        fn variables() -> impl Iterator<Item = V> {
            [V::Z, V::Y, V::X].into_iter()
        }
    }

    /// A space with no variables at all.
    struct Nothing;

    impl LinearSpace for Nothing {
        type Variable = V;
        type Field = Q;
        fn variables() -> impl Iterator<Item = V> {
            std::iter::empty()
        }
    }

    fn reduce_in<LS: LinearSpace<Variable = V, Field = Q>>(eqs: &[Row]) -> GaussianReduced<LS> {
        <&[Row] as System<LS>>::gauss_jordan_reduction(&eqs)
    }

    fn reduce(eqs: &[Row]) -> GaussianReduced<Xyz> {
        reduce_in::<Xyz>(eqs)
    }

    /// Checks reduced row echelon form, with pivots *not* required to be 1:
    /// rows without a pivot come last, pivot columns strictly increase in the
    /// space's variable order, and each pivot column is zero in every other row.
    fn assert_rref<LS: LinearSpace>(rows: &[HashMap<Option<LS::Variable>, LS::Field>]) {
        let vars: Vec<_> = LS::variables().collect();
        let pivots: Vec<Option<usize>> = rows
            .iter()
            .map(|row| vars.iter().position(|v| !row[&Some(v.clone())].is_zero()))
            .collect();
        let n_pivot_rows = pivots.iter().position(Option::is_none).unwrap_or(pivots.len());
        assert!(
            pivots[n_pivot_rows..].iter().all(Option::is_none),
            "a pivot row comes after a row with no pivot: {pivots:?}"
        );
        let pivots: Vec<usize> = pivots[..n_pivot_rows].iter().map(|p| p.unwrap()).collect();
        assert!(
            pivots.windows(2).all(|w| w[0] < w[1]),
            "pivot columns not strictly increasing: {pivots:?}"
        );
        for (i, &p) in pivots.iter().enumerate() {
            for (j, row) in rows.iter().enumerate() {
                if i != j {
                    assert!(
                        row[&Some(vars[p].clone())].is_zero(),
                        "pivot column {p} (pivot row {i}) not cleared in row {j}"
                    );
                }
            }
        }
    }

    fn solve(eqs: &[Row]) -> Extracted<Xyz> {
        reduce(eqs).extracted()
    }

    // ---------- Equation ----------

    #[derive(Clone)]
    struct Plane {
        a: i64,
        b: i64,
        c: i64,
        rhs: i64,
    }

    impl Equation<Xyz> for Plane {
        fn parameter(&self, v: &V) -> Q {
            q(match v {
                V::X => self.a,
                V::Y => self.b,
                V::Z => self.c,
            })
        }
        fn result(&self) -> Q {
            q(self.rhs)
        }
    }

    #[test]
    fn to_hashmap_has_every_variable_and_the_result() {
        let map = Plane { a: 1, b: 0, c: -3, rhs: 7 }.to_hashmap();
        assert_eq!(map.len(), 4);
        assert_eq!(map[&Some(V::X)], q(1));
        assert_eq!(map[&Some(V::Y)], q(0));
        assert_eq!(map[&Some(V::Z)], q(-3));
        assert_eq!(map[&None], q(7));
    }

    #[test]
    fn hashmap_equation_round_trips() {
        let row = eq(&[(V::X, 2), (V::Z, 5)], 4);
        assert_eq!(Equation::<Xyz>::parameter(&row, &V::X), q(2));
        assert_eq!(Equation::<Xyz>::parameter(&row, &V::Y), q(0));
        assert_eq!(Equation::<Xyz>::result(&row), q(4));
        assert_eq!(Equation::<Xyz>::to_hashmap(&row), row);
    }

    // ---------- gauss_jordan_reduction ----------

    #[test]
    fn reduction_produces_reduced_row_echelon_form() {
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 2), (V::Y, 3), (V::Z, 1)], 11),
            eq(&[(V::X, 1), (V::Y, -1), (V::Z, 2)], 5),
        ];
        let rows = reduce(&eqs).0;
        assert_eq!(rows.len(), 3);
        assert_rref::<Xyz>(&rows);
        // A unique solution means the matrix part is diagonal.
        for (i, v) in Xyz::variables().enumerate() {
            for (j, row) in rows.iter().enumerate() {
                assert_eq!(row[&Some(v)].is_zero(), i != j);
            }
        }
    }

    #[test]
    fn reduction_picks_a_later_row_when_first_has_zero_pivot() {
        let eqs = [
            eq(&[(V::Y, 1)], 2),
            eq(&[(V::X, 1), (V::Y, 1)], 5),
            eq(&[(V::Z, 1)], 3),
        ];
        let rows = reduce(&eqs).0;
        // The X-pivot row (second input) moves to the top, and the later Y
        // pivot clears its Y entry.
        assert_eq!(rows[0], eq(&[(V::X, 1)], 3));
        assert_eq!(rows[1], eq(&[(V::Y, 1)], 2));
        assert_eq!(rows[2], eq(&[(V::Z, 1)], 3));
    }

    #[test]
    fn reduction_eliminates_above_pivots_without_normalising_them() {
        // 2x + 4y = 10, 3y = 6: the Y pivot (3) clears 4y from the X row,
        // leaving 2x = 2. Pivots keep their scale rather than becoming 1.
        let eqs = [eq(&[(V::X, 2), (V::Y, 4)], 10), eq(&[(V::Y, 3)], 6)];
        let rows = reduce(&eqs).0;
        assert_eq!(rows[0], eq(&[(V::X, 2)], 2));
        assert_eq!(rows[1], eq(&[(V::Y, 3)], 6));
    }

    #[test]
    fn reduction_skips_a_variable_with_no_pivot() {
        // Y has no pivot (it's free). The Z pivot must still clear Z from the
        // X row, even though the Y column sits between them.
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 2), (V::Z, 1)], 9),
            eq(&[(V::Z, 3)], 15),
        ];
        let rows = reduce(&eqs).0;
        assert_rref::<Xyz>(&rows);
        assert_eq!(rows[0], eq(&[(V::X, 1), (V::Y, 2)], 4));
        assert_eq!(rows[1], eq(&[(V::Z, 3)], 15));
    }

    #[test]
    fn reduction_moves_a_leading_zero_equation_to_the_end() {
        let eqs = [eq(&[], 0), eq(&[(V::X, 1), (V::Z, 1)], 4), eq(&[(V::Z, 2)], 2)];
        let rows = reduce(&eqs).0;
        assert_rref::<Xyz>(&rows);
        assert_eq!(rows[0], eq(&[(V::X, 1)], 3));
        assert_eq!(rows[1], eq(&[(V::Z, 2)], 2));
        assert_eq!(rows[2], eq(&[], 0));
    }

    #[test]
    fn reduction_follows_the_spaces_variable_order() {
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 2), (V::Y, 3), (V::Z, 1)], 11),
        ];
        let rows = reduce_in::<Zyx>(&eqs).0;
        assert_rref::<Zyx>(&rows);
        // Pivots are Z then Y, so X ends up as the free column.
        assert!(!rows[0][&Some(V::Z)].is_zero());
        assert!(!rows[1][&Some(V::Y)].is_zero());
        assert!(!rows[0][&Some(V::X)].is_zero());
        assert!(!rows[1][&Some(V::X)].is_zero());
    }

    #[test]
    fn reduction_in_a_space_without_variables_keeps_only_results() {
        let eqs = [eq(&[(V::X, 1)], 1), eq(&[(V::Y, 1)], 2)];
        let rows = reduce_in::<Nothing>(&eqs).0;
        assert_eq!(rows.len(), 2);
        // `to_hashmap` only keeps the space's variables, so just the RHS is left.
        assert_eq!(rows[0], HashMap::from([(None, q(1))]));
        assert_eq!(rows[1], HashMap::from([(None, q(2))]));
    }

    #[test]
    fn reduction_keeps_redundant_rows_as_zero_rows_at_the_end() {
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1)], 3),
            eq(&[(V::X, 2), (V::Y, 2)], 6),
            eq(&[(V::X, 1), (V::Y, -1)], 1),
            eq(&[(V::Z, 1)], 0),
        ];
        let rows = reduce(&eqs).0;
        assert_eq!(rows.len(), 4);
        let last = rows.last().unwrap();
        assert!(last.values().all(Zero::is_zero));
    }

    #[test]
    fn reduction_of_empty_system_is_empty() {
        assert!(reduce(&[]).0.is_empty());
    }

    // ---------- extracted ----------

    #[test]
    fn solves_a_unique_3x3_system() {
        // x = 1, y = 2, z = 3
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 2), (V::Y, 3), (V::Z, 1)], 11),
            eq(&[(V::X, 1), (V::Y, -1), (V::Z, 2)], 5),
        ];
        let sol = solve(&eqs);
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&V::X), Some(&q(1)));
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::Z), Some(&q(3)));
    }

    #[test]
    fn solves_a_system_with_fractional_solution() {
        // 2x = 1, 3y = 1, x + y + 6z = 0  ->  x = 1/2, y = 1/3, z = -5/36
        let eqs = [
            eq(&[(V::X, 2)], 1),
            eq(&[(V::Y, 3)], 1),
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 6)], 0),
        ];
        let sol = solve(&eqs);
        assert_eq!(sol.get(&V::X), Some(&Q::new(1, 2)));
        assert_eq!(sol.get(&V::Y), Some(&Q::new(1, 3)));
        assert_eq!(sol.get(&V::Z), Some(&Q::new(-5, 36)));
    }

    #[test]
    fn solves_through_a_row_swap() {
        let eqs = [
            eq(&[(V::Y, 1), (V::Z, 1)], 5),
            eq(&[(V::X, 1), (V::Y, 1)], 3),
            eq(&[(V::Z, 2)], 6),
        ];
        let sol = solve(&eqs);
        assert_eq!(sol.get(&V::Z), Some(&q(3)));
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::X), Some(&q(1)));
    }

    #[test]
    fn solves_with_redundant_equations() {
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1)], 3),
            eq(&[(V::X, 2), (V::Y, 2)], 6),
            eq(&[(V::X, 1), (V::Y, -1)], 1),
            eq(&[(V::Z, 1)], 0),
        ];
        let sol = solve(&eqs);
        // The redundant equation reduces to `0 = 0`, which is not a contradiction.
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&V::X), Some(&q(2)));
        assert_eq!(sol.get(&V::Y), Some(&q(1)));
        assert_eq!(sol.get(&V::Z), Some(&q(0)));
    }

    #[test]
    fn underdetermined_system_extracts_only_determined_variables() {
        // z = 2 is fixed; x + y = 3 leaves x and y free.
        let eqs = [eq(&[(V::X, 1), (V::Y, 1)], 3), eq(&[(V::Z, 1)], 2)];
        let sol = solve(&eqs);
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&V::Z), Some(&q(2)));
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Y), None);
    }

    #[test]
    fn empty_system_extracts_nothing() {
        let sol = solve(&[]);
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Y), None);
        assert_eq!(sol.get(&V::Z), None);
    }

    #[test]
    fn works_with_a_custom_equation_type() {
        // x = 1, y = 2, z = 3
        let planes = [
            Plane { a: 1, b: 1, c: 1, rhs: 6 },
            Plane { a: 0, b: 1, c: -1, rhs: -1 },
            Plane { a: 1, b: 0, c: 1, rhs: 4 },
        ];
        let sol = <&[Plane] as System<Xyz>>::gauss_jordan_reduction(&planes.as_slice()).extracted();
        assert_eq!(sol.get(&V::X), Some(&q(1)));
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::Z), Some(&q(3)));
    }

    // ---------- cases that need the Jordan (upward) step ----------

    #[test]
    fn determined_variable_alongside_free_ones_is_extracted() {
        // y + z = 3 subtracted from x + y + z = 6 pins x = 3,
        // while y and z stay free.
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::Y, 1), (V::Z, 1)], 3),
        ];
        let sol = solve(&eqs);
        assert_eq!(sol.get(&V::X), Some(&q(3)));
        assert_eq!(sol.get(&V::Y), None);
        assert_eq!(sol.get(&V::Z), None);
    }

    #[test]
    fn determined_variable_after_a_free_one_is_extracted() {
        // x + 2y = 4 leaves x, y free, but z = 5 is fixed and must not be
        // blocked by the free Y column sitting between the pivots.
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 2), (V::Z, 1)], 9),
            eq(&[(V::Z, 3)], 15),
        ];
        let sol = solve(&eqs);
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Y), None);
        assert_eq!(sol.get(&V::Z), Some(&q(5)));
    }

    #[test]
    fn variable_absent_from_every_equation_is_not_extracted() {
        // X never appears: y = 3, z = 2.
        let eqs = [eq(&[(V::Y, 1), (V::Z, 1)], 5), eq(&[(V::Y, 1), (V::Z, -1)], 1)];
        let rows = reduce(&eqs).0;
        assert_rref::<Xyz>(&rows);
        let sol = reduce(&eqs).extracted();
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Y), Some(&q(3)));
        assert_eq!(sol.get(&V::Z), Some(&q(2)));
    }

    #[test]
    fn solves_an_ill_conditioned_hilbert_system_exactly() {
        // Rows of the 3x3 Hilbert matrix, scaled to integers; x = 1, y = -2, z = 3.
        let eqs = [
            eq(&[(V::X, 6), (V::Y, 3), (V::Z, 2)], 6),
            eq(&[(V::X, 6), (V::Y, 4), (V::Z, 3)], 7),
            eq(&[(V::X, 20), (V::Y, 15), (V::Z, 12)], 26),
        ];
        assert_rref::<Xyz>(&reduce(&eqs).0);
        let sol = solve(&eqs);
        assert_eq!(sol.get(&V::X), Some(&q(1)));
        assert_eq!(sol.get(&V::Y), Some(&q(-2)));
        assert_eq!(sol.get(&V::Z), Some(&q(3)));
    }

    #[test]
    fn solution_does_not_depend_on_equation_order() {
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 2), (V::Y, 3), (V::Z, 1)], 11),
            eq(&[(V::X, 1), (V::Y, -1), (V::Z, 2)], 5),
        ];
        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            let shuffled = perm.map(|i| eqs[i].clone());
            assert_rref::<Xyz>(&reduce(&shuffled).0);
            let sol = solve(&shuffled);
            assert_eq!(sol.get(&V::X), Some(&q(1)), "order {perm:?}");
            assert_eq!(sol.get(&V::Y), Some(&q(2)), "order {perm:?}");
            assert_eq!(sol.get(&V::Z), Some(&q(3)), "order {perm:?}");
        }
    }

    #[test]
    fn solution_does_not_depend_on_variable_order() {
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 2), (V::Y, 3), (V::Z, 1)], 11),
            eq(&[(V::X, 1), (V::Y, -1), (V::Z, 2)], 5),
        ];
        let sol = reduce_in::<Zyx>(&eqs).extracted();
        assert_eq!(sol.get(&V::X), Some(&q(1)));
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::Z), Some(&q(3)));
    }

    #[test]
    fn free_variables_stay_unsolved_in_either_variable_order() {
        // Two equations in three unknowns. The pivot columns differ with the
        // variable order, but the same variable (y) is fixed in both.
        let eqs = [eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6), eq(&[(V::X, 1), (V::Z, 1)], 4)];
        // Xyz: pivots X, Y -> y = 2 fixed, x and z free (x + z = 4).
        let sol = reduce_in::<Xyz>(&eqs).extracted();
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Z), None);
        // Zyx: pivots Z, Y -> the same y = 2, with x and z still free.
        let sol = reduce_in::<Zyx>(&eqs).extracted();
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Z), None);
    }

    #[test]
    fn overdetermined_consistent_system_leaves_zero_rows() {
        // Five consistent equations, three unknowns: x = 1, y = 2, z = 3.
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 1), (V::Y, -1)], -1),
            eq(&[(V::X, 3), (V::Y, 3), (V::Z, 3)], 18),
            eq(&[(V::Y, 2), (V::Z, -1)], 1),
            eq(&[(V::X, 1), (V::Z, 1)], 4),
        ];
        let rows = reduce(&eqs).0;
        assert_rref::<Xyz>(&rows);
        assert!(rows[3..].iter().all(|r| r.values().all(Zero::is_zero)));
        let sol = reduce(&eqs).extracted();
        assert_eq!(sol.get(&V::X), Some(&q(1)));
        assert_eq!(sol.get(&V::Y), Some(&q(2)));
        assert_eq!(sol.get(&V::Z), Some(&q(3)));
    }

    #[test]
    fn identical_equations_collapse_to_one_pivot_row() {
        let eqs: [Row; 3] = std::array::from_fn(|_| eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 1));
        let rows = reduce(&eqs).0;
        assert_rref::<Xyz>(&rows);
        assert!(rows[1..].iter().all(|r| r.values().all(Zero::is_zero)));
        let sol = reduce(&eqs).extracted();
        assert_eq!(sol.get(&V::X), None);
        assert_eq!(sol.get(&V::Y), None);
        assert_eq!(sol.get(&V::Z), None);
    }

    // ---------- contradictions ----------

    /// Checks the system is reported inconsistent and that no variable,
    /// not even one fixed by a pivot row, is handed out.
    fn assert_inconsistent<LS: LinearSpace<Variable = V, Field = Q>>(eqs: &[Row]) {
        let sol = reduce_in::<LS>(eqs).extracted();
        assert!(!sol.is_consistent());
        for v in [V::X, V::Y, V::Z] {
            assert_eq!(sol.get(&v), None, "{v:?} extracted from an inconsistent system");
        }
    }

    #[test]
    fn contradiction_between_fixed_variables_is_detected() {
        // x = 1, y = 2, x + y = 4 reduces to a `0 = 1` row. The pivot rows on
        // their own would give x and y, but none of it may be returned.
        let eqs = [eq(&[(V::X, 1)], 1), eq(&[(V::Y, 1)], 2), eq(&[(V::X, 1), (V::Y, 1)], 4)];
        let rows = reduce(&eqs).0;
        assert_rref::<Xyz>(&rows);
        assert_eq!(rows[2], eq(&[], 1));
        assert_inconsistent::<Xyz>(&eqs);
    }

    #[test]
    fn single_zero_equals_nonzero_equation_is_inconsistent() {
        assert_inconsistent::<Xyz>(&[eq(&[], 5)]);
    }

    #[test]
    fn single_zero_equals_zero_equation_is_consistent() {
        let sol = solve(&[eq(&[], 0)]);
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&V::X), None);
    }

    #[test]
    fn parallel_planes_are_inconsistent() {
        // Same left-hand side, different right-hand sides, every variable free.
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 1),
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 2),
        ];
        assert_inconsistent::<Xyz>(&eqs);
    }

    #[test]
    fn scaled_equation_with_wrong_result_is_inconsistent() {
        // 2x + 2y = 7 is not twice x + y = 3.
        let eqs = [eq(&[(V::X, 1), (V::Y, 1)], 3), eq(&[(V::X, 2), (V::Y, 2)], 7)];
        assert_inconsistent::<Xyz>(&eqs);
    }

    #[test]
    fn contradiction_in_a_later_input_row_is_detected() {
        // A full-rank 3x3 system with x = 1, y = 2, z = 3, plus a fourth
        // equation that disagrees: the first three are solvable, the
        // contradiction only appears once everything is eliminated.
        let eqs = [
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, 1)], 6),
            eq(&[(V::X, 2), (V::Y, 3), (V::Z, 1)], 11),
            eq(&[(V::X, 1), (V::Y, -1), (V::Z, 2)], 5),
            eq(&[(V::X, 1), (V::Y, 1), (V::Z, -1)], 1),
        ];
        assert_inconsistent::<Xyz>(&eqs);
    }

    #[test]
    fn contradiction_with_fractional_residue_is_detected() {
        // Hilbert rows (x = 1, y = -2, z = 3) plus a fourth equation that is
        // off by one: 3x + 3y + 3z = 7 (should be 6). The residue only shows
        // up after elimination with fractional multipliers.
        let eqs = [
            eq(&[(V::X, 6), (V::Y, 3), (V::Z, 2)], 6),
            eq(&[(V::X, 6), (V::Y, 4), (V::Z, 3)], 7),
            eq(&[(V::X, 20), (V::Y, 15), (V::Z, 12)], 26),
            eq(&[(V::X, 3), (V::Y, 3), (V::Z, 3)], 7),
        ];
        assert_inconsistent::<Xyz>(&eqs);
    }

    #[test]
    fn contradiction_is_detected_in_either_variable_order() {
        let eqs = [eq(&[(V::X, 1)], 1), eq(&[(V::Y, 1)], 2), eq(&[(V::X, 1), (V::Y, 1)], 4)];
        assert_inconsistent::<Xyz>(&eqs);
        assert_inconsistent::<Zyx>(&eqs);
    }

    #[test]
    fn contradiction_is_detected_in_any_equation_order() {
        let eqs = [eq(&[(V::X, 1)], 1), eq(&[(V::Y, 1)], 2), eq(&[(V::X, 1), (V::Y, 1)], 4)];
        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            assert_inconsistent::<Xyz>(&perm.map(|i| eqs[i].clone()));
        }
    }

    #[test]
    fn contradiction_among_several_zero_rows_is_detected() {
        // Two redundant `0 = 0` rows and one `0 = 1` row, in that order after
        // reduction; the bad row is not the last one.
        let eqs = [
            eq(&[(V::X, 1)], 1),
            eq(&[(V::X, 2)], 3),
            eq(&[(V::X, 3)], 3),
            eq(&[(V::X, 4)], 4),
        ];
        let rows = reduce(&eqs).0;
        assert_eq!(rows[1], eq(&[], 1));
        assert_eq!(rows[2], eq(&[], 0));
        assert_eq!(rows[3], eq(&[], 0));
        assert_inconsistent::<Xyz>(&eqs);
    }

    #[test]
    fn nonzero_result_in_a_space_without_variables_is_inconsistent() {
        // With no variables every equation reads `0 = result`.
        assert_inconsistent::<Nothing>(&[eq(&[(V::X, 1)], 1)]);
    }

    #[test]
    fn zero_result_in_a_space_without_variables_is_consistent() {
        let sol = reduce_in::<Nothing>(&[eq(&[(V::X, 1)], 0), eq(&[], 0)]).extracted();
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&V::X), None);
    }
}
