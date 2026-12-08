//! [`Zero`] implementations for standard library types that can serve as a
//! [`LinearSpace::Field`](crate::LinearSpace::Field).
//!
//! Only the floating-point types are covered. Signed integers satisfy the
//! trait bounds, but their division truncates, so elimination with them
//! gives wrong answers; use a rational or finite-field type instead.
//!
//! Floating-point `is_zero` is an exact `== 0.0` test. Rounding during
//! elimination can leave tiny non-zero values where an exact field would give
//! zero, which can pick a noise value as a pivot or flag a consistent system
//! as contradictory. This is fine for well-conditioned systems with small
//! integer or dyadic coefficients; for anything else, wrap the float in a
//! type whose `is_zero` uses a tolerance suited to your data.

use crate::Zero;

macro_rules! float_zero {
    ($($t:ty),*) => {$(
        impl Zero for $t {
            fn zero() -> Self {
                0.0
            }

            fn is_zero(&self) -> bool {
                *self == 0.0
            }
        }
    )*};
}

float_zero!(f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_is_zero() {
        assert!(f32::zero().is_zero());
        assert!(f64::zero().is_zero());
    }

    #[test]
    fn negative_zero_is_zero() {
        assert!((-0.0f32).is_zero());
        assert!((-0.0f64).is_zero());
    }

    #[test]
    fn non_zero_values_are_not_zero() {
        for x in [1.0, -1.0, f64::MIN_POSITIVE, f64::EPSILON, f64::INFINITY, f64::NAN] {
            assert!(!x.is_zero(), "{x} reported as zero");
        }
        assert!(!f32::MIN_POSITIVE.is_zero());
    }

    #[test]
    fn f64_works_as_a_field() {
        use crate::{Equation, LinearSpace, System};

        struct Xy;
        impl LinearSpace for Xy {
            type Variable = char;
            type Field = f64;
            fn variables() -> impl Iterator<Item = char> {
                ['x', 'y'].into_iter()
            }
        }

        #[derive(Clone)]
        struct Eq2(f64, f64, f64);
        impl Equation<Xy> for Eq2 {
            fn parameter(&self, v: &char) -> f64 {
                if *v == 'x' { self.0 } else { self.1 }
            }
            fn result(&self) -> f64 {
                self.2
            }
        }

        // 2x + y = 5, x - y = 1  ->  x = 2, y = 1
        let eqs = [Eq2(2.0, 1.0, 5.0), Eq2(1.0, -1.0, 1.0)];
        let sol = <&[Eq2] as System<Xy>>::gauss_jordan_reduction(&eqs.as_slice()).extracted();
        assert!(sol.is_consistent());
        assert_eq!(sol.get(&'x'), Some(&2.0));
        assert_eq!(sol.get(&'y'), Some(&1.0));
    }
}
