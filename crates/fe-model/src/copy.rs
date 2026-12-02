//! Copy rows (the Copier lives in the fe-copy crate, shared with the Inkling-Small server; re-exported here unchanged)
//! and `graft`, which puts a proposal onto this scheduler's verify tree.
pub use fe_copy::*;

/// Grafts `copy` (the tokens after the segment's root) onto a verify tree of `toks` (row 0 = the root) with row
/// parents `par` (-1 = the root): follows the copy down the rows that already hold it, then appends up to `room` of
/// the rest as a chain from the deepest of them. Returns (rows followed, rows added).
pub fn graft(toks: &mut Vec<u32>, par: &mut Vec<i32>, copy: &[u32], room: usize) -> (usize, usize) {
    let mut r = 0usize;
    let mut i = 0;
    while i < copy.len() {
        match (r + 1..toks.len()).find(|&c| par[c] == r as i32 && toks[c] == copy[i]) {
            Some(c) => {
                r = c;
                i += 1;
            }
            None => break,
        }
    }
    let add = (copy.len() - i).min(room);
    for &t in &copy[i..i + add] {
        par.push(r as i32);
        toks.push(t);
        r = toks.len() - 1;
    }
    (i, add)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_what_followed_the_latest_longest_match() {
        let mut c = Copier::new(4, 8);
        // ... 1 2 3 4 5 [9] ... 7 2 3 4 5 [6] ... 1 2 3 4 5 -> 9 follows the longer match (1 2 3 4 5)
        c.sync(&[1, 2, 3, 4, 5, 9, 8, 7, 2, 3, 4, 5, 6, 0], &[1, 2, 3, 4, 5]);
        assert_eq!(c.propose(3), (vec![9, 8, 7], 5));
        // shorter than MIN_MATCH: nothing
        let mut c = Copier::new(4, 8);
        c.sync(&[2, 3, 4, 9, 0], &[7, 2, 3, 4]);
        assert_eq!(c.propose(3).0, Vec::<u32>::new());
    }

    #[test]
    fn a_loop_continues_past_the_history_end() {
        let mut c = Copier::new(4, 8);
        c.sync(&[0], &[5, 6, 7, 8, 5, 6, 7, 8, 5, 6]);
        assert_eq!(c.propose(7).0, vec![7, 8, 5, 6, 7, 8, 5]);
    }

    #[test]
    fn reply_tokens_are_indexed_as_they_arrive() {
        let mut c = Copier::new(4, 8);
        c.sync(&[1, 2, 3, 4, 5, 6], &[]);
        assert!(c.propose(2).0.is_empty());
        c.sync(&[1, 2, 3, 4, 5, 6], &[1, 2, 3, 4, 5]);
        assert_eq!(c.propose(2).0, vec![6, 1]);
    }

    #[test]
    fn extra_adapts_and_misses_silence() {
        let mut c = Copier::new(4, 16);
        c.observe(4, 4);
        assert_eq!(c.extra, 8);
        c.observe(8, 8);
        c.observe(16, 16);
        assert_eq!(c.extra, 16);
        c.observe(16, 3);
        assert_eq!(c.extra, 8);
        for _ in 0..MISSES {
            c.observe(8, 0);
        }
        assert_eq!(c.extra, 4);
        c.sync(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5], &[]);
        for _ in 0..SILENCE {
            assert!(c.propose(2).0.is_empty());
        }
        assert_eq!(c.propose(2).0, vec![6, 1]);
    }

    #[test]
    fn graft_follows_the_tree_then_chains() {
        // root 10; nodes 11 (row 1, parent 0), 12 (row 2, parent 1), 13 (row 3, parent 0)
        let mut toks = vec![10, 11, 12, 13];
        let mut par = vec![-1, 0, 1, 0];
        assert_eq!(graft(&mut toks, &mut par, &[11, 12, 14, 15, 16], 2), (2, 2));
        assert_eq!(toks, vec![10, 11, 12, 13, 14, 15]);
        assert_eq!(par, vec![-1, 0, 1, 0, 2, 4]);
        // a copy the tree does not start with branches from the root
        let mut toks = vec![10, 11];
        let mut par = vec![-1, 0];
        assert_eq!(graft(&mut toks, &mut par, &[20, 21], 8), (0, 2));
        assert_eq!(par, vec![-1, 0, 0, 2]);
    }
}
