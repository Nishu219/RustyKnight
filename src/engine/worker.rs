use chess::{BitBoard, Board, BoardBuilder, CastleRights, ChessMove, Color, Piece, Square, ALL_PIECES, ALL_SQUARES};
use crate::engine::evaluation::PawnHashTable;
use crate::engine::move_ordering::{ContinuationHistoryTable, ScoredMove};
use std::convert::TryInto;
use std::sync::OnceLock;

const CUCKOO_SIZE: usize = 8192;

#[inline(always)]
const fn h1(key: u64) -> usize {
    (key & 0x1fff) as usize
}

#[inline(always)]
const fn h2(key: u64) -> usize {
    ((key >> 16) & 0x1fff) as usize
}

struct CuckooTable {
    keys: Box<[u64; CUCKOO_SIZE]>,
    moves: Box<[u16; CUCKOO_SIZE]>,
}

static CUCKOO: OnceLock<CuckooTable> = OnceLock::new();

#[inline(always)]
fn encode_cuckoo_move(s1: Square, s2: Square, piece: Piece, color: Color) -> u16 {
    (s1.to_index() as u16)
        | ((s2.to_index() as u16) << 6)
        | ((piece.to_index() as u16) << 12)
        | ((color.to_index() as u16) << 15)
}

fn recover_chess_zobrist_keys() -> (u64, [[[u64; 64]; 6]; 2]) {
    let default_board = Board::default();
    let side_key = default_board.get_hash()
        ^ default_board.null_move().expect("startpos is not in check").get_hash();

    let mut piece_keys = [[[0u64; 64]; 6]; 2];
    let build_hash = |pieces: &[(Square, Piece, Color)], stm: Color| -> u64 {
        let board: Board = BoardBuilder::setup(
            pieces,
            stm,
            CastleRights::NoRights,
            CastleRights::NoRights,
            None,
        )
        .try_into()
        .expect("valid helper board");
        board.get_hash()
    };

    for color in [Color::White, Color::Black] {
        let stm = !color;
        let base1 = build_hash(
            &[(Square::A1, Piece::King, Color::White), (Square::H8, Piece::King, Color::Black)],
            stm,
        );
        let base2 = build_hash(
            &[(Square::B2, Piece::King, Color::White), (Square::G7, Piece::King, Color::Black)],
            stm,
        );
        for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
            for sq in ALL_SQUARES {
                let (wk, bk, base) = if sq != Square::A1 && sq != Square::H8 {
                    (Square::A1, Square::H8, base1)
                } else {
                    (Square::B2, Square::G7, base2)
                };
                let h = build_hash(
                    &[
                        (wk, Piece::King, Color::White),
                        (bk, Piece::King, Color::Black),
                        (sq, piece, color),
                    ],
                    stm,
                );
                piece_keys[color.to_index()][piece.to_index()][sq.to_index()] = h ^ base;
            }
        }
    }

    // King keys up to a fixed per-color offset (cancels in psq[s1] ^ psq[s2]).
    for color in [Color::White, Color::Black] {
        let king_pair = |mine: Square, opp: Square| -> u64 {
            if color == Color::White {
                build_hash(&[(mine, Piece::King, Color::White), (opp, Piece::King, Color::Black)], Color::White)
            } else {
                build_hash(&[(opp, Piece::King, Color::White), (mine, Piece::King, Color::Black)], Color::White)
            }
        };
        let (ref_mine, ref_opp, alt_opp) = if color == Color::White {
            (Square::A1, Square::H8, Square::A8)
        } else {
            (Square::H8, Square::A1, Square::A8)
        };
        let ref_base = king_pair(ref_mine, ref_opp);
        let bridge_delta = king_pair(Square::H1, ref_opp) ^ ref_base;
        let alt_base = king_pair(Square::H1, alt_opp);
        let opp_zone = chess::get_king_moves(ref_opp) | BitBoard::from_square(ref_opp);
        for sq in ALL_SQUARES {
            let delta = if (opp_zone & BitBoard::from_square(sq)) == BitBoard(0) {
                king_pair(sq, ref_opp) ^ ref_base
            } else {
                (king_pair(sq, alt_opp) ^ alt_base) ^ bridge_delta
            };
            piece_keys[color.to_index()][Piece::King.to_index()][sq.to_index()] = delta;
        }
    }

    (side_key, piece_keys)
}

fn build_cuckoo_table() -> CuckooTable {
    let (side_key, piece_keys) = recover_chess_zobrist_keys();
    let mut keys: Box<[u64; CUCKOO_SIZE]> = vec![0u64; CUCKOO_SIZE].try_into().unwrap();
    let mut moves: Box<[u16; CUCKOO_SIZE]> = vec![0u16; CUCKOO_SIZE].try_into().unwrap();

    for color in [Color::White, Color::Black] {
        let c = color.to_index();
        for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King] {
            let p = piece.to_index();
            for s1 in ALL_SQUARES {
                let attacks = match piece {
                    Piece::Knight => chess::get_knight_moves(s1),
                    Piece::Bishop => chess::get_bishop_rays(s1),
                    Piece::Rook => chess::get_rook_rays(s1),
                    Piece::Queen => chess::get_bishop_rays(s1) | chess::get_rook_rays(s1),
                    Piece::King => chess::get_king_moves(s1),
                    Piece::Pawn => unreachable!(),
                };
                for s2 in attacks {
                    if s1.to_index() < s2.to_index() {
                        let mut key = piece_keys[c][p][s1.to_index()]
                            ^ piece_keys[c][p][s2.to_index()]
                            ^ side_key;
                        let mut mv = encode_cuckoo_move(s1, s2, piece, color);
                        let mut slot = h1(key);
                        loop {
                            std::mem::swap(&mut keys[slot], &mut key);
                            std::mem::swap(&mut moves[slot], &mut mv);
                            if mv == 0 {
                                break;
                            }
                            slot = if slot == h1(key) { h2(key) } else { h1(key) };
                        }
                    }
                }
            }
        }
    }

    CuckooTable { keys, moves }
}

/// Initializes the global cuckoo table for upcoming repetition detection.
pub fn init_cuckoo() {
    let _ = CUCKOO.get_or_init(build_cuckoo_table);
}

#[inline(always)]
fn cuckoo_table() -> &'static CuckooTable {
    CUCKOO.get_or_init(build_cuckoo_table)
}

#[derive(Default, Clone)]
pub struct SearchStats {
    pub nodes: usize,
    pub qnodes: usize,
    pub tt_hits: usize,
    pub seldepth: usize,
}

pub struct Worker {
    pub history: [[i32; 64]; 64],
    pub capture_history: [[[i32; 64]; 6]; 6],
    pub counter_moves: [[Option<ChessMove>; 64]; 6],
    pub cmh_table: Box<ContinuationHistoryTable>,
    pub fmh_table: Box<ContinuationHistoryTable>,
    pub killers: [[Option<ChessMove>; 2]; 64],
    pub repetition_table: Vec<u64>,
    pub stats: SearchStats,
    pub pawn_table: PawnHashTable,
}

impl Worker {
    pub fn new(pawn_hash_mb: usize) -> Self {
        Self {
            history: [[0; 64]; 64],
            capture_history: [[[0; 64]; 6]; 6],
            counter_moves: [[None; 64]; 6],
            cmh_table: Box::new([[[[0; 64]; 6]; 64]; 6]),
            fmh_table: Box::new([[[[0; 64]; 6]; 64]; 6]),
            killers: [[None; 2]; 64],
            repetition_table: Vec::with_capacity(1024),
            stats: SearchStats::default(),
            pawn_table: PawnHashTable::new(pawn_hash_mb),
        }
    }

    pub fn clear_for_game(&mut self) {
        self.stats = SearchStats::default();
        self.killers = [[None; 2]; 64];
        self.history = [[0; 64]; 64];
        self.capture_history = [[[0; 64]; 6]; 6];
        self.counter_moves = [[None; 64]; 6];
        *self.cmh_table = [[[[0; 64]; 6]; 64]; 6];
        *self.fmh_table = [[[[0; 64]; 6]; 64]; 6];
        self.pawn_table.clear();
        self.repetition_table.clear();
    }

    pub fn clear_for_search(&mut self) {
        self.stats = SearchStats::default();
        self.killers = [[None; 2]; 64];
        self.repetition_table.clear();
    }

    #[inline(always)]
    pub fn push_repetition(&mut self, hash: u64) {
        self.repetition_table.push(hash);
    }

    #[inline(always)]
    pub fn pop_repetition(&mut self) {
        self.repetition_table.pop();
    }

    #[inline(always)]
    pub fn is_repetition(
        &self,
        position_hash: u64,
        ply: usize,
        halfmove_clock: u16,
        plies_from_null: u16,
    ) -> bool {
        let len = self.repetition_table.len();
        let end = (halfmove_clock.min(plies_from_null) as usize).min(len.saturating_sub(1));
        if end < 4 {
            return false;
        }

        let mut count = 0;
        let mut d = 4;
        while d <= end {
            if self.repetition_table[len - 1 - d] == position_hash {
                if d < ply {
                    return true;
                }
                count += 1;
                if count >= 2 {
                    return true;
                }
            }
            d += 2;
        }
        false
    }

    /// Checks whether a single reversible non-pawn move from `board` immediately repeats an ancestor.
    #[inline]
    pub fn has_upcoming_repetition(
        &self,
        board: &Board,
        position_hash: u64,
        ply: usize,
        halfmove_clock: u16,
        plies_from_null: u16,
    ) -> bool {
        let len = self.repetition_table.len();
        let end = (halfmove_clock.min(plies_from_null) as usize).min(len.saturating_sub(1));
        if end < 3 {
            return false;
        }

        let table = cuckoo_table();
        let occupied = *board.combined();
        let stm = board.side_to_move();
        let stm_idx = stm.to_index();
        let our_pieces = *board.color_combined(stm);

        let mut d = 3;
        while d <= end {
            let stp_key = self.repetition_table[len - 1 - d];
            let move_key = position_hash ^ stp_key;

            let mut slot = h1(move_key);
            if table.keys[slot] != move_key {
                slot = h2(move_key);
            }

            if table.keys[slot] == move_key {
                let entry = table.moves[slot];
                if (entry >> 15) as usize == stm_idx {
                    let s1 = unsafe { Square::new((entry & 0x3f) as u8) };
                    let s2 = unsafe { Square::new(((entry >> 6) & 0x3f) as u8) };
                    let pair_bb = BitBoard::from_square(s1) | BitBoard::from_square(s2);
                    let piece = ALL_PIECES[((entry >> 12) & 0x7) as usize];

                    if (occupied & pair_bb).popcnt() == 1
                        && (our_pieces & *board.pieces(piece) & pair_bb) != BitBoard(0)
                        && (occupied & chess::between(s1, s2)) == BitBoard(0)
                    {
                        if d < ply {
                            return true;
                        }
                        let mut d2 = d + 4;
                        while d2 <= end {
                            if self.repetition_table[len - 1 - d2] == stp_key {
                                return true;
                            }
                            d2 += 2;
                        }
                    }
                }
            }

            d += 2;
        }

        false
    }

    #[inline(always)]
    pub fn update_killer(&mut self, ply: usize, mv: ChessMove) {
        if ply < 64 {
            if self.killers[ply][0] != Some(mv) {
                self.killers[ply][1] = self.killers[ply][0];
                self.killers[ply][0] = Some(mv);
            }
        }
    }

    #[inline(always)]
    pub fn update_history(&mut self, mv: ChessMove, bonus: i32) {
        let from = mv.get_source().to_index();
        let to = mv.get_dest().to_index();
        let current = self.history[from][to];
        self.history[from][to] = current + bonus - (current * bonus.abs()) / 10000;
    }

    #[inline(always)]
    pub fn penalize_history(&mut self, mv: ChessMove, penalty: i32) {
        let from = mv.get_source().to_index();
        let to = mv.get_dest().to_index();
        let current = self.history[from][to];
        self.history[from][to] = current + penalty - (current * penalty.abs()) / 10000;
    }

    #[inline(always)]
    pub fn update_capture_history(&mut self, board: &Board, mv: ChessMove, bonus: i32) {
        if let (Some(vic), Some(att)) = (board.piece_on(mv.get_dest()), board.piece_on(mv.get_source())) {
            let att_idx = att.to_index();
            let vic_idx = vic.to_index();
            let dest_idx = mv.get_dest().to_index();
            let current = self.capture_history[att_idx][vic_idx][dest_idx];
            self.capture_history[att_idx][vic_idx][dest_idx] = current + bonus - (current * bonus.abs()) / 10000;
        }
    }

    #[inline(always)]
    pub fn update_capture_history_batch(
        &mut self,
        board: &Board,
        cutoff_mv: ChessMove,
        failed_moves: &[ScoredMove],
        bonus: i32,
    ) {
        self.update_capture_history(board, cutoff_mv, bonus);
        let penalty = -bonus;
        for prev_scored_mv in failed_moves {
            self.update_capture_history(board, prev_scored_mv.mv, penalty);
        }
    }

    #[inline(always)]
    pub fn update_counter_move(&mut self, board: &Board, previous_move: Option<ChessMove>, mv: ChessMove) {
        if let Some(prev) = previous_move {
            if let Some(p) = board.piece_on(prev.get_dest()) {
                self.counter_moves[p.to_index()][prev.get_dest().to_index()] = Some(mv);
            }
        }
    }

    #[inline(always)]
    pub fn update_conthist_batch(
        &mut self,
        is_cmh: bool,
        board: &Board,
        prev_mv: Option<ChessMove>,
        cutoff_mv: ChessMove,
        failed_quiets: &[ScoredMove],
        bonus: i32,
    ) {
        let table = if is_cmh { &mut self.cmh_table } else { &mut self.fmh_table };
        let prev = match prev_mv {
            Some(m) => m,
            None => return,
        };
        let prev_piece = match board.piece_on(prev.get_dest()) {
            Some(p) => p.to_index(),
            None => return,
        };
        let prev_to = prev.get_dest().to_index();

        if let Some(curr_piece) = board.piece_on(cutoff_mv.get_source()) {
            let curr_p = curr_piece.to_index();
            let curr_to = cutoff_mv.get_dest().to_index();
            let current = table[prev_piece][prev_to][curr_p][curr_to] as i32;
            let new_val = current + bonus - (current * bonus.abs()) / crate::engine::constants::CONTHIST_GRAVITY;
            table[prev_piece][prev_to][curr_p][curr_to] = new_val.clamp(-crate::engine::constants::CONTHIST_GRAVITY, crate::engine::constants::CONTHIST_GRAVITY) as i16;
        }

        let penalty = -bonus;
        for scored_mv in failed_quiets {
            let failed_mv = scored_mv.mv;
            if board.piece_on(failed_mv.get_dest()).is_none() && failed_mv.get_promotion().is_none() {
                if let Some(curr_piece) = board.piece_on(failed_mv.get_source()) {
                    let curr_p = curr_piece.to_index();
                    let curr_to = failed_mv.get_dest().to_index();
                    let current = table[prev_piece][prev_to][curr_p][curr_to] as i32;
                    let new_val = current + penalty - (current * penalty.abs()) / crate::engine::constants::CONTHIST_GRAVITY;
                    table[prev_piece][prev_to][curr_p][curr_to] = new_val.clamp(-crate::engine::constants::CONTHIST_GRAVITY, crate::engine::constants::CONTHIST_GRAVITY) as i16;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::search::iterative_deepening;
    use crate::engine::transposition_table::TranspositionTable;
    use std::str::FromStr;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn cuckoo_table_has_3668_exact_entries() {
        let table = cuckoo_table();
        let mut count = 0usize;
        for slot in 0..CUCKOO_SIZE {
            let entry = table.moves[slot];
            if entry == 0 {
                assert_eq!(table.keys[slot], 0);
                continue;
            }
            count += 1;
            let key = table.keys[slot];
            assert!(slot == h1(key) || slot == h2(key));

            let s1 = unsafe { Square::new((entry & 0x3f) as u8) };
            let s2 = unsafe { Square::new(((entry >> 6) & 0x3f) as u8) };
            let piece = ALL_PIECES[((entry >> 12) & 0x7) as usize];
            let color = if (entry >> 15) == 0 { Color::White } else { Color::Black };

            // Verify key matches actual board.make_move_new hash delta when unobstructed
            let (wk, bk) = if piece == Piece::King {
                let opp_k = if color == Color::White {
                    let opp = if (chess::get_king_moves(s1) | BitBoard::from_square(s1) | chess::get_king_moves(s2) | BitBoard::from_square(s2))
                        & BitBoard::from_square(Square::H8)
                        == BitBoard(0)
                    {
                        Square::H8
                    } else {
                        Square::A1
                    };
                    opp
                } else {
                    if (chess::get_king_moves(s1) | BitBoard::from_square(s1) | chess::get_king_moves(s2) | BitBoard::from_square(s2))
                        & BitBoard::from_square(Square::A1)
                        == BitBoard(0)
                    {
                        Square::A1
                    } else {
                        Square::H8
                    }
                };
                if color == Color::White { (s1, opp_k) } else { (opp_k, s1) }
            } else {
                // Find a non-overlapping, non-checking king placement
                let mut chosen = None;
                'outer: for wk in ALL_SQUARES {
                    if wk == s1 || wk == s2 {
                        continue;
                    }
                    for bk in ALL_SQUARES {
                        if bk == wk
                            || bk == s1
                            || bk == s2
                            || (chess::get_king_moves(wk) & BitBoard::from_square(bk)) != BitBoard(0)
                        {
                            continue;
                        }
                        if let Ok(b) = Board::try_from(BoardBuilder::setup(
                            &[(wk, Piece::King, Color::White), (bk, Piece::King, Color::Black), (s1, piece, color)],
                            color,
                            CastleRights::NoRights,
                            CastleRights::NoRights,
                            None,
                        )) {
                            if (chess::get_bishop_rays(s2) | chess::get_rook_rays(s2) | chess::get_knight_moves(s2))
                                & BitBoard::from_square(if color == Color::White { bk } else { wk })
                                == BitBoard(0)
                                || b.make_move_new(ChessMove::new(s1, s2, None)).is_sane()
                            {
                                chosen = Some((wk, bk));
                                break 'outer;
                            }
                        }
                    }
                }
                chosen.unwrap()
            };

            let pieces = if piece == Piece::King {
                vec![(wk, Piece::King, Color::White), (bk, Piece::King, Color::Black)]
            } else {
                vec![(wk, Piece::King, Color::White), (bk, Piece::King, Color::Black), (s1, piece, color)]
            };
            if let Ok(b1) = Board::try_from(BoardBuilder::setup(
                &pieces,
                color,
                CastleRights::NoRights,
                CastleRights::NoRights,
                None,
            )) {
                let b2 = b1.make_move_new(ChessMove::new(s1, s2, None));
                if b2.is_sane() {
                    assert_eq!(b1.get_hash() ^ b2.get_hash(), key);
                }
            }
        }
        assert_eq!(count, 3668);
    }

    #[test]
    fn repetition_bounds_parity_and_fold_distinction() {
        let mut worker = Worker::new(1);
        let h0 = 0x1000u64;
        let h1 = 0x2000u64;
        let h2 = 0x3000u64;
        let h3 = 0x4000u64;
        let h_root = 0x5000u64;

        // Pre-root history: [h0, h1, h2, h3, h_root]
        worker.push_repetition(h0);
        worker.push_repetition(h1);
        worker.push_repetition(h2);
        worker.push_repetition(h3);
        worker.push_repetition(h_root);
        // Ply 1: repeats h1 (at distance d=4 >= ply=1) -> only 2-fold total, NOT a draw
        worker.push_repetition(h1);
        assert!(!worker.is_repetition(h1, 1, 10, u16::MAX));

        // Ply 2, 3, 4, 5: repeat h1 again inside tree (at d=4 < ply=5) -> 2-fold inside search, DRAW
        worker.push_repetition(0x6000);
        worker.push_repetition(0x7000);
        worker.push_repetition(0x8000);
        worker.push_repetition(h1); // ply = 5, matches ply=1 at d=4 < 5
        assert!(worker.is_repetition(h1, 5, 10, u16::MAX));
        // Bounded by halfmove_clock < 4 or plies_from_null < 4
        assert!(!worker.is_repetition(h1, 5, 3, u16::MAX));
        assert!(!worker.is_repetition(h1, 5, 10, 3));

        // Odd-ply parity ignored: h_odd at d=3 cannot match even-step scan
        worker.push_repetition(0x6000); // ply=6, 0x6000 was at ply=2 (d=4, matched) vs put unique at d=3
        let mut parity_worker = Worker::new(1);
        parity_worker.push_repetition(0xAAAA); // d=3 from end
        parity_worker.push_repetition(0xBBBB); // d=2
        parity_worker.push_repetition(0xCCCC); // d=1
        parity_worker.push_repetition(0xAAAA); // current (d=0)
        assert!(!parity_worker.is_repetition(0xAAAA, 4, 10, u16::MAX));

        // 3-fold involving pre-root history: [h0, h1, h2, h3, h0, h1, h2, h3, h_root, h1] -> d=4 (h1) and d=8 (h1)
        let mut three_fold = Worker::new(1);
        for &h in &[h0, h1, h2, h3, h0, h1, h2, h3, h_root, h1] {
            three_fold.push_repetition(h);
        }
        assert!(three_fold.is_repetition(h1, 1, 20, u16::MAX));
    }

    #[test]
    fn upcoming_repetition_detects_clear_cycle_and_respects_blockers() {
        // Root: White Nf3, Black Nf6 -> White Ng1 -> Black Ng8 -> White Nf3 (Wait: 3 plies!)
        // Start at custom position: White K e1, N g1; Black K e8, N g8
        let b0 = Board::from_str("4k1n1/8/8/8/8/8/8/4K1N1 w - - 0 1").unwrap();
        let m1 = ChessMove::new(Square::G1, Square::F3, None);
        let b1 = b0.make_move_new(m1); // ply 1 (Black)
        let m2 = ChessMove::new(Square::G8, Square::F6, None);
        let b2 = b1.make_move_new(m2); // ply 2 (White)
        let m3 = ChessMove::new(Square::F3, Square::G1, None);
        let b3 = b2.make_move_new(m3); // ply 3 (Black)
        let m4 = ChessMove::new(Square::F6, Square::H5, None);
        let b4 = b3.make_move_new(m4); // ply 4 (White): now Ng1->f3? Wait b1 had Nf3 and Nf6; b4 has Ng1 and Nh5 (doesn't repeat b1).
        let _ = b4;

        // Build clean 3-ply cycle inside search:
        // ply=0: b0 (Ng1, Nf6)
        // ply=1: b1 = b0 + Nf3 (Nf3, Nf6) [Black]
        // ply=2: b2 = b1 + Ng8 (Nf3, Ng8) [White]
        // ply=3: b3 = b2 + Ng1 (Ng1, Ng8) [Black]
        // ply=4: b4 = b3 + Nf6 (Ng1, Nf6) [White] -> Wait: from b4, Nf3 reaches b1 (distance d=3 < ply=4)!
        let b_root = Board::from_str("4k3/8/5n2/8/8/8/8/4K1N1 w - - 0 1").unwrap();
        let p1 = b_root.make_move_new(ChessMove::new(Square::G1, Square::F3, None));
        let p2 = p1.make_move_new(ChessMove::new(Square::F6, Square::G8, None));
        let p3 = p2.make_move_new(ChessMove::new(Square::F3, Square::G1, None));
        let p4 = p3.make_move_new(ChessMove::new(Square::G8, Square::F6, None));

        let mut worker = Worker::new(1);
        for b in [&b_root, &p1, &p2, &p3, &p4] {
            worker.push_repetition(b.get_hash());
        }
        // At ply=4 (p4, White to move), Ng1-f3 repeats p1 (d=3 < ply=4)
        assert!(worker.has_upcoming_repetition(&p4, p4.get_hash(), 4, 4, u16::MAX));
        // But at ply=2 (i.e. if p1 were pre-root: d=3 >= ply=2), 2-fold across pre-root is NOT a draw
        assert!(!worker.has_upcoming_repetition(&p4, p4.get_hash(), 2, 4, u16::MAX));
        // And if halfmove_clock < 3 or plies_from_null < 3, returns false
        assert!(!worker.has_upcoming_repetition(&p4, p4.get_hash(), 4, 2, u16::MAX));
        assert!(!worker.has_upcoming_repetition(&p4, p4.get_hash(), 4, 4, 2));

        // Ray obstruction test for sliders: White R on a1, Black K on e8, White K on e1, Black N on f6
        // Construct an artificial history where a1<->a4 matches XOR delta, but a2 has a piece blocking a1-a4!
        let blocked_board = Board::from_str("4k3/8/8/8/8/8/P7/R3K3 w - - 0 1").unwrap();
        let unblocked_target = Board::from_str("4k3/8/8/8/R7/8/P7/4K3 b - - 0 1").unwrap();
        let mut ray_worker = Worker::new(1);
        ray_worker.push_repetition(unblocked_target.get_hash()); // d=3
        ray_worker.push_repetition(0x1);
        ray_worker.push_repetition(0x2);
        ray_worker.push_repetition(blocked_board.get_hash()); // d=0
        assert!(!ray_worker.has_upcoming_repetition(&blocked_board, blocked_board.get_hash(), 4, 10, u16::MAX));
    }

    #[test]
    fn search_finds_perpetual_repetition_draw_when_material_down() {
        crate::engine::constants::init_lmr_table();
        // Black is massively ahead in material (2 Rooks + 7 pawns vs Queen),
        // and White's only way to draw is forced perpetual check: 1. Qd8+ Kh7 2. Qh4+ Kg8 3. Qd8+.
        let board = Board::from_str("7k/r4pp1/6p1/p7/p7/p1r5/8/3Q2K1 w - - 0 1").unwrap();
        let mut worker = Worker::new(1);
        worker.push_repetition(board.get_hash());
        let tt = TranspositionTable::new(1);
        let stop = AtomicBool::new(false);
        let best = iterative_deepening(&board, 2.0, 0, false, Some(6), 0, &mut worker, &tt, &stop);
        assert_eq!(best, Some(ChessMove::new(Square::D1, Square::D8, None)));
    }
}
