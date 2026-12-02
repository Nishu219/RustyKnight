use chess::{BitBoard, Board, ChessMove, Color, MoveGen, Piece, Square};
use crate::engine::worker::Worker;

pub const PIECE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 0];

pub type ContinuationHistoryTable = [[[[i16; 64]; 6]; 64]; 6];

/// Returns `true` if `mv` is an en-passant capture on `board`.
///
/// In `chess::Board`, `board.en_passant()` stores the square of the pawn that
/// just double-pushed (rank 4/5), not the capture destination square (rank 3/6).
#[inline(always)]
pub fn is_en_passant(board: &Board, mv: ChessMove) -> bool {
    let Some(ep_sq) = board.en_passant() else {
        return false;
    };
    let from = mv.get_source();
    let to = mv.get_dest();
    to == ep_sq.uforward(board.side_to_move())
        && from.get_file() != to.get_file()
        && board.piece_on(from) == Some(Piece::Pawn)
}

/// Static Exchange Evaluation with Threshold
/// Returns TRUE if the capture sequence meets or exceeds the threshold
/// Returns FALSE if the capture sequence is below the threshold
///
/// This allows efficient pruning decisions:
/// - see_capture(board, mv, 0) -> Is capture winning or equal?
/// - see_capture(board, mv, -100) -> Is capture not too bad (loss < 1 pawn)?
/// - see_capture(board, mv, 200) -> Does capture win at least 2 pawns?
#[inline]
pub fn see_capture(board: &Board, mv: ChessMove, threshold: i32) -> bool {
    let to_square = mv.get_dest();
    let from_square = mv.get_source();

    let mut ep_captured_sq = None;
    let captured_piece = match board.piece_on(to_square) {
        Some(p) => p,
        None => {
            if is_en_passant(board, mv) {
                ep_captured_sq = board.en_passant();
                Piece::Pawn
            } else if mv.get_promotion().is_some() {
                return PIECE_VALUES[Piece::Queen.to_index()] - PIECE_VALUES[Piece::Pawn.to_index()]
                    >= threshold;
            } else {
                return false;
            }
        }
    };

    let moving_piece = match board.piece_on(from_square) {
        Some(p) => p,
        None => return false,
    };

    let mut see_value = PIECE_VALUES[captured_piece.to_index()];
    let mut trophy_value = PIECE_VALUES[moving_piece.to_index()];

    if see_value - trophy_value >= threshold {
        return true;
    }

    if see_value < threshold {
        return false;
    }

    let to_move_mask = board.color_combined(board.side_to_move());
    let to_move = if (BitBoard::from_square(from_square) & to_move_mask) != BitBoard::new(0) {
        board.side_to_move()
    } else {
        !board.side_to_move()
    };
    let opponent = !to_move;

    let pawns = *board.pieces(Piece::Pawn);
    let opp_pawns = chess::get_pawn_attacks(to_square, to_move, pawns & board.color_combined(opponent));

    if opp_pawns != BitBoard(0)
        && see_value - trophy_value + PIECE_VALUES[Piece::Pawn.to_index()] < threshold
    {
        return false;
    }

    let from_bb = BitBoard::from_square(from_square);
    let mut all_pieces = *board.combined() ^ from_bb;
    if let Some(ep_sq) = ep_captured_sq {
        all_pieces ^= BitBoard::from_square(ep_sq);
    }

    let diag_sliders = *board.pieces(Piece::Bishop) | *board.pieces(Piece::Queen);
    let ortho_sliders = *board.pieces(Piece::Rook) | *board.pieces(Piece::Queen);
    let bishop_rays = chess::get_bishop_rays(to_square);
    let rook_rays = chess::get_rook_rays(to_square);

    let mut attackers = (opp_pawns
        | chess::get_pawn_attacks(to_square, opponent, pawns & board.color_combined(to_move))
        | (chess::get_knight_moves(to_square) & *board.pieces(Piece::Knight))
        | (chess::get_king_moves(to_square) & *board.pieces(Piece::King))
        | (chess::get_bishop_moves(to_square, all_pieces) & diag_sliders)
        | (chess::get_rook_moves(to_square, all_pieces) & ortho_sliders))
        & all_pieces;

    loop {
        if let Some(attacker_piece) = pop_least_valuable_attacker(
            board,
            opponent,
            to_square,
            &mut attackers,
            &mut all_pieces,
            diag_sliders,
            ortho_sliders,
            bishop_rays,
            rook_rays,
        ) {
            see_value -= trophy_value;
            trophy_value = PIECE_VALUES[attacker_piece.to_index()];
        } else {
            trophy_value = 0;
        }

        if see_value >= threshold {
            return true;
        }

        if see_value + trophy_value < threshold {
            return false;
        }

        if let Some(attacker_piece) = pop_least_valuable_attacker(
            board,
            to_move,
            to_square,
            &mut attackers,
            &mut all_pieces,
            diag_sliders,
            ortho_sliders,
            bishop_rays,
            rook_rays,
        ) {
            see_value += trophy_value;
            trophy_value = PIECE_VALUES[attacker_piece.to_index()];
        } else {
            trophy_value = 0;
        }

        if see_value - trophy_value >= threshold {
            return true;
        }

        if see_value < threshold {
            return false;
        }
    }
}

/// Pops the least valuable attacker for `color` and uncovers X-ray sliders behind it in O(1).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pop_least_valuable_attacker(
    board: &Board,
    color: Color,
    to_square: Square,
    attackers: &mut BitBoard,
    all_pieces: &mut BitBoard,
    diag_sliders: BitBoard,
    ortho_sliders: BitBoard,
    bishop_rays: BitBoard,
    rook_rays: BitBoard,
) -> Option<Piece> {
    const PIECE_ORDER: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];

    let side_attackers = *attackers & *board.color_combined(color);
    if side_attackers == BitBoard(0) {
        return None;
    }

    for piece in PIECE_ORDER {
        let bb = side_attackers & *board.pieces(piece);
        if bb != BitBoard(0) {
            let attacker_bb = BitBoard::from_square(bb.to_square());
            *all_pieces ^= attacker_bb;
            *attackers ^= attacker_bb;
            if (attacker_bb & bishop_rays) != BitBoard(0) {
                *attackers |= chess::get_bishop_moves(to_square, *all_pieces) & diag_sliders & *all_pieces;
            }
            if (attacker_bb & rook_rays) != BitBoard(0) {
                *attackers |= chess::get_rook_moves(to_square, *all_pieces) & ortho_sliders & *all_pieces;
            }
            return Some(piece);
        }
    }

    None
}

#[inline]
pub fn mvv_lva_score(board: &Board, mv: ChessMove) -> i32 {
    let victim_value = if let Some(captured_piece) = board.piece_on(mv.get_dest()) {
        PIECE_VALUES[captured_piece.to_index()]
    } else if mv.get_promotion().is_some() {
        PIECE_VALUES[Piece::Queen.to_index()]
    } else if is_en_passant(board, mv) {
        PIECE_VALUES[Piece::Pawn.to_index()]
    } else {
        0
    };

    let attacker_value = if let Some(attacker_piece) = board.piece_on(mv.get_source()) {
        PIECE_VALUES[attacker_piece.to_index()]
    } else {
        0
    };

    if victim_value > 0 {
        victim_value * 10 - attacker_value
    } else {
        0
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ScoredMove {
    pub mv: ChessMove,
    pub score: i32,
}

impl ScoredMove {
    #[inline(always)]
    pub fn new(mv: ChessMove, score: i32) -> Self {
        Self { mv, score }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MovePickerStage {
    TTMove,
    GenerateCaptures,
    GoodCaptures,
    Killer1,
    Killer2,
    CounterMove,
    GenerateQuiets,
    Quiets,
    BadCaptures,
    Done,
}

pub struct MovePicker {
    pub stage: MovePickerStage,
    pub hash_move: Option<ChessMove>,
    pub killer_1: Option<ChessMove>,
    pub killer_2: Option<ChessMove>,
    pub counter_move: Option<ChessMove>,

    moves: [ScoredMove; 128],
    move_count: usize,
    move_idx: usize,

    bad_captures: [ChessMove; 64],
    bad_count: usize,
    bad_idx: usize,

    prev_info: Option<(usize, usize)>,
    prev_2_info: Option<(usize, usize)>,
}

impl MovePicker {
    pub fn new(
        board: &Board,
        hash_move: Option<ChessMove>,
        depth: usize,
        previous_move: Option<ChessMove>,
        previous_2_move: Option<ChessMove>,
        worker: &Worker,
    ) -> Self {
        let counter_move = previous_move.and_then(|prev_mv| {
            let p = board.piece_on(prev_mv.get_dest())?;
            worker.counter_moves[p.to_index()][prev_mv.get_dest().to_index()]
        });

        let (killer_1, killer_2) = if depth < 64 {
            (worker.killers[depth][0], worker.killers[depth][1])
        } else {
            (None, None)
        };

        let prev_info = previous_move.and_then(|prev_mv| {
            board.piece_on(prev_mv.get_dest()).map(|p| (p.to_index(), prev_mv.get_dest().to_index()))
        });

        let prev_2_info = previous_2_move.and_then(|prev_mv| {
            board.piece_on(prev_mv.get_dest()).map(|p| (p.to_index(), prev_mv.get_dest().to_index()))
        });

        let dummy_mv = ChessMove::new(unsafe { Square::new(0) }, unsafe { Square::new(0) }, None);
        Self {
            stage: MovePickerStage::TTMove,
            hash_move,
            killer_1,
            killer_2,
            counter_move,
            moves: [ScoredMove::new(dummy_mv, 0); 128],
            move_count: 0,
            move_idx: 0,
            bad_captures: [dummy_mv; 64],
            bad_count: 0,
            bad_idx: 0,
            prev_info,
            prev_2_info,
        }
    }

    #[inline(always)]
    fn pick_best(&mut self) -> ChessMove {
        let mut best_score = self.moves[self.move_idx].score;
        let mut best_idx = self.move_idx;

        for i in (self.move_idx + 1)..self.move_count {
            if self.moves[i].score > best_score {
                best_score = self.moves[i].score;
                best_idx = i;
            }
        }

        self.moves.swap(self.move_idx, best_idx);
        let mv = self.moves[self.move_idx].mv;
        self.move_idx += 1;
        mv
    }

    pub fn next(&mut self, board: &Board, worker: &Worker) -> Option<ChessMove> {
        loop {
            match self.stage {
                MovePickerStage::TTMove => {
                    self.stage = MovePickerStage::GenerateCaptures;
                    if let Some(mv) = self.hash_move {
                        if board.legal(mv) {
                            return Some(mv);
                        }
                    }
                }

                MovePickerStage::GenerateCaptures => {
                    self.move_idx = 0;
                    self.move_count = 0;

                    let capture_hist = &worker.capture_history;
                    for mv in MoveGen::new_legal(board) {
                        let dest_piece = board.piece_on(mv.get_dest());
                        let is_promotion = mv.get_promotion().is_some();
                        if dest_piece.is_some() || is_promotion || is_en_passant(board, mv) {
                            if Some(mv) == self.hash_move {
                                continue;
                            }
                            let base_mvv_lva = mvv_lva_score(board, mv);
                            let capture_hist_score = match (dest_piece, board.piece_on(mv.get_source())) {
                                (Some(vic), Some(att)) => {
                                    capture_hist[att.to_index()][vic.to_index()][mv.get_dest().to_index()]
                                }
                                _ => 0,
                            };
                            let score = base_mvv_lva + capture_hist_score;
                            if self.move_count < 128 {
                                self.moves[self.move_count] = ScoredMove::new(mv, score);
                                self.move_count += 1;
                            }
                        }
                    }

                    self.stage = MovePickerStage::GoodCaptures;
                }

                MovePickerStage::GoodCaptures => {
                    while self.move_idx < self.move_count {
                        let mv = self.pick_best();
                        if see_capture(board, mv, 0) {
                            return Some(mv);
                        } else {
                            if self.bad_count < 64 {
                                self.bad_captures[self.bad_count] = mv;
                                self.bad_count += 1;
                            }
                        }
                    }
                    self.stage = MovePickerStage::Killer1;
                }

                MovePickerStage::Killer1 => {
                    self.stage = MovePickerStage::Killer2;
                    if let Some(k1) = self.killer_1 {
                        if Some(k1) != self.hash_move 
                            && board.piece_on(k1.get_dest()).is_none() 
                            && k1.get_promotion().is_none() 
                            && !is_en_passant(board, k1)
                            && board.legal(k1) 
                        {
                            return Some(k1);
                        }
                    }
                }

                MovePickerStage::Killer2 => {
                    self.stage = MovePickerStage::CounterMove;
                    if let Some(k2) = self.killer_2 {
                        if Some(k2) != self.hash_move 
                            && Some(k2) != self.killer_1 
                            && board.piece_on(k2.get_dest()).is_none() 
                            && k2.get_promotion().is_none() 
                            && !is_en_passant(board, k2)
                            && board.legal(k2) 
                        {
                            return Some(k2);
                        }
                    }
                }

                MovePickerStage::CounterMove => {
                    self.stage = MovePickerStage::GenerateQuiets;
                    if let Some(cm) = self.counter_move {
                        if Some(cm) != self.hash_move 
                            && Some(cm) != self.killer_1 
                            && Some(cm) != self.killer_2 
                            && board.piece_on(cm.get_dest()).is_none() 
                            && cm.get_promotion().is_none() 
                            && !is_en_passant(board, cm)
                            && board.legal(cm) 
                        {
                            return Some(cm);
                        }
                    }
                }

                MovePickerStage::GenerateQuiets => {
                    self.move_idx = 0;
                    self.move_count = 0;

                    let prev_info = self.prev_info;
                    let prev_2_info = self.prev_2_info;
                    let history = &worker.history;
                    let cmh = &worker.cmh_table;
                    let fmh = &worker.fmh_table;

                    let cmh_sub = prev_info.map(|(p, t)| &cmh[p][t]);
                    let fmh_sub = prev_2_info.map(|(p, t)| &fmh[p][t]);

                    for mv in MoveGen::new_legal(board) {
                        if board.piece_on(mv.get_dest()).is_some() || mv.get_promotion().is_some() || is_en_passant(board, mv) {
                            continue;
                        }
                        if Some(mv) == self.hash_move 
                            || Some(mv) == self.killer_1 
                            || Some(mv) == self.killer_2 
                            || Some(mv) == self.counter_move 
                        {
                            continue;
                        }

                        let curr_from = mv.get_source().to_index();
                        let curr_to = mv.get_dest().to_index();
                        let hist_score = history[curr_from][curr_to];
                        
                        let curr_p = board.piece_on(mv.get_source()).map(|p| p.to_index());
                        let cmh_score = match (cmh_sub, curr_p) {
                            (Some(sub), Some(cp)) => sub[cp][curr_to] as i32,
                            _ => 0,
                        };
                        let fmh_score = match (fmh_sub, curr_p) {
                            (Some(sub), Some(cp)) => sub[cp][curr_to] as i32,
                            _ => 0,
                        };

                        let gives_check = *board.make_move_new(mv).checkers() != BitBoard(0);
                        let check_bonus = if gives_check { 1_000_000 } else { 0 };

                        let score = check_bonus + 2 * hist_score + 2 * cmh_score + fmh_score;
                        if self.move_count < 128 {
                            self.moves[self.move_count] = ScoredMove::new(mv, score);
                            self.move_count += 1;
                        }
                    }

                    self.stage = MovePickerStage::Quiets;
                }

                MovePickerStage::Quiets => {
                    if self.move_idx < self.move_count {
                        let mv = self.pick_best();
                        return Some(mv);
                    }
                    self.stage = MovePickerStage::BadCaptures;
                }

                MovePickerStage::BadCaptures => {
                    if self.bad_idx < self.bad_count {
                        let mv = self.bad_captures[self.bad_idx];
                        self.bad_idx += 1;
                        return Some(mv);
                    }
                    self.stage = MovePickerStage::Done;
                }

                MovePickerStage::Done => return None,
            }
        }
    }
}

#[inline]
pub fn continuation_bonus(depth: usize) -> i32 {
    let d = depth as i32;
    (crate::engine::constants::CONTHIST_BONUS_S * d * d + crate::engine::constants::CONTHIST_BONUS_C * d)
        .min(crate::engine::constants::CONTHIST_MAX_BONUS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn see_capture_basic_exchanges_and_thresholds() {
        // White pawn d4 captures undefended knight e5 (+320)
        let board = Board::from_str("4k3/8/8/4n3/3P4/8/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::D4, Square::E5, None);
        assert!(see_capture(&board, mv, 0));
        assert!(see_capture(&board, mv, 320));
        assert!(!see_capture(&board, mv, 321));

        // White rook e1 captures knight e5 defended by black pawn d6 (320 - 500 = -180)
        let board = Board::from_str("4k3/8/3p4/4n3/8/8/8/4R2K w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::E1, Square::E5, None);
        assert!(!see_capture(&board, mv, 0));
        assert!(!see_capture(&board, mv, -100));
        assert!(see_capture(&board, mv, -180));
        assert!(!see_capture(&board, mv, -179));

        // Equal knight capture: Nxe5 dxe5 (320 - 320 = 0)
        let board = Board::from_str("4k3/8/3p4/4n3/8/5N2/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::F3, Square::E5, None);
        assert!(see_capture(&board, mv, 0));
        assert!(!see_capture(&board, mv, 1));
    }

    #[test]
    fn see_capture_xray_batteries_and_king() {
        // Diagonal X-ray: White B(c4) + Q(b3) vs Black B(g8) + R(e8) on e6 (pawn on e6)
        // Wait: e6 is attacked by Bg8, Re8 (defenders), White Bc4, Qb3 (attackers).
        // Capture sequence on e6: Bxe6 (+100), Rxe6 (-330), Qxe6 (+500), Bxe6 (-900) => wait, Qxe6 loses Q to Bg8 -> stops after Rxe6?
        // Actually: +100 (Bxe6), -330 (Rxe6) = -230, +500 (Qxe6) = +270, -900 (Bxe6) = -630 -> White shouldn't recapture with Q, so SEE = 100 - 330 = -230.
        let board = Board::from_str("4r1b1/8/4p3/8/2B5/1Q6/8/4K2k w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::C4, Square::E6, None);
        assert!(!see_capture(&board, mv, 0));
        assert!(see_capture(&board, mv, -230));
        assert!(!see_capture(&board, mv, -229));

        // Orthogonal X-ray battery: White R(e2) + R(e1) vs Black R(e8) on e5 knight (+320 - 500 + 500 = +320)
        let board = Board::from_str("4r1k1/8/8/4n3/8/8/4R3/4R2K w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::E2, Square::E5, None);
        assert!(see_capture(&board, mv, 320));
        assert!(!see_capture(&board, mv, 321));

        // King defending / capturing: White Q(d4) takes defended pawn vs undefended pawn
        let board = Board::from_str("4k3/4p3/8/4Q3/8/8/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::E5, Square::E7, None);
        assert!(!see_capture(&board, mv, 0)); // Kxe7 wins Q (100 - 900 = -800)
        assert!(see_capture(&board, mv, -800));
    }

    #[test]
    fn see_capture_xray_behind_attacker_and_promotions() {
        // Pawn on d4 blocks White Bishop on c3 attacking e5 pawn; d4xe5 uncovers c3 Bishop!
        // d4xe5 (+100); if Nf7xe5 (-100 = 0), Bc3xe5 (+320 = +320), so Black can't recapture -> SEE = +100.
        let board = Board::from_str("4k3/5n2/8/4p3/3P4/2B5/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::D4, Square::E5, None);
        assert!(see_capture(&board, mv, 100));
        assert!(!see_capture(&board, mv, 101));

        // Rook e4 blocks White Rook e1 attacking e5 knight; Re4xe5 (+320), Nf7xe5 (-500 = -180), Re1xe5 (+320 = +140).
        let board = Board::from_str("4k3/5n2/8/4n3/4R3/8/8/4R1K1 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::E4, Square::E5, None);
        assert!(see_capture(&board, mv, 140));
        assert!(!see_capture(&board, mv, 141));

        // Quiet promotion (e7-e8=Q)
        let board = Board::from_str("6k1/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::E7, Square::E8, Some(Piece::Queen));
        assert!(see_capture(&board, mv, 800));
        assert!(!see_capture(&board, mv, 801));

        // Capture promotion: e7xd8=Q defended by black rook a8 -> +320? (Wait: Qd8 is 900, pawn is 100, Ra8 recaptures)
        let board = Board::from_str("r2n2k1/4P3/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::E7, Square::D8, Some(Piece::Queen));
        assert!(see_capture(&board, mv, 220));
        assert!(!see_capture(&board, mv, 221));

        // King on d4 blocks White Rook on d1 attacking d6 pawn; Kxd6? No, White K on d4 takes d5 pawn with R on d1 behind and Black Re8 defending:
        // Kxd5 (+100), Rxd5 (-0 -> wait King trophy=0 in PIECE_VALUES, so 100 - 0 = 100 >= 0, wait: King has trophy 0 so test King defending instead)
        // White Bishop on c3 takes d4 knight defended ONLY by Black King on e5 (+320 - 330 = -10)
        let board = Board::from_str("8/8/8/4k3/3n4/2B5/8/4K3 w - - 0 1").unwrap();
        let mv = ChessMove::new(Square::C3, Square::D4, None);
        assert!(see_capture(&board, mv, -10));
        assert!(!see_capture(&board, mv, -9));
    }

    #[test]
    fn en_passant_see_mvv_lva_and_movepicker() {
        // White pawn d5 captures e5 pawn en passant on e6; White Rook e1 X-rays through e5,
        // defending e6 against Black Rook e8 -> SEE = +100 - 100 + 500 = +500? Wait:
        // d5xe6 (+100), Re8xe6 (-100 = 0), Re1xe6 (+500 = +500), so Black can't recapture -> SEE = +100.
        let board = Board::from_str("4r1k1/8/8/3Pp3/8/8/8/4R1K1 w - e6 0 1").unwrap();
        let ep_mv = ChessMove::new(Square::D5, Square::E6, None);
        assert!(see_capture(&board, ep_mv, 100));
        assert!(!see_capture(&board, ep_mv, 101));
        assert_eq!(mvv_lva_score(&board, ep_mv), 900);

        // MovePicker must yield en passant in GoodCaptures before quiet moves
        let worker = Worker::new(1);
        let mut picker = MovePicker::new(&board, None, 1, None, None, &worker);
        let first = picker.next(&board, &worker).unwrap();
        assert_eq!(picker.stage, MovePickerStage::GoodCaptures);
        assert_eq!(first, ep_mv);
    }
}
