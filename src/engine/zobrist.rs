use chess::{Board, Color, Piece};

/// Fixed PRNG seed (matching Stockfish's deterministic Zobrist seed) for reproducible keys.
const ZOBRIST_SEED: u64 = 1070372;

/// SplitMix64 mixing step used at compile time to generate Zobrist tables.
#[inline(always)]
const fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct ZobristTables {
    pieces: [[[u64; 64]; 2]; 6],
    fifty: [u64; 32],
}

const fn generate_zobrist_tables() -> ZobristTables {
    let mut state = ZOBRIST_SEED;
    let mut pieces = [[[0u64; 64]; 2]; 6];
    let mut piece = 0;
    while piece < 6 {
        let mut color = 0;
        while color < 2 {
            let mut square = 0;
            while square < 64 {
                let key = splitmix64_step(&mut state);
                // Zero impossible pawn squares (White on rank 8, Black on rank 1)
                // so promotion updates only need the promoted piece XOR.
                let is_impossible_pawn = piece == 0
                    && ((color == 0 && square >= 56) || (color == 1 && square < 8));
                pieces[piece][color][square] = if is_impossible_pawn { 0 } else { key };
                square += 1;
            }
            color += 1;
        }
        piece += 1;
    }

    let mut fifty = [0u64; 32];
    let mut k = 0;
    while k < 32 {
        fifty[k] = splitmix64_step(&mut state);
        k += 1;
    }

    ZobristTables { pieces, fifty }
}

const ZOBRIST_TABLES: ZobristTables = generate_zobrist_tables();

pub const ZOBRIST_PIECES: [[[u64; 64]; 2]; 6] = ZOBRIST_TABLES.pieces;
pub const ZOBRIST_50: [u64; 32] = ZOBRIST_TABLES.fifty;

/// Returns the 64-bit Zobrist hash of `board`.
///
/// `chess::Board` already maintains its Zobrist piece hash incrementally inside
/// `make_move_new` and `null_move` from compile-time fixed-seed tables, and only
/// includes an en-passant key when an enemy pawn is adjacent to capture. Reusing
/// `board.get_hash()` avoids redundant dual-hashing and post-move bitboard diffing.
#[inline(always)]
pub fn compute_zobrist_hash(board: &Board) -> u64 {
    board.get_hash()
}

/// Folds high `halfmove_clock` values into a TT probe/store key to mitigate Graph
/// History Interaction (GHI) near 50-move draws while preserving full transposition
/// sharing when `halfmove_clock < 14` (matching Stockfish's `adjust_key50`).
#[inline(always)]
pub const fn adjust_key50(key: u64, halfmove_clock: u16) -> u64 {
    if halfmove_clock < 14 {
        key
    } else if halfmove_clock < 90 {
        key ^ ZOBRIST_50[((halfmove_clock - 14) / 8) as usize]
    } else if halfmove_clock < 112 {
        key ^ ZOBRIST_50[(10 + (halfmove_clock - 90)) as usize]
    } else {
        let mut s = ZOBRIST_SEED ^ (halfmove_clock as u64);
        key ^ splitmix64_step(&mut s)
    }
}

pub fn compute_pawn_zobrist_hash(board: &Board) -> u64 {
    let mut h = 0u64;
    let pawn_idx = Piece::Pawn.to_index();

    let white_pawns = board.pieces(Piece::Pawn) & board.color_combined(Color::White);
    for square in white_pawns {
        h ^= ZOBRIST_PIECES[pawn_idx][Color::White.to_index()][square.to_index()];
    }

    let black_pawns = board.pieces(Piece::Pawn) & board.color_combined(Color::Black);
    for square in black_pawns {
        h ^= ZOBRIST_PIECES[pawn_idx][Color::Black.to_index()][square.to_index()];
    }

    h
}
