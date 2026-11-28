use chess::{ChessMove, Piece, Square};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicI16, AtomicU16, AtomicU8, Ordering};

pub const VALUE_MATE: i32 = 30000;
pub const VALUE_MATE_IN_MAX_PLY: i32 = 29000;
pub const VALUE_INFINITE: i32 = 31000;
pub const VALUE_NONE: i32 = 32002;

/// Stored depth offset so `depth8 == 0` unambiguously marks an empty/unoccupied entry,
/// while quiescence search (`depth == 0`) is stored as `depth8 == 1`.
const DEPTH_OFFSET: usize = 1;
const CLUSTER_SIZE: usize = 3;
const LARGE_PAGE_BYTES: usize = 2 * 1024 * 1024;

#[inline(always)]
pub fn value_to_tt(v: i32, ply: usize) -> i32 {
    if v == VALUE_NONE {
        VALUE_NONE
    } else if v >= VALUE_MATE_IN_MAX_PLY {
        v + ply as i32
    } else if v <= -VALUE_MATE_IN_MAX_PLY {
        v - ply as i32
    } else {
        v
    }
}

#[inline(always)]
pub fn value_from_tt(v: i32, ply: usize) -> i32 {
    if v == VALUE_NONE {
        VALUE_NONE
    } else if v >= VALUE_MATE_IN_MAX_PLY {
        v - ply as i32
    } else if v <= -VALUE_MATE_IN_MAX_PLY {
        v + ply as i32
    } else {
        v
    }
}

#[inline(always)]
pub fn pack_move(mv: ChessMove) -> u16 {
    let source = mv.get_source().to_index() as u16;
    let dest = mv.get_dest().to_index() as u16;
    let promotion = match mv.get_promotion() {
        None => 0,
        Some(Piece::Knight) => 1,
        Some(Piece::Bishop) => 2,
        Some(Piece::Rook) => 3,
        Some(Piece::Queen) => 4,
        _ => 0,
    };
    source | (dest << 6) | (promotion << 12)
}

#[inline(always)]
pub fn unpack_move(packed: u16) -> Option<ChessMove> {
    if packed == 0 {
        return None;
    }
    let source_idx = (packed & 0x3F) as u8;
    let dest_idx = ((packed >> 6) & 0x3F) as u8;
    if source_idx == dest_idx {
        return None;
    }
    let promotion = match (packed >> 12) & 0xF {
        0 => None,
        1 => Some(Piece::Knight),
        2 => Some(Piece::Bishop),
        3 => Some(Piece::Rook),
        4 => Some(Piece::Queen),
        _ => return None,
    };
    let source = unsafe { Square::new(source_idx) };
    let dest = unsafe { Square::new(dest_idx) };
    Some(ChessMove::new(source, dest, promotion))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum TTFlag {
    None = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

impl TTFlag {
    #[inline(always)]
    pub fn from_u8(val: u8) -> Self {
        match val & 0x3 {
            1 => TTFlag::Exact,
            2 => TTFlag::Lower,
            3 => TTFlag::Upper,
            _ => TTFlag::None,
        }
    }
}

#[inline(always)]
fn pack_gen_bound(flag: TTFlag, generation: u8, tt_pv: bool) -> u8 {
    (flag as u8 & 0x03) | ((generation & 0x1F) << 2) | ((tt_pv as u8) << 7)
}

#[inline(always)]
fn unpack_flag(gen_bound8: u8) -> TTFlag {
    TTFlag::from_u8(gen_bound8 & 0x03)
}

#[inline(always)]
fn unpack_generation(gen_bound8: u8) -> u8 {
    (gen_bound8 >> 2) & 0x1F
}

#[inline(always)]
fn unpack_tt_pv(gen_bound8: u8) -> bool {
    (gen_bound8 & 0x80) != 0
}

/// 10-byte lockless Transposition Table entry accessed with `Relaxed` atomics.
///
/// Layout:
/// - `key16`      (2 bytes): lower 16 bits of the 64-bit Zobrist key
/// - `depth8`     (1 byte) : `depth + 1` (`0` = empty, `1` = quiescence depth 0)
/// - `gen_bound8` (1 byte) : bits 0..1 `TTFlag`, bits 2..6 generation (`0..31`), bit 7 `tt_pv`
/// - `move16`     (2 bytes): packed move (`0` = none)
/// - `value16`    (2 bytes): node-relative search score
/// - `eval16`     (2 bytes): raw static evaluation (`VALUE_NONE` if unavailable)
#[repr(C)]
pub struct TTEntry {
    pub key16: AtomicU16,
    pub depth8: AtomicU8,
    pub gen_bound8: AtomicU8,
    pub move16: AtomicU16,
    pub value16: AtomicI16,
    pub eval16: AtomicI16,
}

/// 3-entry cluster + 2-byte padding = 32 bytes (2 clusters / 6 entries per 64-byte cache line).
#[repr(C, align(32))]
pub struct TTCluster {
    pub entries: [TTEntry; CLUSTER_SIZE],
    pub padding: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<TTEntry>() == 10);
const _: () = assert!(std::mem::align_of::<TTEntry>() == 2);
const _: () = assert!(std::mem::size_of::<TTCluster>() == 32);
const _: () = assert!(std::mem::align_of::<TTCluster>() == 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TTProbe {
    pub mv: Option<ChessMove>,
    pub score: i32,
    pub eval: i32,
    pub depth: usize,
    pub flag: TTFlag,
    pub tt_pv: bool,
}

/// Lemire Fastrange64: maps a 64-bit key to `[0, max)` using the upper bits of `key`.
#[inline(always)]
pub fn fastrange64(val: u64, max: usize) -> usize {
    ((val as u128 * max as u128) >> 64) as usize
}

enum BackingAlloc {
    #[cfg(target_os = "windows")]
    WinVirtualAlloc,
    #[cfg(target_os = "linux")]
    PosixMemalign,
    StdAlloc(Layout),
}

#[cfg(target_os = "windows")]
mod win_alloc {
    use std::ffi::c_void;
    use std::ptr::null_mut;

    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    pub const MEM_RELEASE: u32 = 0x0000_8000;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const PAGE_READWRITE: u32 = 0x04;
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    const TOKEN_QUERY: u32 = 0x0008;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct LuidAndAttributes {
        luid: Luid,
        attributes: u32,
    }

    #[repr(C)]
    struct TokenPrivileges {
        privilege_count: u32,
        privileges: [LuidAndAttributes; 1],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetLargePageMinimum() -> usize;
        fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn LookupPrivilegeValueA(
            lp_system_name: *const u8,
            lp_name: *const u8,
            lp_luid: *mut Luid,
        ) -> i32;
        fn AdjustTokenPrivileges(
            token_handle: *mut c_void,
            disable_all_privileges: i32,
            new_state: *const TokenPrivileges,
            buffer_length: u32,
            previous_state: *mut c_void,
            return_length: *mut u32,
        ) -> i32;
    }

    fn enable_large_page_privilege() -> bool {
        unsafe {
            let mut token: *mut c_void = null_mut();
            if OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &mut token,
            ) == 0
            {
                return false;
            }

            let mut luid = Luid {
                low_part: 0,
                high_part: 0,
            };
            let ok = LookupPrivilegeValueA(
                null_mut(),
                b"SeLockMemoryPrivilege\0".as_ptr(),
                &mut luid,
            ) != 0;

            let mut adjusted = false;
            if ok {
                let tp = TokenPrivileges {
                    privilege_count: 1,
                    privileges: [LuidAndAttributes {
                        luid,
                        attributes: SE_PRIVILEGE_ENABLED,
                    }],
                };
                adjusted = AdjustTokenPrivileges(
                    token,
                    0,
                    &tp,
                    std::mem::size_of::<TokenPrivileges>() as u32,
                    null_mut(),
                    null_mut(),
                ) != 0;
            }
            CloseHandle(token);
            adjusted
        }
    }

    pub unsafe fn alloc(bytes: usize) -> Option<*mut c_void> {
        let large_page_min = GetLargePageMinimum();
        if large_page_min > 0 && bytes >= large_page_min && enable_large_page_privilege() {
            let rounded = bytes.div_ceil(large_page_min) * large_page_min;
            let ptr = VirtualAlloc(
                null_mut(),
                rounded,
                MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                PAGE_READWRITE,
            );
            if !ptr.is_null() {
                return Some(ptr);
            }
        }

        let ptr = VirtualAlloc(null_mut(), bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if !ptr.is_null() {
            Some(ptr)
        } else {
            None
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_alloc {
    use std::ffi::c_void;
    use std::ptr::null_mut;

    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64"
    ))]
    const MADV_HUGEPAGE: i32 = 14;

    extern "C" {
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> i32;
        #[cfg(any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "riscv64"
        ))]
        fn madvise(addr: *mut c_void, length: usize, advice: i32) -> i32;
        pub fn free(ptr: *mut c_void);
    }

    pub unsafe fn alloc(bytes: usize, large_page_bytes: usize) -> Option<*mut c_void> {
        let align = if bytes >= large_page_bytes {
            large_page_bytes
        } else {
            64
        };
        let mut ptr: *mut c_void = null_mut();
        if posix_memalign(&mut ptr, align, bytes) == 0 && !ptr.is_null() {
            #[cfg(any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "riscv64"
            ))]
            if bytes >= large_page_bytes {
                let _ = madvise(ptr, bytes, MADV_HUGEPAGE);
            }
            Some(ptr)
        } else {
            None
        }
    }
}

pub struct TranspositionTable {
    ptr: *mut TTCluster,
    num_clusters: usize,
    alloc_kind: BackingAlloc,
    generation: AtomicU8,
}

unsafe impl Send for TranspositionTable {}
unsafe impl Sync for TranspositionTable {}

impl TranspositionTable {
    pub fn new(size_mb: usize) -> Self {
        let cluster_size = std::mem::size_of::<TTCluster>(); // 32 bytes
        let requested_clusters = (size_mb.saturating_mul(1024 * 1024)) / cluster_size;
        // Ensure at least 2 clusters (64 bytes) and an even count so pairs align to 64B cache lines.
        let num_clusters = requested_clusters.max(2);
        let num_clusters = if num_clusters & 1 == 1 {
            num_clusters + 1
        } else {
            num_clusters
        };
        let bytes = num_clusters * cluster_size;

        let (ptr, alloc_kind) = Self::allocate_clusters(bytes);

        let mut tt = Self {
            ptr,
            num_clusters,
            alloc_kind,
            generation: AtomicU8::new(0),
        };
        tt.clear();
        tt
    }

    fn allocate_clusters(bytes: usize) -> (*mut TTCluster, BackingAlloc) {
        #[cfg(target_os = "windows")]
        unsafe {
            if let Some(raw) = win_alloc::alloc(bytes) {
                return (raw as *mut TTCluster, BackingAlloc::WinVirtualAlloc);
            }
        }

        #[cfg(target_os = "linux")]
        unsafe {
            if let Some(raw) = linux_alloc::alloc(bytes, LARGE_PAGE_BYTES) {
                return (raw as *mut TTCluster, BackingAlloc::PosixMemalign);
            }
        }

        let align = if bytes >= LARGE_PAGE_BYTES {
            LARGE_PAGE_BYTES
        } else {
            64
        };
        let layout = Layout::from_size_align(bytes, align)
            .or_else(|_| Layout::from_size_align(bytes, 64))
            .expect("Invalid TT allocation layout");
        let raw = unsafe { alloc_zeroed(layout) };
        assert!(!raw.is_null(), "Failed to allocate TranspositionTable memory");
        (raw as *mut TTCluster, BackingAlloc::StdAlloc(layout))
    }

    #[inline(always)]
    fn clusters_mut(&mut self) -> &mut [TTCluster] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.num_clusters) }
    }

    pub fn clear(&mut self) {
        let clusters = self.clusters_mut();
        let byte_len = clusters.len() * std::mem::size_of::<TTCluster>();
        let num_threads = if byte_len >= 1024 * 1024 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(64)
                .min(clusters.len())
                .max(1)
        } else {
            1
        };

        if num_threads <= 1 {
            unsafe {
                std::ptr::write_bytes(clusters.as_mut_ptr(), 0, clusters.len());
            }
        } else {
            let chunk_size = clusters.len().div_ceil(num_threads);
            std::thread::scope(|s| {
                for chunk in clusters.chunks_mut(chunk_size) {
                    s.spawn(move || unsafe {
                        std::ptr::write_bytes(chunk.as_mut_ptr(), 0, chunk.len());
                    });
                }
            });
        }
        self.generation.store(0, Ordering::Relaxed);
    }

    #[inline(always)]
    pub fn new_search(&self) {
        let current = self.generation.load(Ordering::Relaxed);
        self.generation
            .store(current.wrapping_add(1) & 0x1F, Ordering::Relaxed);
    }

    /// Issues a hardware prefetch into L1/L2/L3 for the cluster associated with `key`.
    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let idx = fastrange64(key, self.num_clusters);
            let cluster_ptr = self.ptr.add(idx) as *const i8;
            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(cluster_ptr);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = key;
        }
    }

    #[inline(always)]
    pub fn probe(&self, key: u64, ply: usize) -> Option<TTProbe> {
        let cluster_idx = fastrange64(key, self.num_clusters);
        let cluster = unsafe { &*self.ptr.add(cluster_idx) };
        let key16 = key as u16;

        for entry in &cluster.entries {
            if entry.key16.load(Ordering::Relaxed) == key16 {
                let depth8 = entry.depth8.load(Ordering::Relaxed);
                if depth8 != 0 {
                    let gb8 = entry.gen_bound8.load(Ordering::Relaxed);
                    let flag = unpack_flag(gb8);
                    if flag != TTFlag::None {
                        let mv = unpack_move(entry.move16.load(Ordering::Relaxed));
                        let raw_val = entry.value16.load(Ordering::Relaxed) as i32;
                        let eval = entry.eval16.load(Ordering::Relaxed) as i32;
                        return Some(TTProbe {
                            mv,
                            score: value_from_tt(raw_val, ply),
                            eval,
                            depth: (depth8 as usize) - DEPTH_OFFSET,
                            flag,
                            tt_pv: unpack_tt_pv(gb8),
                        });
                    }
                }
            }
        }

        None
    }

    #[inline(always)]
    pub fn store(
        &self,
        key: u64,
        depth: usize,
        value: i32,
        raw_eval: i32,
        flag: TTFlag,
        move_: Option<ChessMove>,
        tt_pv: bool,
        ply: usize,
    ) {
        let cluster_idx = fastrange64(key, self.num_clusters);
        let cluster = unsafe { &*self.ptr.add(cluster_idx) };

        let key16 = key as u16;
        let current_gen = self.generation.load(Ordering::Relaxed) & 0x1F;
        let depth8_new = (depth + DEPTH_OFFSET).min(255) as u8;
        let move_packed = move_.map(pack_move).unwrap_or(0);

        let tt_val = value_to_tt(value, ply);
        let value_i16 = if tt_val == VALUE_NONE {
            VALUE_NONE as i16
        } else {
            tt_val.clamp(-VALUE_INFINITE, VALUE_INFINITE) as i16
        };
        let eval_i16 = if raw_eval == VALUE_NONE {
            VALUE_NONE as i16
        } else {
            raw_eval.clamp(-VALUE_INFINITE, VALUE_INFINITE) as i16
        };

        let mut replace_idx = 0usize;
        let mut min_score = i32::MAX;
        let mut snap = (0u16, 0u8, 0u8, 0u16, VALUE_NONE as i16);

        for (i, entry) in cluster.entries.iter().enumerate() {
            let e_key16 = entry.key16.load(Ordering::Relaxed);
            let e_depth8 = entry.depth8.load(Ordering::Relaxed);
            let e_gb8 = entry.gen_bound8.load(Ordering::Relaxed);

            if e_depth8 == 0 || e_key16 == key16 {
                replace_idx = i;
                snap = (
                    e_key16,
                    e_depth8,
                    e_gb8,
                    entry.move16.load(Ordering::Relaxed),
                    entry.eval16.load(Ordering::Relaxed),
                );
                break;
            }

            let e_gen = unpack_generation(e_gb8);
            let age_diff = (current_gen.wrapping_sub(e_gen) & 0x1F) as i32;
            let replace_quality = e_depth8 as i32 - 8 * age_diff;

            if replace_quality < min_score {
                min_score = replace_quality;
                replace_idx = i;
                snap = (
                    e_key16,
                    e_depth8,
                    e_gb8,
                    entry.move16.load(Ordering::Relaxed),
                    entry.eval16.load(Ordering::Relaxed),
                );
            }
        }

        let replace = &cluster.entries[replace_idx];
        let (old_key16, old_depth8, old_gb8, old_move16, old_eval16) = snap;
        let same_key = old_depth8 != 0 && old_key16 == key16;
        let old_age_diff = (current_gen.wrapping_sub(unpack_generation(old_gb8)) & 0x1F) as i32;
        let old_flag = unpack_flag(old_gb8);

        let should_overwrite = !same_key
            || flag == TTFlag::Exact
            || old_age_diff != 0
            || (depth8_new as i32 + 4 + 2 * (tt_pv as i32)) > old_depth8 as i32;

        if should_overwrite {
            let final_mv = if move_packed != 0 {
                move_packed
            } else if same_key {
                old_move16
            } else {
                0
            };
            let final_eval = if eval_i16 != VALUE_NONE as i16 {
                eval_i16
            } else if same_key {
                old_eval16
            } else {
                VALUE_NONE as i16
            };
            let final_tt_pv = tt_pv || (same_key && old_age_diff == 0 && unpack_tt_pv(old_gb8));

            replace.key16.store(key16, Ordering::Relaxed);
            replace.depth8.store(depth8_new, Ordering::Relaxed);
            replace.gen_bound8.store(
                pack_gen_bound(flag, current_gen, final_tt_pv),
                Ordering::Relaxed,
            );
            replace.move16.store(final_mv, Ordering::Relaxed);
            replace.value16.store(value_i16, Ordering::Relaxed);
            replace.eval16.store(final_eval, Ordering::Relaxed);
        } else {
            if old_move16 == 0 && move_packed != 0 {
                replace.move16.store(move_packed, Ordering::Relaxed);
            }
            if old_eval16 == VALUE_NONE as i16 && eval_i16 != VALUE_NONE as i16 {
                replace.eval16.store(eval_i16, Ordering::Relaxed);
            }
            // Secondary aging: gradually decay non-exact decisive entries when a collision refuses overwrite.
            if old_flag != TTFlag::Exact && flag != TTFlag::None && old_depth8 > DEPTH_OFFSET as u8 {
                replace.depth8.store(old_depth8 - 1, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    pub fn get_move(&self, key: u64) -> Option<ChessMove> {
        self.probe(key, 0).and_then(|p| p.mv)
    }

    pub fn hashfull(&self) -> usize {
        let sample_size = 1000.min(self.num_clusters);
        let current_gen = self.generation.load(Ordering::Relaxed) & 0x1F;
        let mut filled = 0usize;

        for i in 0..sample_size {
            let cluster = unsafe { &*self.ptr.add(i) };
            for entry in &cluster.entries {
                let d8 = entry.depth8.load(Ordering::Relaxed);
                if d8 != 0 {
                    let gb8 = entry.gen_bound8.load(Ordering::Relaxed);
                    if unpack_flag(gb8) != TTFlag::None && unpack_generation(gb8) == current_gen {
                        filled += 1;
                    }
                }
            }
        }

        (filled * 1000) / (sample_size * CLUSTER_SIZE)
    }
}

impl Drop for TranspositionTable {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        unsafe {
            match self.alloc_kind {
                #[cfg(target_os = "windows")]
                BackingAlloc::WinVirtualAlloc => {
                    let _ = win_alloc::VirtualFree(
                        self.ptr as *mut c_void,
                        0,
                        win_alloc::MEM_RELEASE,
                    );
                }
                #[cfg(target_os = "linux")]
                BackingAlloc::PosixMemalign => {
                    linux_alloc::free(self.ptr as *mut c_void);
                }
                BackingAlloc::StdAlloc(layout) => {
                    dealloc(self.ptr as *mut u8, layout);
                }
            }
        }
        self.ptr = null_mut();
    }
}
