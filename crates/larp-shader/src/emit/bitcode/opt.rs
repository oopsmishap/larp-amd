//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
//!   (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
//!   analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
//!   impossible or unobservable at every use.
//!
//! - [`DOM_LOADS`]: a raw-buffer SRV load (`ResourceProperties` kind `11`)
//!   reuses an identical dominating load when every path between them stays in
//!   the same write- and barrier-free memory region.
//!
//! - [`WIDE`]: contiguous non-overlapping scalar raw-buffer loads within a
//!   block and write-free memory region (up to 4 dwords) are coalesced into a
//!   single wide `rawBufferLoad` at the earliest load in the run. Both an SRV's
//!   and a constant view's reads are raw-buffer reads, and both coalesce.
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Eliminates or narrows provably redundant `v_mul_legacy_f32` zero-guards.
pub const FINITE_MUL: u32 = 256;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Backward intra-block elision of dead-when-false masked selects.
pub const MASKED_SELECT: u32 = 128;
/// Reuse dominated cross-block raw-buffer SRV loads within a write- and
/// barrier-free memory region.
pub const DOM_LOADS: u32 = 512;
/// Barrier dedup, LICM/LCA handle hoisting, guarded-select narrowing, and
/// loop-exit-safe wave-uniformity folding.
pub const WAVE_OPT: u32 = 1024;
/// Coalesce contiguous scalar raw-buffer loads (up to 4 dwords), of an SRV or
/// of a constant view, within a block and write-free region.
pub const WIDE: u32 = 2048;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | MASKED_SELECT | FINITE_MUL | DOM_LOADS | WAVE_OPT | WIDE;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// An actual 16-bit float, after dead instructions have been removed.
    pub native_half: bool,
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Per-instruction budget multiplier for intra-block backward walks in
/// [`Module::elide_masked_selects`]. Ties total work within any basic block
/// linearly to `blk.body.len()` so pathological interleaved predicate chains
/// (`c0..c(N-1), c0..c(N-1)`) cannot cause `O(N^2)` work.
const ELIDE_SELECT_WALK_BUDGET_PER_INST: usize = 32;
/// Minimum per-block walk budget so small blocks with a handful of selects are
/// never throttled.
const ELIDE_SELECT_MIN_BLOCK_BUDGET: usize = 64;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct ElideSelectStats {
    changed: bool,
    walk_steps: usize,
    resolve_steps: usize,
    budget_exhausted_blocks: usize,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// Unsigned range and known-zero bit summary for 32-bit integers (`opt_v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntInfo {
    /// Bit `k` is 1 when bit `k` of the runtime value is known to be 0.
    zeros: u32,
    /// Inclusive unsigned upper bound.
    max: u32,
}

impl IntInfo {
    const UNKNOWN: Self = Self {
        zeros: 0,
        max: u32::MAX,
    };

    fn exact(k: u32) -> Self {
        Self { zeros: !k, max: k }
    }

    fn join(a: Self, b: Self) -> Self {
        Self {
            zeros: a.zeros & b.zeros,
            max: a.max.max(b.max),
        }
    }

    fn normalized(self) -> Self {
        let max = self.max.min(!self.zeros);
        let mask_hi = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
        let zeros = self.zeros | !mask_hi;
        Self { zeros, max }
    }
}

/// Memory/side-effect domain invalidated by an [`Effect::Writes`] instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteDomain {
    None,
    Lds,
    Res,
    Lanes,
    LdsAndRes,
    All,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    idom: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// Per-use wave uniformity: a value uniform at its definition block remains
/// uniform at dominated uses unless it crosses out of a loop with a divergent
/// (or irreducible) exit.
struct WaveUniformity {
    uni: Vec<bool>,
    def_block: Vec<usize>,
    div_exit_loops: Vec<Vec<bool>>,
}

impl WaveUniformity {
    fn is_uniform_at(&self, v: V, use_block: usize) -> bool {
        match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(id) => {
                let idx = id as usize;
                if !self.uni[idx] {
                    return false;
                }
                let def_b = self.def_block[idx];
                if def_b == use_block || def_b == usize::MAX {
                    return true;
                }
                if use_block == usize::MAX {
                    return false;
                }
                !self
                    .div_exit_loops
                    .iter()
                    .any(|in_loop| in_loop[def_b] && !in_loop[use_block])
            }
        }
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        let effects = (passes & (FOLD | REUSE | FACTS | LOADS | FIXED | MASKED_SELECT | DOM_LOADS | WAVE_OPT | WIDE | DEAD) != 0)
            .then(|| self.effects());
        let mut dead_clean = false;
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | MASKED_SELECT | DOM_LOADS | WAVE_OPT) != 0 {
            let effects = effects.as_deref().expect("effects computed");
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            let rounds = if crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY) { 8 } else { 4 };
            for _ in 0..rounds {
                let mut changed = self.merge(passes, effects);
                if passes & MASKED_SELECT != 0 {
                    changed |= self.elide_masked_selects();
                }
                let mut reached = None;
                if passes & FOLD != 0 {
                    let pruned = self.prune();
                    changed |= pruned;
                    if changed {
                        dead_clean = false;
                    }
        if passes & DEAD != 0 && !dead_clean {
                        // Drop dead ALU and unread phis first so dead diamonds
                        // become empty trampolines for `simplify_cfg`.
                        reached = Some(self.drop_dead_insts(effects));
                        dead_clean = true;
                    }
                    let simplified = self.simplify_cfg(reached);
                    if simplified {
                        dead_clean = false;
                    }
                    changed |= simplified;
                } else if changed {
                    dead_clean = false;
                }
                if passes & FIXED != 0 {
                    changed |= self.hoist_loops(passes);
                }
                if passes & WAVE_OPT != 0 {
                    let mut wave_changed = false;
                    wave_changed |= self.narrow_guarded_selects(effects);
                    wave_changed |= self.hoist_loop_invariant(effects);
                    wave_changed |= self.hoist_heap_handles(effects);
                    wave_changed |= self.fold_uniform_wave_reads();
                    if wave_changed {
                        dead_clean = false;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            if passes & LOADS != 0 && crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_VEC_LOADS) && self.vectorize_raw_loads() {
                self.merge(passes, effects);
                if passes & FOLD != 0 {
                    self.prune();
                }
            }
            if passes & WIDE != 0 && self.coalesce_raw_loads(effects) {
                dead_clean = false;
                self.merge(passes, effects);
                if passes & FOLD != 0 {
                    self.prune();
                }
            }
            if passes & WAVE_OPT != 0 {
                self.dedup_barriers(effects);
            }
        } else if passes & WIDE != 0 {
            let effects = effects.as_deref().expect("effects computed");
            if self.coalesce_raw_loads(effects) {
                dead_clean = false;
            }
        }
        if passes & FINITE_MUL != 0 && self.simplify_legacy_mul() {
            dead_clean = false;
            if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
                let effects = effects.as_deref().expect("effects computed");
                self.merge(passes, effects);
            }
        }
        if passes & DEAD != 0 {
            if !dead_clean {
                let effects = effects.as_deref().expect("effects computed");
                self.drop_dead_insts(effects);
            }
            self.drop_unused_functions();
            self.drop_unused_tables();
        }
    }

    /// Whether instruction `id` is a strictly pure, total, per-lane scalar op
    /// whose inactive-lane inputs can never trap, read/write memory, or leak
    /// across lanes/quads. Explicitly excludes quad derivatives (`83..=86`),
    /// wave/quad intrinsics, memory/texture/handle/barrier/atomic/discard ops,
    /// `Phi`, `Extract`, integer division/remainder, float-to-int casts, and
    /// non-constant or out-of-range shifts.
    fn is_pure_lane_scalar_op(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        let is_fp = matches!(self.types[inst.ty.0 as usize], TypeDef::Float | TypeDef::Double);
        match &inst.op {
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => true,
                Bin::UDiv | Bin::SDiv => is_fp,
                Bin::URem => false,
                Bin::Shl | Bin::LShr | Bin::AShr => self
                    .int_bits(inst.ty)
                    .is_some_and(|w| self.int_k(*b).is_some_and(|(_, k)| k < u64::from(w))),
            },
            Op::Cast(
                Cast::Bitcast
                | Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp,
                _,
            ) => true,
            Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return false;
                };
                match self.funcs[*f as usize].name.as_str() {
                    // Pure per-lane scalar unary float ops ONLY (FAbs=6 .. Round_z=29);
                    // strictly excludes DerivCoarse/Fine (83..=86). Enforce exact arity
                    // so every queued pure op visits at most 4 operands.
                    "dx.op.unary.f32" | "dx.op.unary.f16" => {
                        args.len() == 2 && (6..=29).contains(&code)
                    }
                    "dx.op.unaryBits.i32" => args.len() == 2 && (30..=34).contains(&code),
                    "dx.op.binary.f32" | "dx.op.binary.f16" | "dx.op.binary.i32" => {
                        args.len() == 3 && (35..=40).contains(&code)
                    }
                    "dx.op.tertiary.f32" | "dx.op.tertiary.f16" | "dx.op.tertiary.i32" => {
                        args.len() == 4 && (46..=53).contains(&code)
                    }
                    "dx.op.legacyF32ToF16" | "dx.op.legacyF16ToF32" => {
                        args.len() == 2 && matches!(code, 130 | 131)
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Bit-exact intra-block backward elimination of predicated `select(c, t, f)`
    /// temporaries whose every reachable consumer lives in the same basic block
    /// and ignores the value whenever `c == false`.
    ///
    /// Confining propagation strictly to intra-block uses guarantees
    /// `delta cross-block live-in <= 0` (replacing `s = select(c, t, f)` with `t`
    /// inside `s`'s own block never adds any value to any block's `live-in` set,
    /// while killing dead `f` live ranges and collapsing chained predicated
    /// arithmetic directly).
    fn elide_masked_selects(&mut self) -> bool {
        self.elide_masked_selects_inner().changed
    }

    fn elide_masked_selects_inner(&mut self) -> ElideSelectStats {
        let mut stats = ElideSelectStats::default();
        if self.blocks.is_empty() || self.insts.is_empty() {
            return stats;
        }
        let reached = self.reached();
        let has_select = self.blocks.iter().enumerate().any(|(b, blk)| {
            reached[b]
                && blk
                    .body
                    .iter()
                    .any(|&id| matches!(self.insts[id as usize].op, Op::Select(V::Inst(_), _, _)))
        });
        if !has_select {
            return stats;
        }

        let n = self.insts.len();
        let mut total_uses = vec![0u32; n];
        let mut def_block = vec![usize::MAX; n];
        let mut pos_in_block = vec![u32::MAX; n];
        let mut is_pure = vec![false; n];
        // Flat instruction-indexed adjacency list for `i1` `and` predicate
        // children (`(child_id, next_edge)`), avoiding hash-map collision paths.
        let mut child_head = vec![EMPTY_SLOT; n];
        let mut child_tail = vec![EMPTY_SLOT; n];
        let mut child_edges: Vec<(u32, u32)> = Vec::new();
        let mut has_select_in_block = vec![false; self.blocks.len()];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                pos_in_block[id as usize] = pos as u32;
                is_pure[id as usize] = self.is_pure_lane_scalar_op(id);
            }
        }

        let mut push_child = |parent: u32, child: u32| {
            let e = child_edges.len() as u32;
            child_edges.push((child, EMPTY_SLOT));
            let p = parent as usize;
            if child_head[p] == EMPTY_SLOT {
                child_head[p] = e;
            } else {
                child_edges[child_tail[p] as usize].1 = e;
            }
            child_tail[p] = e;
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let mut bump = |v: V| {
                if let V::Inst(id) = v {
                    total_uses[id as usize] = total_uses[id as usize].saturating_add(1);
                }
            };
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, &mut bump);
            }
            for &id in &blk.body {
                let idx = id as usize;
                for_each_operand(&self.insts[idx].op, &mut bump);
                match self.insts[idx].op {
                    Op::Select(V::Inst(_), _, _) => {
                        has_select_in_block[b] = true;
                    }
                    Op::Bin(Bin::And, a, b_op) if self.int_bits(self.insts[idx].ty) == Some(1) => {
                        if let V::Inst(ai) = a {
                            push_child(ai, id);
                        }
                        if let V::Inst(bi) = b_op
                            && V::Inst(bi) != a
                        {
                            push_child(bi, id);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                bump(c);
            }
        }

        // Flat instruction-indexed per-block select grouping reused across blocks
        // via `blk_stamp` (strictly O(|block|) per block, zero hashing).
        let mut sel_gen = vec![0u32; n];
        let mut sel_head = vec![EMPTY_SLOT; n];
        let mut sel_tail = vec![EMPTY_SLOT; n];
        let mut sel_count = vec![0u32; n];
        let mut blk_stamp = 0u32;
        let mut blk_sel_nodes: Vec<(u32, u32)> = Vec::new();
        let mut blk_cond_order: Vec<u32> = Vec::new();

        let mut in_valid = vec![0u32; n];
        let mut rem_gen = vec![0u32; n];
        let mut rem_val = vec![0u32; n];
        let mut masked_gen = vec![0u32; n];
        let mut stamp = 0u32;
        let mut valid_cs: Vec<u32> = Vec::new();
        let mut bfs: Vec<(u32, u8)> = Vec::new();
        let mut queue: Vec<usize> = Vec::new();
        let mut replacements: Vec<Option<V>> = vec![None; n];
        let mut replaced_ids: Vec<u32> = Vec::new();

        for (blk_id, blk) in self.blocks.iter().enumerate() {
            if !reached[blk_id] || !has_select_in_block[blk_id] {
                continue;
            }
            blk_stamp = blk_stamp.wrapping_add(1);
            if blk_stamp == 0 {
                sel_gen.fill(0);
                blk_stamp = 1;
            }
            blk_sel_nodes.clear();
            blk_cond_order.clear();

            for &id in &blk.body {
                if let Op::Select(V::Inst(c), _, _) = self.insts[id as usize].op {
                    let ci = c as usize;
                    let node = blk_sel_nodes.len() as u32;
                    blk_sel_nodes.push((id, EMPTY_SLOT));
                    if sel_gen[ci] != blk_stamp {
                        sel_gen[ci] = blk_stamp;
                        sel_head[ci] = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = 1;
                        blk_cond_order.push(c);
                    } else {
                        blk_sel_nodes[sel_tail[ci] as usize].1 = node;
                        sel_tail[ci] = node;
                        sel_count[ci] = sel_count[ci].saturating_add(1);
                    }
                }
            }

            let mut budget = blk
                .body
                .len()
                .saturating_mul(ELIDE_SELECT_WALK_BUDGET_PER_INST)
                .max(ELIDE_SELECT_MIN_BLOCK_BUDGET);
            let mut consume = || -> bool {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                stats.walk_steps += 1;
                true
            };

            for &c in &blk_cond_order {
                let ci = c as usize;
                let has_children = child_head[ci] != EMPTY_SLOT;
                if sel_count[ci] < 2 && !has_children {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    in_valid.fill(0);
                    rem_gen.fill(0);
                    masked_gen.fill(0);
                    stamp = 1;
                }
                valid_cs.clear();
                bfs.clear();
                bfs.push((c, 0));
                in_valid[ci] = stamp;
                valid_cs.push(c);
                let mut head = 0usize;
                let mut exhausted = false;
                while head < bfs.len() && valid_cs.len() < 64 {
                    let (cur, depth) = bfs[head];
                    head += 1;
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    if depth >= 4 {
                        continue;
                    }
                    let mut edge = child_head[cur as usize];
                    while edge != EMPTY_SLOT {
                        if valid_cs.len() >= 64 {
                            break;
                        }
                        if !consume() {
                            exhausted = true;
                            break;
                        }
                        let (k, next_edge) = child_edges[edge as usize];
                        if in_valid[k as usize] != stamp {
                            in_valid[k as usize] = stamp;
                            valid_cs.push(k);
                            bfs.push((k, depth + 1));
                        }
                        edge = next_edge;
                    }
                    if exhausted {
                        break;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                queue.clear();
                // Select lists are built in block-body order, so `first_sid` is
                // the earliest instruction in `blk_id` that can be rewritten for
                // `c`. Since non-phi operands in a basic block strictly precede
                // their users, walking before `min_pos` can never reach any
                // target select of `c`.
                let first_sid = blk_sel_nodes[sel_head[ci] as usize].0;
                let min_pos = pos_in_block[first_sid as usize];
                // Strict intra-block guard: only decrement uses of pure
                // instructions defined in `blk_id` at or after `min_pos`. Any
                // cross-block use is never decremented, so instructions with
                // cross-block uses (or defined outside `blk_id`) can never reach
                // `rem == 0` -> guarantees delta cross-block live-in <= 0.
                let dec_use = |op_id: usize,
                               def_block: &[usize],
                               pos_in_block: &[u32],
                               blk_id: usize,
                               min_pos: u32,
                               is_pure: &[bool],
                               total_uses: &[u32],
                               rem_gen: &mut [u32],
                               rem_val: &mut [u32],
                               masked_gen: &mut [u32],
                               queue: &mut Vec<usize>,
                               stamp: u32| {
                    let op_pos = pos_in_block[op_id];
                    if def_block[op_id] != blk_id
                        || op_pos < min_pos
                        || !is_pure[op_id]
                        || total_uses[op_id] == 0
                    {
                        return;
                    }
                    if rem_gen[op_id] != stamp {
                        rem_gen[op_id] = stamp;
                        rem_val[op_id] = total_uses[op_id];
                    }
                    if rem_val[op_id] > 0 {
                        rem_val[op_id] -= 1;
                        if rem_val[op_id] == 0 && masked_gen[op_id] != stamp {
                            masked_gen[op_id] = stamp;
                            if op_pos > min_pos {
                                queue.push(op_id);
                            }
                        }
                    }
                };

                // Seed direct `Select(uc, t, _)` mask sinks within `blk_id`
                // (each edge visited once). Only `Select` is a poison barrier in
                // LLVM IR (`select(false, poison, f) == f`), so `and i1 c, x` is
                // intentionally NOT treated as a mask sink.
                'seed: for &uc in &valid_cs {
                    let uci = uc as usize;
                    if sel_gen[uci] != blk_stamp {
                        continue;
                    }
                    let mut node = sel_head[uci];
                    while node != EMPTY_SLOT {
                        if !consume() {
                            exhausted = true;
                            break 'seed;
                        }
                        let (sid, next_node) = blk_sel_nodes[node as usize];
                        if let Op::Select(_, V::Inst(t_id), _) = self.insts[sid as usize].op {
                            dec_use(
                                t_id as usize,
                                &def_block,
                                &pos_in_block,
                                blk_id,
                                min_pos,
                                &is_pure,
                                &total_uses,
                                &mut rem_gen,
                                &mut rem_val,
                                &mut masked_gen,
                                &mut queue,
                                stamp,
                            );
                        }
                        node = next_node;
                    }
                }
                if exhausted {
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Propagate backward through strictly pure intra-block per-lane
                // scalar ops (each queued op has <= 4 operands).
                while let Some(u) = queue.pop() {
                    if !consume() {
                        exhausted = true;
                        break;
                    }
                    match &self.insts[u].op {
                        Op::Select(uc, _, uf)
                            if matches!(*uc, V::Inst(k) if in_valid[k as usize] == stamp) =>
                        {
                            if let V::Inst(k) = *uc {
                                dec_use(
                                    k as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                            if let V::Inst(fi) = *uf {
                                dec_use(
                                    fi as usize,
                                    &def_block,
                                    &pos_in_block,
                                    blk_id,
                                    min_pos,
                                    &is_pure,
                                    &total_uses,
                                    &mut rem_gen,
                                    &mut rem_val,
                                    &mut masked_gen,
                                    &mut queue,
                                    stamp,
                                );
                            }
                        }
                        op => {
                            for_each_operand(op, |v| {
                                if let V::Inst(op_id) = v {
                                    dec_use(
                                        op_id as usize,
                                        &def_block,
                                        &pos_in_block,
                                        blk_id,
                                        min_pos,
                                        &is_pure,
                                        &total_uses,
                                        &mut rem_gen,
                                        &mut rem_val,
                                        &mut masked_gen,
                                        &mut queue,
                                        stamp,
                                    );
                                }
                            });
                        }
                    }
                }
                if exhausted {
                    // Keep original operands for this predicate and the rest of the block.
                    stats.budget_exhausted_blocks += 1;
                    break;
                }

                // Commit replacements ONLY for `c`'s own selects (`sel_head[ci]`),
                // never for stronger descendant predicates in `valid_cs`.
                // `masked_gen[sid] == stamp` proves `sid` is unobservable when
                // `c == false`; since `sid` itself tests `c`, replacing `sid`
                // with its true arm is exact for both `c == true` and `c == false`.
                let mut node = sel_head[ci];
                while node != EMPTY_SLOT {
                    let (sid, next_node) = blk_sel_nodes[node as usize];
                    if masked_gen[sid as usize] == stamp
                        && let Op::Select(_, t, _) = self.insts[sid as usize].op
                        && replacements[sid as usize].is_none()
                    {
                        replacements[sid as usize] = Some(t);
                        replaced_ids.push(sid);
                    }
                    node = next_node;
                }
            }
        }

        if replaced_ids.is_empty() {
            return stats;
        }
        // Resolve each replacement chain once with path compression so every
        // operand rewrite below is a single O(1) array lookup (eliminates O(N^2)
        // prefix walks on chained replacements, including dead instructions).
        let mut resolved: Vec<Option<V>> = vec![None; n];
        let mut chain: Vec<u32> = Vec::new();
        for &start in &replaced_ids {
            if resolved[start as usize].is_some() {
                continue;
            }
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                in_valid.fill(0);
                stamp = 1;
            }
            chain.clear();
            let mut cur = start;
            let target = loop {
                if let Some(done) = resolved[cur as usize] {
                    break done;
                }
                let Some(next) = replacements[cur as usize] else {
                    break V::Inst(cur);
                };
                if in_valid[cur as usize] == stamp {
                    // Defensive cycle break (SSA intra-block chains are acyclic).
                    break V::Inst(cur);
                }
                in_valid[cur as usize] = stamp;
                chain.push(cur);
                stats.resolve_steps += 1;
                match next {
                    V::Inst(nid) => cur = nid,
                    other => break other,
                }
            };
            for &id in &chain {
                resolved[id as usize] = Some(target);
            }
        }
        let resolve = |v: V| match v {
            V::Inst(id) => resolved[id as usize].unwrap_or(v),
            _ => v,
        };
        for blk in &self.blocks {
            for &p in &blk.phis {
                map_operands(&mut self.insts[p as usize].op, resolve);
            }
            for &id in &blk.body {
                map_operands(&mut self.insts[id as usize].op, resolve);
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, ..)) = &mut blk.term {
                *c = resolve(*c);
            }
        }
        stats.changed = true;
        stats
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            idom,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, infos: &[IntInfo], changed: &mut bool) -> Option<V> {
        let opt_v2 = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY);
        let ty = self.insts[i as usize].ty;
        let flags = self.insts[i as usize].flags;
        match self.insts[i as usize].op.clone() {
            Op::Bin(op, a, b) => {
                if opt_v2 && matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    let neg_of = |v: V| -> Option<V> {
                        let V::Inst(j) = v else { return None };
                        let inner = &self.insts[j as usize];
                        if inner.flags != flags {
                            return None;
                        }
                        let Op::Bin(Bin::Sub, z, x) = inner.op else {
                            return None;
                        };
                        let V::Const(c) = z else { return None };
                        matches!(self.consts[c as usize].1, Const::Float(0x8000_0000)).then_some(x)
                    };
                    let is_neg_zero = |v: V| -> bool {
                        let V::Const(c) = v else { return false };
                        matches!(self.consts[c as usize].1, Const::Float(0x8000_0000))
                    };
                    match op {
                        Bin::Sub if is_neg_zero(a) => {
                            if let Some(x) = neg_of(b) {
                                return Some(x);
                            }
                        }
                        Bin::Sub => {
                            if let Some(nb) = neg_of(b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Add, a, nb);
                                *changed = true;
                                return None;
                            }
                        }
                        Bin::Add => {
                            if let Some(nb) = neg_of(b) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, a, nb);
                                *changed = true;
                                return None;
                            }
                            if let Some(na) = neg_of(a) {
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, b, na);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                    return None;
                }
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                if opt_v2 && matches!(p, pred::EQ | pred::NE) {
                    let fold_sel = |sel_v: V, k_v: V| -> Option<(bool, bool, V)> {
                        let V::Inst(si) = sel_v else { return None };
                        let Op::Select(c, t, f) = self.insts[si as usize].op else {
                            return None;
                        };
                        let (_, k1) = self.int_k(t)?;
                        let (_, k2) = self.int_k(f)?;
                        let (_, k3) = self.int_k(k_v)?;
                        let th = if p == pred::EQ { k1 == k3 } else { k1 != k3 };
                        let fh = if p == pred::EQ { k2 == k3 } else { k2 != k3 };
                        Some((th, fh, c))
                    };
                    if let Some((th, fh, c)) = fold_sel(a, b).or_else(|| fold_sel(b, a)) {
                        match (th, fh) {
                            (true, true) => return Some(self.bool(true)),
                            (false, false) => return Some(self.bool(false)),
                            (true, false) => return Some(c),
                            (false, true) => {
                                let t = self.bool(true);
                                self.insts[i as usize].op = Op::Bin(Bin::Xor, c, t);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                let mut inner = false;
                if opt_v2
                    && let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, x, y) = self.insts[ci as usize].op
                {
                    let inverted = if self.int_k(y) == Some((1, 1)) {
                        Some(x)
                    } else if self.int_k(x) == Some((1, 1)) {
                        Some(y)
                    } else {
                        None
                    };
                    if let Some(nc) = inverted {
                        (c, t, f) = (nc, f, t);
                        inner = true;
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        if opt_v2 {
                            let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                            let to_i32 = self.int_bits(ty) == Some(32);
                            let from_float = matches!(self.types[from.0 as usize], TypeDef::Float);
                            let from_i32 = self.int_bits(from) == Some(32);
                            if ((from_i32 && to_float) || (from_float && to_i32))
                                && let V::Inst(si) = x
                                && let Op::Select(c, a, b) = self.insts[si as usize].op
                            {
                                let mut as_ty = |v: V| -> Option<V> {
                                    match v {
                                        V::Inst(k) => match self.insts[k as usize].op {
                                            Op::Cast(Cast::Bitcast, inner)
                                                if self.type_of(inner) == ty =>
                                            {
                                                Some(inner)
                                            }
                                            _ => None,
                                        },
                                        V::Const(ci) => match self.consts[ci as usize].1 {
                                            Const::Int(bits) if to_float => {
                                                Some(self.f32(bits as u32))
                                            }
                                            Const::Float(bits) if to_i32 => {
                                                Some(self.int_const(ty, i64::from(bits as i32)))
                                            }
                                            Const::Undef => Some(self.undef(ty)),
                                            _ => None,
                                        },
                                        _ => None,
                                    }
                                };
                                if let (Some(fa), Some(fb)) = (as_ty(a), as_ty(b)) {
                                    if fa == fb {
                                        return Some(fa);
                                    }
                                    self.insts[i as usize].op = Op::Select(c, fa, fb);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, args) if opt_v2 => {
                let name = self.funcs[f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    let opcode = self.int_k(args[0])?.1;
                    let (a, b) = (args[1], args[2]);
                    if !matches!(opcode, 37..=40) {
                        return None;
                    }
                    if a == b {
                        return Some(a);
                    }
                    if let (Some((32, x)), Some((32, y))) = (self.int_k(a), self.int_k(b)) {
                        let (xu, yu) = (x as u32, y as u32);
                        let r = match opcode {
                            37 => (xu as i32).max(yu as i32) as u32,
                            38 => (xu as i32).min(yu as i32) as u32,
                            39 => xu.max(yu),
                            40 => xu.min(yu),
                            _ => unreachable!(),
                        };
                        return Some(self.i32(r));
                    }
                    if opcode == 40 {
                        if let Some((32, k)) = self.int_k(b) {
                            if k == 0 {
                                return Some(b);
                            }
                            if self.int_info(infos, a).max <= k as u32 {
                                return Some(a);
                            }
                        }
                        if let Some((32, k)) = self.int_k(a) {
                            if k == 0 {
                                return Some(a);
                            }
                            if self.int_info(infos, b).max <= k as u32 {
                                return Some(b);
                            }
                        }
                    } else if opcode == 39 {
                        if let Some((32, k)) = self.int_k(b) {
                            if k == 0 {
                                return Some(a);
                            }
                            if k as u32 == u32::MAX {
                                return Some(b);
                            }
                        }
                        if let Some((32, k)) = self.int_k(a) {
                            if k == 0 {
                                return Some(b);
                            }
                            if k as u32 == u32::MAX {
                                return Some(a);
                            }
                        }
                    }
                    return None;
                }
                if name == "dx.op.unaryBits.i32" && args.len() == 2 {
                    let opcode = self.int_k(args[0])?.1;
                    let (32, x) = self.int_k(args[1])? else {
                        return None;
                    };
                    let xu = x as u32;
                    let r = match opcode {
                        31 => xu.count_ones(),
                        32 => {
                            if xu == 0 {
                                u32::MAX
                            } else {
                                xu.trailing_zeros()
                            }
                        }
                        33 => {
                            if xu == 0 {
                                u32::MAX
                            } else {
                                xu.leading_zeros()
                            }
                        }
                        34 => {
                            if xu == 0 || xu == u32::MAX {
                                u32::MAX
                            } else {
                                let m = if (xu as i32) < 0 { !xu } else { xu };
                                m.leading_zeros()
                            }
                        }
                        _ => return None,
                    };
                    return Some(self.i32(r));
                }
                None
            }
            Op::Load(ptr) if opt_v2 => {
                let V::Inst(g) = ptr else { return None };
                let Op::Gep(_, V::Global(gid), idxs) = &self.insts[g as usize].op else {
                    return None;
                };
                if idxs.len() != 2 || self.int_k(idxs[0]).is_none_or(|k| k.1 != 0) {
                    return None;
                }
                let (_, idx) = self.int_k(idxs[1])?;
                let init = self.globals[*gid as usize].init?;
                let Const::Aggregate(elems) = &self.consts[init as usize].1 else {
                    return None;
                };
                let elem = *elems.get(usize::try_from(idx).ok()?)?;
                (self.consts[elem as usize].0 == ty).then_some(V::Const(elem))
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored. (Not a thread's own
                // variable, `Module::private_global`: a load after its store reads what was
                // stored, not what an earlier load read.)
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() && !self.globals[g as usize].mutable => {
                        Effect::Pure
                    }
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// Root binding slot in [`ROOT_CBV_SPACE`] for a class-0 SRV handle `h`, if statically known.
    fn root_srv_binding_slot(&self, h: V) -> Option<u32> {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let annotated = call(h, "dx.op.annotateHandle")?;
        let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
        let V::Const(bind) = *made.get(1)? else {
            return None;
        };
        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
            return None;
        };
        let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
            Const::Int(x) => Some(x as u64 & 0xffff_ffff),
            _ => None,
        };
        if field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0 {
            u32::try_from(field(0)?).ok()
        } else {
            None
        }
    }

    /// True if `v` is an element loaded from the host's `SLOT_SHIFTS` root SRV table
    /// (always in `{0, 4, 8, 12}`).
    fn is_slot_shifts_val(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        let extract = match self.insts[i as usize].op {
            Op::Cast(Cast::Bitcast, V::Inst(ex)) => ex,
            Op::Extract(..) => i,
            _ => return false,
        };
        let Op::Extract(V::Inst(ld), ch) = self.insts[extract as usize].op else {
            return false;
        };
        if ch > 3 {
            return false;
        }
        let Op::Call(f, args) = &self.insts[ld as usize].op else {
            return false;
        };
        let fname = self.funcs[*f as usize].name.as_str();
        if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
            return false;
        }
        args.get(1).and_then(|&h| self.root_srv_binding_slot(h)) == Some(u32::from(SLOT_SHIFTS))
    }

    fn int_info(&self, infos: &[IntInfo], v: V) -> IntInfo {
        match v {
            V::Const(_) => match self.int_k(v) {
                Some((bits, k)) if bits <= 32 => IntInfo::exact(k as u32),
                _ => IntInfo::UNKNOWN,
            },
            V::Inst(i) => infos[i as usize],
            _ => IntInfo::UNKNOWN,
        }
    }

    fn compute_int_info(&self, infos: &[IntInfo], i: u32) -> IntInfo {
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(32) {
            return IntInfo::UNKNOWN;
        }
        if self.is_slot_shifts_val(V::Inst(i)) {
            return IntInfo {
                zeros: !0xCu32,
                max: 12,
            }
            .normalized();
        }
        match &inst.op {
            Op::Bin(op, a, b) => {
                let ia = self.int_info(infos, *a);
                let ib = self.int_info(infos, *b);
                match op {
                    Bin::And => IntInfo {
                        zeros: ia.zeros | ib.zeros,
                        max: ia.max.min(ib.max),
                    },
                    Bin::Or | Bin::Xor => IntInfo {
                        zeros: ia.zeros & ib.zeros,
                        max: ia.max.saturating_add(ib.max),
                    },
                    Bin::LShr => {
                        let Some((32, s)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let Ok(s) = u32::try_from(s) else {
                            return IntInfo::UNKNOWN;
                        };
                        if s >= 32 {
                            return IntInfo::UNKNOWN;
                        }
                        let hi = if s == 0 { 0 } else { !0u32 << (32 - s) };
                        IntInfo {
                            zeros: (ia.zeros >> s) | hi,
                            max: ia.max >> s,
                        }
                    }
                    Bin::Shl => {
                        let Some((32, s)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let Ok(s) = u32::try_from(s) else {
                            return IntInfo::UNKNOWN;
                        };
                        if s >= 32 {
                            return IntInfo::UNKNOWN;
                        }
                        let lo = if s == 0 { 0 } else { (1u32 << s) - 1 };
                        IntInfo {
                            zeros: (ia.zeros << s) | lo,
                            max: u32::try_from(u64::from(ia.max) << s).unwrap_or(u32::MAX),
                        }
                    }
                    Bin::Add => {
                        let tz = ia.zeros.trailing_ones().min(ib.zeros.trailing_ones());
                        let lo = if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 };
                        IntInfo {
                            zeros: lo,
                            max: ia.max.saturating_add(ib.max),
                        }
                    }
                    Bin::Mul => {
                        let tz = ia
                            .zeros
                            .trailing_ones()
                            .saturating_add(ib.zeros.trailing_ones())
                            .min(32);
                        let lo = if tz >= 32 { u32::MAX } else { (1u32 << tz) - 1 };
                        IntInfo {
                            zeros: lo,
                            max: ia.max.saturating_mul(ib.max),
                        }
                    }
                    Bin::UDiv => {
                        let Some((32, d)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let d = d as u32;
                        if d == 0 {
                            return IntInfo::UNKNOWN;
                        }
                        IntInfo {
                            zeros: 0,
                            max: ia.max / d,
                        }
                    }
                    Bin::URem => {
                        let Some((32, d)) = self.int_k(*b) else {
                            return IntInfo::UNKNOWN;
                        };
                        let d = d as u32;
                        if d == 0 {
                            return IntInfo::UNKNOWN;
                        }
                        IntInfo {
                            zeros: 0,
                            max: ia.max.min(d - 1),
                        }
                    }
                    _ => IntInfo::UNKNOWN,
                }
                .normalized()
            }
            Op::Cast(Cast::ZExt, x) => {
                if let Some(from_bits) = self.int_bits(self.type_of(*x))
                    && from_bits < 32
                {
                    let m = (1u32 << from_bits) - 1;
                    IntInfo { zeros: !m, max: m }.normalized()
                } else {
                    IntInfo::UNKNOWN
                }
            }
            Op::Select(_, t, f) => {
                IntInfo::join(self.int_info(infos, *t), self.int_info(infos, *f)).normalized()
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.binary.i32" && args.len() == 3 {
                    let Some((_, op)) = self.int_k(args[0]) else {
                        return IntInfo::UNKNOWN;
                    };
                    let ia = self.int_info(infos, args[1]);
                    let ib = self.int_info(infos, args[2]);
                    match op {
                        40 => IntInfo {
                            zeros: ia.zeros & ib.zeros,
                            max: ia.max.min(ib.max),
                        }
                        .normalized(),
                        39 => IntInfo {
                            zeros: ia.zeros & ib.zeros,
                            max: ia.max.max(ib.max),
                        }
                        .normalized(),
                        _ => IntInfo::UNKNOWN,
                    }
                } else if name == "dx.op.unaryBits.i32" && args.len() == 2 {
                    if self.int_k(args[0]).is_some_and(|k| k.1 == 31) {
                        IntInfo {
                            zeros: !63u32,
                            max: 32,
                        }
                        .normalized()
                    } else {
                        IntInfo::UNKNOWN
                    }
                } else {
                    IntInfo::UNKNOWN
                }
            }
            _ => IntInfo::UNKNOWN,
        }
    }

    fn write_domain(&self, i: u32) -> WriteDomain {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => WriteDomain::Lds,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("storeOutput")
                    || name.starts_with("storeVertexOutput")
                    || name.starts_with("storePrimitiveOutput")
                    || name.starts_with("emitIndices")
                    || name.starts_with("setMeshOutputCounts")
                    || name.starts_with("emitStream")
                    || name.starts_with("cutStream")
                    || name.starts_with("emitThenCutStream")
                    || name.starts_with("storePatchConstant")
                {
                    WriteDomain::None
                } else if name == "discard" {
                    WriteDomain::Lanes
                } else if name.starts_with("rawBufferStore")
                    || name.starts_with("bufferStore")
                    || name.starts_with("textureStore")
                    || name.starts_with("atomicBinOp")
                    || name.starts_with("atomicCompareExchange")
                {
                    WriteDomain::Res
                } else if name == "barrier" {
                    WriteDomain::LdsAndRes
                } else {
                    WriteDomain::All
                }
            }
            _ => WriteDomain::None,
        }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u32::from);
        args.get(1)
            .and_then(|&h| self.root_srv_binding_slot(h))
            .is_some_and(|slot| tables.contains(&slot))
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.flags, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// A block inherits its predecessors' last memory definition only when
    /// they all agree. An unvisited back edge starts a new region at the
    /// header, and any write (including a barrier or atomic) on a branch
    /// cuts reuse through the join. Block and instruction IDs use disjoint
    /// ranges (`0..n` vs `n..`).
    fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<_> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&p| exit[p] == Some(region))
            {
                entry[b] = region;
            }
            exit[b] = Some(
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.class(effects, i) == Effect::Writes)
                    .map_or(entry[b], |&i| n + i as usize),
            );
        }
        entry
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args)` for region-scoped dominated load reuse.
    fn raw_srv_load(&self, i: u32) -> Option<(u32, &[V])> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV, no UAV/coherent/ROV flags.
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then_some((*f, args.as_slice()))
    }

    /// For a raw-buffer SRV `dx.op.rawBufferLoad.*` (`ResourceProperties` kind
    /// `11`), returns `(func, args, source_handle)` from `annotateHandle`.
    fn wide_raw_buffer_load(
        &self,
        i: u32,
        raw_load_fn: &[bool],
        annotate_fn: Option<u32>,
    ) -> Option<(u32, &[V], V)> {
        let annotate_target = annotate_fn?;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_load_fn[*f as usize] {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if *annotate != annotate_target {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV (11) or CBV (13), no UAV/coherent/ROV flags. A
        // constant view is a raw buffer too, and its reads take the row
        // stride into the address, so dwords that lie together in it
        // coalesce as an SRV's do.
        let src = *a.get(1)?;
        matches!(self.int_k(V::Const(*words.first()?)), Some((32, 11 | 13)))
            .then_some((*f, args.as_slice(), src))
    }

    /// Sound upper bound for an unsigned 32-bit value, without assuming any
    /// host wave size or buffer size.
    fn wide_u32_upper_bound(&self, v: V, binary_i32_fn: Option<u32>, depth: u32) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return k as u32;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let V::Inst(id) = v else {
            return u32::MAX;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::And, a, b) => self
                .wide_u32_upper_bound(*a, binary_i32_fn, depth - 1)
                .min(self.wide_u32_upper_bound(*b, binary_i32_fn, depth - 1)),
            Op::Bin(Bin::LShr, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    self.wide_u32_upper_bound(*a, binary_i32_fn, depth - 1) >> (s as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_k(*b) {
                Some((_, s)) if s < 32 => {
                    let s = s as u32;
                    let ub = self.wide_u32_upper_bound(*a, binary_i32_fn, depth - 1);
                    if ub <= (u32::MAX >> s) {
                        ub << s
                    } else {
                        u32::MAX
                    }
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::UDiv, a, b) => match self.int_k(*b) {
                Some((_, d)) if d > 0 => {
                    self.wide_u32_upper_bound(*a, binary_i32_fn, depth - 1) / (d as u32)
                }
                _ => u32::MAX,
            },
            Op::Bin(Bin::URem, a, b) => match self.int_k(*b) {
                Some((_, d)) if d > 0 => self
                    .wide_u32_upper_bound(*a, binary_i32_fn, depth - 1)
                    .min((d as u32) - 1),
                _ => u32::MAX,
            },
            Op::Bin(Bin::Add, a, b) | Op::Bin(Bin::Or, a, b) => self
                .wide_u32_upper_bound(*a, binary_i32_fn, depth - 1)
                .checked_add(self.wide_u32_upper_bound(*b, binary_i32_fn, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Bin(Bin::Mul, a, b) => self
                .wide_u32_upper_bound(*a, binary_i32_fn, depth - 1)
                .checked_mul(self.wide_u32_upper_bound(*b, binary_i32_fn, depth - 1))
                .unwrap_or(u32::MAX),
            Op::Cast(Cast::ZExt, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits < 32 => ((1u64 << bits) - 1) as u32,
                _ => u32::MAX,
            },
            Op::Select(_, t, f) => self
                .wide_u32_upper_bound(*t, binary_i32_fn, depth - 1)
                .max(self.wide_u32_upper_bound(*f, binary_i32_fn, depth - 1)),
            Op::Call(f, args) if Some(*f) == binary_i32_fn => match args.as_slice() {
                // `dx.op.binary.i32` opcode 40 = UMin, 39 = UMax.
                [op, a, b] if self.int_k(*op) == Some((32, 40)) => self
                    .wide_u32_upper_bound(*a, binary_i32_fn, depth - 1)
                    .min(self.wide_u32_upper_bound(*b, binary_i32_fn, depth - 1)),
                [op, a, b] if self.int_k(*op) == Some((32, 39)) => self
                    .wide_u32_upper_bound(*a, binary_i32_fn, depth - 1)
                    .max(self.wide_u32_upper_bound(*b, binary_i32_fn, depth - 1)),
                _ => u32::MAX,
            },
            _ => u32::MAX,
        }
    }

    /// Decomposes a raw-buffer byte address into `(base, offset, clamp_limit)`.
    /// Unwraps `dx.op.binary.i32(40 /* UMin */, inner, limit)` emitted by
    /// `Shader::op` when `inner` is a constant or provably `<= limit` for all
    /// inputs.
    fn raw_addr_base_offset(
        &self,
        mut v: V,
        binary_i32_fn: Option<u32>,
    ) -> Option<(Option<V>, u32, Option<u32>)> {
        let mut limit: Option<u32> = None;
        if let Some(bin_fn) = binary_i32_fn
            && let V::Inst(id) = v
            && let Op::Call(f, args) = &self.insts[id as usize].op
            && *f == bin_fn
            && let [op, a, b] = args.as_slice()
            && self.int_k(*op) == Some((32, 40))
        {
            match (self.int_k(*a), self.int_k(*b)) {
                (Some((32, ka)), Some((32, kb))) => {
                    let (ka, kb) = (ka as u32, kb as u32);
                    return Some((None, ka.min(kb), Some(ka.max(kb))));
                }
                (_, Some((32, lim))) => {
                    let lim = lim as u32;
                    if self.wide_u32_upper_bound(*a, binary_i32_fn, 6) <= lim {
                        v = *a;
                        limit = Some(lim);
                    } else {
                        return Some((Some(v), 0, Some(lim)));
                    }
                }
                (Some((32, lim)), _) => {
                    let lim = lim as u32;
                    if self.wide_u32_upper_bound(*b, binary_i32_fn, 6) <= lim {
                        v = *b;
                        limit = Some(lim);
                    } else {
                        return Some((Some(v), 0, Some(lim)));
                    }
                }
                _ => {}
            }
        }
        let mut total_off: u32 = 0;
        for _ in 0..4 {
            if let Some((32, k)) = self.int_k(v) {
                let off = total_off.checked_add(k as u32)?;
                return Some((None, off, limit));
            }
            let V::Inst(id) = v else {
                break;
            };
            match &self.insts[id as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    let (next_v, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        break;
                    };
                    let Some(sum) = total_off.checked_add(k) else {
                        break;
                    };
                    total_off = sum;
                    v = next_v;
                }
                Op::Bin(Bin::Or, a, b) => {
                    let (next_v, k) = if let Some((32, k)) = self.int_k(*b) {
                        (*a, k as u32)
                    } else if let Some((32, k)) = self.int_k(*a) {
                        (*b, k as u32)
                    } else {
                        break;
                    };
                    if k == 0 || self.low_zero_bits(next_v) >= (32 - k.leading_zeros()) {
                        let Some(sum) = total_off.checked_add(k) else {
                            break;
                        };
                        total_off = sum;
                        v = next_v;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Some((Some(v), total_off, limit))
    }

    fn low_zero_bits(&self, v: V) -> u32 {
        if let Some((32, k)) = self.int_k(v) {
            return (k as u32).trailing_zeros();
        }
        let V::Inst(id) = v else {
            return 0;
        };
        match &self.insts[id as usize].op {
            Op::Bin(Bin::Shl, _, s) => self.int_k(*s).map_or(0, |(_, k)| k.min(32) as u32),
            Op::Bin(Bin::Mul | Bin::And, a, b) => {
                let za = self.int_k(*a).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                let zb = self.int_k(*b).map_or(0, |(_, k)| (k as u32).trailing_zeros());
                za.max(zb)
            }
            _ => 0,
        }
    }

    /// [`WIDE`]: merges contiguous non-overlapping raw-buffer SRV `rawBufferLoad`
    /// calls in the same block and write-free region (up to 4 dwords,
    /// `mask = 1/3/7`) into a single wide load placed at the earliest load in the run.
    fn coalesce_raw_loads(&mut self, effects: &[Effect]) -> bool {
        let mut raw_load_fn = Vec::with_capacity(self.funcs.len());
        let mut has_raw_load = false;
        let mut annotate_fn = None;
        let mut binary_i32_fn = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let is_raw = name.starts_with("dx.op.rawBufferLoad.");
            has_raw_load |= is_raw;
            raw_load_fn.push(is_raw);
            if name == "dx.op.annotateHandle" {
                annotate_fn = Some(idx as u32);
            } else if name == "dx.op.binary.i32" {
                binary_i32_fn = Some(idx as u32);
            }
        }
        if !has_raw_load || annotate_fn.is_none() {
            return false;
        }
        let mut narrow_count = 0usize;
        'scan: for blk in &self.blocks {
            for &id in &blk.body {
                if let Some((_, args, _)) = self.wide_raw_buffer_load(id, &raw_load_fn, annotate_fn)
                    && let [_, _, _, elem_off, mask_v, align_v] = args
                    && matches!(
                        elem_off,
                        V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                    )
                    && self.int_k(*align_v) == Some((32, 4))
                    && matches!(self.int_k(*mask_v), Some((8, 1 | 3 | 7)))
                {
                    narrow_count += 1;
                    if narrow_count >= 2 {
                        break 'scan;
                    }
                }
            }
        }
        if narrow_count < 2 {
            return false;
        }
        let mut repl_extract: HashMap<(u32, u32), (V, u32)> = HashMap::default();
        let mut only_extract_uses = vec![true; self.insts.len()];
        for blk in &self.blocks {
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        only_extract_uses[id as usize] = false;
                    }
                });
            }
            for &id in &blk.body {
                if matches!(self.insts[id as usize].op, Op::Extract(V::Inst(_), 0..=3)) {
                    continue;
                }
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        only_extract_uses[src as usize] = false;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(id), _, _)) = blk.term {
                only_extract_uses[id as usize] = false;
            }
        }
        let i32_ty = self.int(32);
        let mut def_block = vec![usize::MAX; self.insts.len()];
        let mut def_pos = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for (pos, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = pos;
            }
        }
        let is_before = |v: V, b: usize, pos: usize| -> bool {
            let V::Inst(id) = v else {
                return true;
            };
            (id as usize) < def_block.len()
                && (def_block[id as usize] != b || def_pos[id as usize] < pos)
        };

        #[derive(Clone, Copy)]
        struct Candidate {
            pos: usize,
            inst: u32,
            handle: V,
            base: Option<V>,
            off: u32,
            limit: Option<u32>,
            width: u32,
            addr: V,
        }

        let mut any_changed = false;
        let num_blocks = self.blocks.len();
        for b in 0..num_blocks {
            let body_len = self.blocks[b].body.len();
            let mut region_id = 0usize;
            let mut by_key: BTreeMap<(usize, V, Option<V>, u32), Vec<Candidate>> = BTreeMap::new();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                if self.class(effects, id) == Effect::Writes {
                    region_id += 1;
                    continue;
                }
                let Some((f, args, _)) = self.wide_raw_buffer_load(id, &raw_load_fn, annotate_fn) else {
                    continue;
                };
                if !only_extract_uses[id as usize] {
                    continue;
                }
                let [_, handle, index, elem_off, mask_v, align_v] = args else {
                    continue;
                };
                if !matches!(
                    elem_off,
                    V::Const(c) if matches!(self.consts[*c as usize].1, Const::Undef)
                ) {
                    continue;
                }
                if self.int_k(*align_v) != Some((32, 4)) {
                    continue;
                }
                let Some((8, mask_bits)) = self.int_k(*mask_v) else {
                    continue;
                };
                let width = match mask_bits {
                    1 => 1,
                    3 => 2,
                    7 => 3,
                    _ => continue,
                };
                let Some((base, off, limit)) = self.raw_addr_base_offset(*index, binary_i32_fn)
                else {
                    continue;
                };
                if base.is_some() && off >= 0x1000_0000 {
                    continue;
                }
                by_key
                    .entry((region_id, *handle, base, f))
                    .or_default()
                    .push(Candidate {
                        pos,
                        inst: id,
                        handle: *handle,
                        base,
                        off,
                        limit,
                        width,
                        addr: *index,
                    });
            }
            if by_key.is_empty() {
                continue;
            }
            let mut removed = vec![false; body_len];
            let mut insertions: Vec<(usize, u32)> = Vec::new();
            for (_, mut cands) in by_key {
                if cands.len() < 2 {
                    continue;
                }
                cands.sort_by_key(|c| (c.off, c.pos));
                let mut i = 0;
                while i < cands.len() {
                    let run_start = cands[i].off;
                    let Some(mut cur_end) = run_start.checked_add(4 * cands[i].width) else {
                        i += 1;
                        continue;
                    };
                    let mut run = vec![cands[i]];
                    let mut j = i + 1;
                    while j < cands.len() && cur_end - run_start < 16 {
                        if let Some(new_end) = cands[j].off.checked_add(4 * cands[j].width)
                            && (cands[j].off == cur_end
                                || cur_end.checked_add(4) == Some(cands[j].off))
                            && new_end - run_start <= 16
                        {
                            cur_end = new_end;
                            run.push(cands[j]);
                            j += 1;
                        } else if cands[j].off < cur_end {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    let total_dwords = (cur_end - run_start) / 4;
                    i = if run.len() >= 2 { j } else { i + 1 };
                    if run.len() < 2 {
                        continue;
                    }
                    let first_pos = run.iter().map(|c| c.pos).min().unwrap();
                    let min_cand = run[0];
                    if !is_before(min_cand.handle, b, first_pos) {
                        continue;
                    }
                    let max_lim = run.iter().filter_map(|c| c.limit).min().unwrap_or(u32::MAX);
                    if let Some(base) = min_cand.base {
                        if !is_before(base, b, first_pos) {
                            continue;
                        }
                        // Ensure `base + [run_start .. cur_end)` can neither wrap u32
                        // nor cross any unwrapped UMin clamp bound.
                        let ub = self.wide_u32_upper_bound(base, binary_i32_fn, 6);
                        if !ub.checked_add(cur_end - 4).is_some_and(|hi| hi <= max_lim)
                            || ub.checked_add(cur_end - 1).is_none()
                        {
                            continue;
                        }
                    } else if cur_end - 4 > max_lim {
                        continue;
                    }
                    let wide_mask = self.i8(((1u32 << total_dwords) - 1) as u8);
                    let wide_addr = if min_cand.base.is_none() {
                        self.i32(min_cand.off)
                    } else if is_before(min_cand.addr, b, first_pos) {
                        min_cand.addr
                    } else if let Some(base) = min_cand.base {
                        if min_cand.off == 0 {
                            base
                        } else {
                            let off_c = self.i32(min_cand.off);
                            let add_id = self.insts.len() as u32;
                            self.insts.push(super::Inst {
                                ty: i32_ty,
                                op: Op::Bin(Bin::Add, base, off_c),
                                flags: 0,
                            });
                            insertions.push((first_pos, add_id));
                            V::Inst(add_id)
                        }
                    } else {
                        continue;
                    };

                    if let Op::Call(_, ref mut args) = self.insts[min_cand.inst as usize].op {
                        args[2] = wide_addr;
                        args[4] = wide_mask;
                    }
                    if min_cand.pos != first_pos {
                        removed[min_cand.pos] = true;
                        insertions.push((first_pos, min_cand.inst));
                    }
                    let wide_v = V::Inst(min_cand.inst);
                    for c in &run {
                        let lane_base = (c.off - run_start) / 4;
                        if c.inst != min_cand.inst {
                            removed[c.pos] = true;
                        }
                        for k in 0..c.width {
                            let dst_lane = lane_base + k;
                            if !(c.inst == min_cand.inst && dst_lane == k) {
                                repl_extract.insert((c.inst, k), (wide_v, dst_lane));
                            }
                        }
                    }
                    any_changed = true;
                }
            }
            if !removed.iter().any(|&r| r) && insertions.is_empty() {
                continue;
            }
            insertions.sort_by_key(|&(pos, _)| pos);
            let old_body = std::mem::take(&mut self.blocks[b].body);
            let mut new_body = Vec::with_capacity(old_body.len() + insertions.len());
            let mut ins_it = insertions.into_iter().peekable();
            for (pos, id) in old_body.into_iter().enumerate() {
                while let Some(&(ins_pos, ins_id)) = ins_it.peek()
                    && ins_pos == pos
                {
                    new_body.push(ins_id);
                    ins_it.next();
                }
                if !removed[pos] {
                    new_body.push(id);
                }
            }
            for (_, ins_id) in ins_it {
                new_body.push(ins_id);
            }
            self.blocks[b].body = new_body;
        }
        if !repl_extract.is_empty() {
            for inst in &mut self.insts {
                if let Op::Extract(V::Inst(src), k) = inst.op
                    && let Some(&(new_v, new_k)) = repl_extract.get(&(src, k))
                {
                    inst.op = Op::Extract(new_v, new_k);
                }
            }
        }
        any_changed
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, effects: &[Effect]) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let opt_simplify = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_SIMPLIFY);
        let opt_domains = crate::emit::opt_v2_bit(crate::emit::OPT_V2_OPT_DOMAINS_LDS);
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct DomLoadKey {
            region: usize,
            func: u32,
            len: u8,
            args: [V; 6],
        }
        struct DomState {
            regions: Vec<usize>,
            reads: HashMap<DomLoadKey, V>,
            undo: Vec<DomLoadKey>,
            marks: Vec<usize>,
        }
        // When `FIXED` already covers every buffer read (no buffer stores in the
        // shader), dominated raw SRV loads are already reused via `known`.
        let mut dom = (passes & DOM_LOADS != 0
            && !fixed.unwrap_or(false)
            && self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.rawBufferLoad.")))
        .then(|| DomState {
            regions: self.memory_regions(&tree, effects),
            reads: HashMap::new(),
            undo: Vec::new(),
            marks: Vec::new(),
        });
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut infos = vec![IntInfo::UNKNOWN; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store in that domain.
        let mut lds_read: HashMap<Key, V> = HashMap::new();
        let mut res_read: HashMap<Key, V> = HashMap::new();
        let mut lane_read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    if let Some(ref mut ds) = dom
                        && let Some(dom_mark) = ds.marks.pop()
                    {
                        for k in ds.undo.drain(dom_mark..) {
                            ds.reads.remove(&k);
                        }
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            let mut region = if let Some(ref mut ds) = dom {
                ds.marks.push(ds.undo.len());
                ds.regions[b]
            } else {
                0
            };
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            lds_read.clear();
            res_read.clear();
            lane_read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &infos, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if opt_simplify {
                    infos[i as usize] = self.compute_int_info(&infos, i);
                }
                let class = self.class(effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.is_some_and(|every| self.fixed_read(i, every)),
                    _ => false,
                };
                if unchanging && let Some(key) = self.key(i) {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                } else if let Some(ref mut ds) = dom
                    && class == Effect::Reads
                    && let Some((f, args)) = self.raw_srv_load(i)
                    && args.len() <= 6
                {
                    let mut packed = [V::Const(0); 6];
                    packed[..args.len()].copy_from_slice(args);
                    let key = DomLoadKey {
                        region,
                        func: f,
                        len: args.len() as u8,
                        args: packed,
                    };
                    if let Some(&first) = ds.reads.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    ds.reads.insert(key, V::Inst(i));
                    ds.undo.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    let cache = if !opt_domains {
                        &mut res_read
                    } else if matches!(self.insts[i as usize].op, Op::Load(..)) {
                        &mut lds_read
                    } else if class == Effect::Lanes {
                        &mut lane_read
                    } else {
                        &mut res_read
                    };
                    if let Some(&first) = cache.get(&key)
                        && self.type_of(first) == self.insts[i as usize].ty
                    {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    cache.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    region = self.blocks.len() + i as usize;
                    if opt_domains {
                        match self.write_domain(i) {
                            WriteDomain::None => {}
                            WriteDomain::Lds => {
                                lds_read.clear();
                                if let Op::Store(ptr, val) = self.insts[i as usize].op {
                                    lds_read.insert(Key::Load(ptr), val);
                                }
                            }
                            WriteDomain::Res => res_read.clear(),
                            WriteDomain::Lanes => lane_read.clear(),
                            WriteDomain::LdsAndRes => {
                                lds_read.clear();
                                res_read.clear();
                            }
                            WriteDomain::All => {
                                lds_read.clear();
                                res_read.clear();
                                lane_read.clear();
                            }
                        }
                    } else {
                        res_read.clear();
                    }
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Coalesces consecutive scalar `dx.op.rawBufferLoad.{f32,i32}` (`mask=1`,
    /// `align=4`, `Extract(_, 0)`-only uses) within store-free segments of a block
    /// into 2-, 3-, or 4-dword vector loads when non-wrapping and dominance hold.
    fn vectorize_raw_loads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let reached = self.reached();
        let tree = self.dominator_tree();
        let mut infos = vec![IntInfo::UNKNOWN; self.insts.len()];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                infos[i as usize] = self.compute_int_info(&infos, i);
            }
        }
        let mut total_uses = vec![0u32; self.insts.len()];
        let mut extract0_uses: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                    }
                });
            }
            for &id in &blk.body {
                let op = &self.insts[id as usize].op;
                if let Op::Extract(V::Inst(src), 0) = *op {
                    total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                    extract0_uses[src as usize].push(id);
                } else {
                    for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            total_uses[src as usize] = total_uses[src as usize].saturating_add(1);
                        }
                    });
                }
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                total_uses[c as usize] = total_uses[c as usize].saturating_add(1);
            }
        }

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            pos: usize,
            off: V,
            const_off: u32,
        }

        let mut changed = false;
        let mut removed = vec![false; self.insts.len()];

        for (b, is_reached) in reached.iter().enumerate() {
            if !*is_reached || self.blocks[b].body.is_empty() {
                continue;
            }
            let body_snapshot = self.blocks[b].body.clone();
            let mut pos_in_block: HashMap<u32, usize> = HashMap::with_capacity(body_snapshot.len());
            for (pos, &id) in body_snapshot.iter().enumerate() {
                pos_in_block.insert(id, pos);
            }

            let mut groups: HashMap<(u32, V, Option<V>, Option<V>), Vec<Cand>> = HashMap::new();

            let flush_segment = |module: &mut Module,
                                 groups: &mut HashMap<(u32, V, Option<V>, Option<V>), Vec<Cand>>,
                                 pos_in_block: &HashMap<u32, usize>,
                                 removed: &mut [bool],
                                 changed: &mut bool| {
                let mut drained: Vec<_> = groups.drain().collect();
                drained.sort_by_key(|(_, cands)| {
                    cands.iter().map(|c| c.pos).min().unwrap_or(usize::MAX)
                });
                for ((_, _, _, base), mut cands) in drained {
                    if cands.len() < 2 {
                        continue;
                    }
                    cands.sort_by_key(|c| (c.const_off, c.pos));
                    cands.dedup_by_key(|c| c.const_off);
                    let mut idx = 0;
                    while idx < cands.len() {
                        let c0 = cands[idx].const_off;
                        if !c0.is_multiple_of(4) {
                            idx += 1;
                            continue;
                        }
                        let mut max_len = 1usize;
                        let limit = 4.min(cands.len() - idx);
                        while max_len < limit {
                            let Some(expect) = c0.checked_add(4 * max_len as u32) else {
                                break;
                            };
                            if cands[idx + max_len].const_off != expect {
                                break;
                            }
                            max_len += 1;
                        }
                        let mut matched = false;
                        for len in (2..=max_len).rev() {
                            let span = 4 * (len as u32 - 1);
                            let no_wrap = match base {
                                None => c0.checked_add(span).is_some_and(|e| e <= 0x7FFF_FFB0),
                                Some(bv) => {
                                    let bi = module.int_info(&infos, bv);
                                    u64::from(bi.max) + u64::from(c0) + u64::from(span)
                                        <= 0x7FFF_FFB0
                                        || {
                                            let tz = bi.zeros.trailing_ones().min(4);
                                            tz >= 3 && {
                                                let align = 1u32 << tz;
                                                (c0 & (align - 1)) + span < align
                                            }
                                        }
                                }
                            };
                            if !no_wrap {
                                continue;
                            }
                            let earliest = cands[idx..idx + len]
                                .iter()
                                .min_by_key(|c| c.pos)
                                .expect("non-empty");
                            let off0 = cands[idx].off;
                            if let V::Inst(oid) = off0
                                && pos_in_block.get(&oid).is_some_and(|&p| p >= earliest.pos)
                            {
                                continue;
                            }
                            let new_mask = module.i8((1u8 << len) - 1);
                            let earliest_id = earliest.id;
                            if let Op::Call(_, args) = &mut module.insts[earliest_id as usize].op {
                                args[2] = off0;
                                args[4] = new_mask;
                            }
                            for m in 0..len {
                                let old_id = cands[idx + m].id;
                                for &ex in &extract0_uses[old_id as usize] {
                                    module.insts[ex as usize].op =
                                        Op::Extract(V::Inst(earliest_id), m as u32);
                                }
                                if old_id != earliest_id {
                                    removed[old_id as usize] = true;
                                }
                            }
                            *changed = true;
                            idx += len;
                            matched = true;
                            break;
                        }
                        if !matched {
                            idx += 1;
                        }
                    }
                }
            };

            for (pos, &id) in body_snapshot.iter().enumerate() {
                let breaks = self.class(&effects, id) == Effect::Writes
                    && matches!(
                        self.write_domain(id),
                        WriteDomain::Res
                            | WriteDomain::LdsAndRes
                            | WriteDomain::All
                            | WriteDomain::Lanes
                    );
                if breaks {
                    flush_segment(self, &mut groups, &pos_in_block, &mut removed, &mut changed);
                    continue;
                }
                let Op::Call(f, ref args) = self.insts[id as usize].op else {
                    continue;
                };
                let fname = self.funcs[f as usize].name.as_str();
                if fname != "dx.op.rawBufferLoad.f32" && fname != "dx.op.rawBufferLoad.i32" {
                    continue;
                }
                if args.len() != 6
                    || total_uses[id as usize] == 0
                    || total_uses[id as usize] as usize != extract0_uses[id as usize].len()
                {
                    continue;
                }
                let is_undef = matches!(
                    args[3],
                    V::Const(ci) if matches!(self.consts[ci as usize].1, Const::Undef)
                );
                if !is_undef
                    || self.int_k(args[4]) != Some((8, 1))
                    || self.int_k(args[5]) != Some((32, 4))
                {
                    continue;
                }
                let handle = args[1];
                let off = args[2];
                let peel_umin = |v: V| -> V {
                    let V::Inst(k) = v else { return v };
                    let Op::Call(cf, ref cargs) = self.insts[k as usize].op else {
                        return v;
                    };
                    if self.funcs[cf as usize].name == "dx.op.binary.i32"
                        && cargs.len() == 3
                        && self.int_k(cargs[0]).is_some_and(|x| x.1 == 40)
                    {
                        if self.int_k(cargs[2]).is_some_and(|(_, x)| {
                            matches!(x as u32, 0x7FFF_FFC0 | 0x7FFF_FFB0)
                        }) {
                            return cargs[1];
                        }
                        if self.int_k(cargs[1]).is_some_and(|(_, x)| {
                            matches!(x as u32, 0x7FFF_FFC0 | 0x7FFF_FFB0)
                        }) {
                            return cargs[2];
                        }
                    }
                    v
                };
                let v = peel_umin(off);
                let (shift, v) = if let V::Inst(k) = v
                    && let Op::Bin(Bin::Add, x, y) = self.insts[k as usize].op
                {
                    if self.is_slot_shifts_val(y) {
                        (Some(y), peel_umin(x))
                    } else if self.is_slot_shifts_val(x) {
                        (Some(x), peel_umin(y))
                    } else {
                        (None, v)
                    }
                } else {
                    (None, v)
                };
                let (base, const_off) = if let Some((32, c)) = self.int_k(v) {
                    (None, c as u32)
                } else if let V::Inst(k) = v {
                    match self.insts[k as usize].op {
                        Op::Bin(Bin::Add, x, y) => {
                            if let Some((32, c)) = self.int_k(y) {
                                (Some(x), c as u32)
                            } else if let Some((32, c)) = self.int_k(x) {
                                (Some(y), c as u32)
                            } else {
                                (Some(v), 0)
                            }
                        }
                        Op::Bin(Bin::Or, x, y) => {
                            if let Some((32, c)) = self.int_k(y)
                                && (self.int_info(&infos, x).zeros & (c as u32)) == (c as u32)
                            {
                                (Some(x), c as u32)
                            } else if let Some((32, c)) = self.int_k(x)
                                && (self.int_info(&infos, y).zeros & (c as u32)) == (c as u32)
                            {
                                (Some(y), c as u32)
                            } else {
                                (Some(v), 0)
                            }
                        }
                        _ => (Some(v), 0),
                    }
                } else {
                    (Some(v), 0)
                };
                groups
                    .entry((f, handle, shift, base))
                    .or_default()
                    .push(Cand {
                        id,
                        pos,
                        off,
                        const_off,
                    });
            }
            flush_segment(self, &mut groups, &pos_in_block, &mut removed, &mut changed);
            self.blocks[b].body.retain(|&id| !removed[id as usize]);
        }
        changed
    }


    /// Safe loop-invariant code motion (`FIXED`): hoists loop-invariant pure
    /// arithmetic, handle creation, constant-buffer loads, and immutable host
    /// table (`t252`/`t253`/`t255`) reads out of natural loops into a unique
    /// preheader block, letting downstream `merge()` deduplicate them across
    /// the whole function.
    fn hoist_loops(&mut self, passes: u32) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let dominates = |idom: &[usize], a: usize, mut b: usize| -> bool {
            if a == b {
                return true;
            }
            while b != 0 {
                let next = idom[b];
                if next == usize::MAX || next == b {
                    return false;
                }
                b = next;
                if b == a {
                    return true;
                }
            }
            a == 0
        };
        // Collect natural loops grouped by header.
        let mut by_header: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &latch in &tree.order {
            for &succ in successors(self.blocks[latch].term).iter() {
                if dominates(&tree.idom, succ, latch) {
                    by_header.entry(succ).or_default().push(latch);
                }
            }
        }
        if by_header.is_empty() {
            return false;
        }
        let mut loops: Vec<(usize, Vec<usize>, Vec<bool>)> = Vec::with_capacity(by_header.len());
        for (header, latches) in by_header {
            let mut in_loop = vec![false; n];
            in_loop[header] = true;
            let mut work = Vec::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    work.push(latch);
                }
            }
            while let Some(b) = work.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        work.push(p);
                    }
                }
            }
            let body: Vec<usize> = tree.order.iter().copied().filter(|&b| in_loop[b]).collect();
            loops.push((header, body, in_loop));
        }
        // Process innermost loops first so hoisted invariants can cascade out
        // through enclosing loops.
        loops.sort_by_key(|(_, body, _)| body.len());

        let effects = self.effects();
        let every = passes & FIXED != 0 && !self.stores_to_buffers();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
            }
        }
        let mut idom = tree.idom;
        let mut any_changed = false;

        for (header, body, in_loop) in loops {
            // Require a single entry predecessor outside the loop.
            let mut outside = tree.preds[header].iter().copied().filter(|&p| !in_loop[p]);
            let Some(pred) = outside.next() else { continue };
            if outside.next().is_some() {
                continue;
            }
            // Check whether `pred` can directly host hoisted ops or needs a
            // dedicated preheader edge block.
            let direct_pre = matches!(self.blocks[pred].term, Some(Term::Br(t)) if t == header);
            let can_split = matches!(self.blocks[pred].term, Some(Term::CondBr(_, t, f)) if t != f && (t == header || f == header));
            if !direct_pre && !can_split {
                continue;
            }

            let mut hoisted: Vec<u32> = Vec::new();
            loop {
                let mut round_changed = false;
                for &b in &body {
                    let mut kept = Vec::with_capacity(self.blocks[b].body.len());
                    let orig = std::mem::take(&mut self.blocks[b].body);
                    for i in orig {
                        let inst = &self.insts[i as usize];
                        // Check safety to hoist.
                        let safe = match self.class(&effects, i) {
                            Effect::Pure => match &inst.op {
                                Op::Load(_) => b == header,
                                Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..)
                                    if self.int_bits(inst.ty).is_some() =>
                                {
                                    b == header
                                }
                                Op::Call(f, args) => {
                                    let fname = self.funcs[*f as usize].name.as_str();
                                    let short = fname.strip_prefix("dx.op.").unwrap_or(fname);
                                    let is_deriv = short.starts_with("unary.")
                                        && args.first().and_then(|&a| self.int_k(a)).is_some_and(|(_, op)| (83..=86).contains(&op));
                                    // Handle creation, annotation, cbuffer loads, and dimension
                                    // queries must not be hoisted speculatively out of a
                                    // conditional block (`b != header`): inactive lanes at the
                                    // preheader can hold invalid/divergent descriptor indices
                                    // (triggering OOB heap/descriptor faults on uniform handles).
                                    let header_only = short.starts_with("getDimensions")
                                        || short.starts_with("createHandle")
                                        || short.starts_with("annotateHandle")
                                        || short.starts_with("cbufferLoad");
                                    !is_deriv && (!header_only || b == header)
                                }
                                _ => true,
                            },
                            Effect::Reads => {
                                // Only hoist read-only buffer/table loads from the loop header
                                // so they never execute speculatively for guarded lanes.
                                b == header && (self.fixed_read(i, false) || (every && self.fixed_read(i, true)))
                            }
                            _ => false,
                        };
                        if !safe {
                            kept.push(i);
                            continue;
                        }
                        let mut invariant = true;
                        for_each_operand(&inst.op, |v| {
                            if let V::Inst(d) = v {
                                let db = def_block[d as usize];
                                if db == usize::MAX
                                    || (db < in_loop.len() && in_loop[db])
                                    || !dominates(&idom, db, pred)
                                {
                                    invariant = false;
                                }
                            }
                        });
                        if invariant {
                            hoisted.push(i);
                            // Tentatively place at `pred` (dominates `header`
                            // and any split preheader) so dependent ops cascade.
                            def_block[i as usize] = pred;
                            round_changed = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !round_changed {
                    break;
                }
            }
            if hoisted.is_empty() {
                continue;
            }
            let target = if direct_pre {
                pred
            } else {
                let pre = self.blocks.len();
                self.blocks.push(super::Block {
                    phis: Vec::new(),
                    body: Vec::new(),
                    term: Some(Term::Br(header)),
                });
                if let Some(Term::CondBr(c, t, f)) = self.blocks[pred].term {
                    self.blocks[pred].term = Some(Term::CondBr(
                        c,
                        if t == header { pre } else { t },
                        if f == header { pre } else { f },
                    ));
                }
                for &p in &self.blocks[header].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        for (_, from) in incoming.iter_mut() {
                            if *from == pred {
                                *from = pre;
                            }
                        }
                    }
                }
                idom.push(pred);
                idom[header] = pre;
                for &i in &hoisted {
                    def_block[i as usize] = pre;
                }
                pre
            };
            self.blocks[target].body.extend(hoisted);
            any_changed = true;
        }
        any_changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Simplifies the CFG in place by folding identical-target conditional
    /// branches (`CondBr(_, t, t)` -> `Br(t)`), threading empty phi-free
    /// trampolines into phi-free targets, and coalescing single-predecessor
    /// unconditional chains (`a: Br(b)` into `a`).
    fn simplify_cfg(&mut self, reached: Option<Vec<bool>>) -> bool {
        let n = self.blocks.len();
        if n <= 1 {
            return false;
        }
        let mut reached = reached.unwrap_or_else(|| self.reached());
        let mut pred_count = vec![0usize; n];
        for b in 0..n {
            if !reached[b] {
                continue;
            }
            for &s in successors(self.blocks[b].term).iter() {
                pred_count[s] += 1;
            }
        }
        let resolve_opt = |repl: &[Option<V>], v: V| -> V {
            if repl.is_empty() { v } else { resolve(repl, v) }
        };
        let mut repl: Vec<Option<V>> = Vec::new();
        let mut phi_marks = vec![0u32; self.insts.len()];
        let mut phi_gen = 0u32;
        let mut any_changed = false;
        let mut any_phi_replaced = false;

        loop {
            let mut round = false;

            // 1. Fold `CondBr(_, t, t)` -> `Br(t)` when every phi in `t`
            // agrees on a single incoming value for `b`.
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t != f {
                    continue;
                }
                let mut can_fold = true;
                for &p in &self.blocks[t].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        can_fold = false;
                        break;
                    };
                    let mut vals = incoming
                        .iter()
                        .filter(|&&(_, from)| from == b)
                        .map(|&(v, _)| resolve_opt(&repl, v));
                    if let Some(first) = vals.next()
                        && !vals.all(|v| v == first)
                    {
                        can_fold = false;
                        break;
                    }
                }
                if !can_fold {
                    continue;
                }
                for &p in &self.blocks[t].phis {
                    if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                        let mut kept_one = false;
                        incoming.retain(|&(_, from)| {
                            if from == b {
                                if kept_one {
                                    return false;
                                }
                                kept_one = true;
                            }
                            true
                        });
                    }
                }
                self.blocks[b].term = Some(Term::Br(t));
                pred_count[t] -= 1;
                round = true;
                any_changed = true;
            }

            // 2. Coalesce single-predecessor unconditional fallthrough `a -> b`.
            for a in 0..n {
                if !reached[a] {
                    continue;
                }
                while let Some(Term::Br(b)) = self.blocks[a].term {
                    if b == 0 || b == a || pred_count[b] != 1 {
                        break;
                    }
                    // Keep `dx.op.getDimensions` separated from dependent `rawBufferLoad`
                    // blocks (required by Windows `amdxc64` to avoid a driver miscompile).
                    if self.blocks[a].body.iter().any(|&id| {
                        matches!(&self.insts[id as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.getDimensions")
                    }) {
                        break;
                    }
                    let mut phi_vals: Vec<(u32, V)> = Vec::new();
                    let mut ok = true;
                    if !self.blocks[b].phis.is_empty() {
                        phi_gen += 1;
                        for &pid in &self.blocks[b].phis {
                            phi_marks[pid as usize] = phi_gen;
                        }
                    }
                    for &p in &self.blocks[b].phis {
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            ok = false;
                            break;
                        };
                        let mut from_a = incoming
                            .iter()
                            .filter(|&&(_, from)| from == a)
                            .map(|&(v, _)| resolve_opt(&repl, v));
                        let Some(first) = from_a.next() else {
                            ok = false;
                            break;
                        };
                        if !from_a.all(|v| v == first) {
                            ok = false;
                            break;
                        }
                        if let V::Inst(id) = first {
                            if phi_marks[id as usize] == phi_gen {
                                ok = false;
                                break;
                            }
                            #[cfg(debug_assertions)]
                            debug_assert!(
                                !self.blocks[b].body.contains(&id),
                                "coalesced block {b} phi references instruction {id} in its own body"
                            );
                        }
                        phi_vals.push((p, first));
                    }
                    if !ok {
                        break;
                    }
                    if !phi_vals.is_empty() && repl.is_empty() {
                        repl.resize(self.insts.len(), None);
                    }
                    for (p, v) in phi_vals {
                        repl[p as usize] = Some(v);
                        any_phi_replaced = true;
                    }
                    let b_body = std::mem::take(&mut self.blocks[b].body);
                    let b_term = self.blocks[b].term.take();
                    self.blocks[b].phis.clear();
                    self.blocks[a].body.extend(b_body);
                    self.blocks[a].term = b_term;
                    reached[b] = false;
                    pred_count[b] = 0;

                    let succs = successors(b_term);
                    for (idx, &s) in succs.iter().enumerate() {
                        if succs[..idx].contains(&s) {
                            continue;
                        }
                        for &q in &self.blocks[s].phis {
                            if let Op::Phi(incoming) = &mut self.insts[q as usize].op {
                                for (_, from) in incoming.iter_mut() {
                                    if *from == b {
                                        *from = a;
                                    }
                                }
                            }
                        }
                    }
                    round = true;
                    any_changed = true;
                }
            }

            // 3. Thread jumps through empty phi-free trampolines (`e: Br(t)` with
            //    phi-free `t != 0`): `CondBr` threading preserves critical-edge
            //    splitters (dedicated exits and preheaders), while `Br` threading
            //    may point multiple predecessors at a phi-free target (repaired by
            //    `single_latches()` before `write()`):
            //    - Fold dead diamonds (`CondBr(_, a, b)` where both arms reach the
            //      same phi-free target `t`) -> `Br(t)`.
            //    - Thread `Br(dst)` -> `Br(t)`.
            //    - Thread a `CondBr` arm only when it holds the unique entry chain
            //      to a single-predecessor `t`.
            let mut thread_next = vec![None; n];
            for e in 1..n {
                if reached[e]
                    && self.blocks[e].phis.is_empty()
                    && self.blocks[e].body.is_empty()
                    && let Some(Term::Br(t)) = self.blocks[e].term
                    && t != 0
                    && t != e
                    && self.blocks[t].phis.is_empty()
                {
                    thread_next[e] = Some(t);
                }
            }
            let mut state = vec![0u8; n];
            state[0] = 2;
            let mut dest: Vec<usize> = (0..n).collect();
            let mut stack: Vec<usize> = Vec::new();
            for start in 1..n {
                if state[start] != 0 || thread_next[start].is_none() {
                    state[start] = 2;
                    continue;
                }
                stack.clear();
                let mut cur = start;
                let final_dest = loop {
                    if state[cur] == 2 {
                        break dest[cur];
                    }
                    if state[cur] == 1 {
                        let cyc_start =
                            stack.iter().position(|&b| b == cur).expect("cycle node on stack");
                        let rep = stack[cyc_start..]
                            .iter()
                            .copied()
                            .min_by_key(|&b| (pred_count[b] <= 1, b))
                            .expect("non-empty cycle");
                        if let Some(old_next) = thread_next[rep].take() {
                            self.blocks[rep].term = Some(Term::Br(rep));
                            pred_count[old_next] -= 1;
                            pred_count[rep] += 1;
                            round = true;
                            any_changed = true;
                        }
                        break rep;
                    }
                    if let Some(nxt) = thread_next[cur] {
                        state[cur] = 1;
                        stack.push(cur);
                        cur = nxt;
                    } else {
                        state[cur] = 2;
                        dest[cur] = cur;
                        break cur;
                    }
                };
                for b in stack.drain(..) {
                    state[b] = 2;
                    dest[b] = final_dest;
                }
            }

            let can_single_thread = |arm: usize, target: usize, pred_count: &[usize]| -> bool {
                if arm == target || !reached[target] || pred_count[target] != 1 {
                    return false;
                }
                let mut cur = arm;
                let mut steps = 0usize;
                while cur != target {
                    if pred_count[cur] != 1 || steps >= n {
                        return false;
                    }
                    let Some(nxt) = thread_next[cur] else {
                        return false;
                    };
                    cur = nxt;
                    steps += 1;
                }
                true
            };

            // Phase 3A: rewrite non-trampoline predecessors first so trampolines keep
            // stable terminators until Phase 3B reaps dead ones.
            for p in 0..n {
                if !reached[p] || thread_next[p].is_some() {
                    continue;
                }
                match self.blocks[p].term {
                    Some(Term::Br(dst)) => {
                        let ta = dest[dst];
                        if ta != dst {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[dst] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        }
                    }
                    Some(Term::CondBr(c, a, b)) => {
                        let (ta, tb) = (dest[a], dest[b]);
                        if ta == tb && self.blocks[ta].phis.is_empty() {
                            self.blocks[p].term = Some(Term::Br(ta));
                            pred_count[a] -= 1;
                            pred_count[b] -= 1;
                            pred_count[ta] += 1;
                            round = true;
                            any_changed = true;
                        } else if ta != tb {
                            let mut na = a;
                            let mut nb = b;
                            let mut term_changed = false;
                            if a != ta && can_single_thread(a, ta, &pred_count) {
                                na = ta;
                                pred_count[a] -= 1;
                                pred_count[ta] += 1;
                                term_changed = true;
                            }
                            if b != tb && can_single_thread(b, tb, &pred_count) {
                                nb = tb;
                                pred_count[b] -= 1;
                                pred_count[tb] += 1;
                                term_changed = true;
                            }
                            if term_changed {
                                self.blocks[p].term = Some(Term::CondBr(c, na, nb));
                                round = true;
                                any_changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }

            let reap_dead_trampolines = |blocks: &mut [super::Block],
                                         reached: &mut [bool],
                                         pred_count: &mut [usize],
                                         thread_next: &[Option<usize>],
                                         round: &mut bool,
                                         any_changed: &mut bool| {
                let mut dead_q = Vec::new();
                for e in 1..n {
                    if reached[e] && pred_count[e] == 0 && thread_next[e].is_some() {
                        dead_q.push(e);
                    }
                }
                let mut qi = 0;
                while qi < dead_q.len() {
                    let e = dead_q[qi];
                    qi += 1;
                    if !reached[e] {
                        continue;
                    }
                    if let Some(Term::Br(nxt)) = blocks[e].term {
                        reached[e] = false;
                        blocks[e].term = None;
                        pred_count[nxt] -= 1;
                        if reached[nxt] && pred_count[nxt] == 0 && thread_next[nxt].is_some() {
                            dead_q.push(nxt);
                        }
                        *round = true;
                        *any_changed = true;
                    }
                }
            };

            // Phase 3B: reap dead trampolines using live terminators.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            // Phase 3C: shorten any surviving trampoline chains (critical-edge splitters).
            for e in 1..n {
                if !reached[e] || thread_next[e].is_none() {
                    continue;
                }
                if let Some(Term::Br(dst)) = self.blocks[e].term {
                    let ta = dest[dst];
                    if ta != dst {
                        self.blocks[e].term = Some(Term::Br(ta));
                        pred_count[dst] -= 1;
                        pred_count[ta] += 1;
                        round = true;
                        any_changed = true;
                    }
                }
            }

            // Phase 3D: reap interior trampolines orphaned by Phase 3C.
            reap_dead_trampolines(
                &mut self.blocks,
                &mut reached,
                &mut pred_count,
                &thread_next,
                &mut round,
                &mut any_changed,
            );

            if !round {
                break;
            }
        }

        if any_phi_replaced {
            for b in 0..n {
                if !reached[b] {
                    continue;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
            let (blocks, insts) = (&self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
            }
        }

        any_changed
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// Keeps the instructions with an effect, the branch conditions, and what
    /// they read, transitively; empties unreachable blocks and returns
    /// reachability (leaving function/table cleanup to [`Self::optimise`]).
    fn drop_dead_insts(&mut self, effects: &[Effect]) -> Vec<bool> {
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        reached
    }

    fn barrier_mode(&self, inst_idx: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[inst_idx as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && let Some(&mode) = args.get(1)
            && let Some((_, bits)) = self.int_k(mode)
        {
            return Some(bits as u32);
        }
        None
    }

    /// [`WAVE_OPT`]: drops redundant back-to-back `dx.op.barrier` calls within a
    /// block when no memory read or write stands between them and one barrier's
    /// fence flags cover the other.
    fn dedup_barriers(&mut self, effects: &[Effect]) {
        if !self.funcs.iter().any(|f| f.name == "dx.op.barrier") {
            return;
        }
        for b in 0..self.blocks.len() {
            if self.blocks[b].body.len() < 2 {
                continue;
            }
            let mut body = std::mem::take(&mut self.blocks[b].body);
            let mut keep = vec![true; body.len()];
            let mut last: Option<(usize, u32)> = None;
            let mut changed = false;
            for (pos, &inst_idx) in body.iter().enumerate() {
                if let Some(mode) = self.barrier_mode(inst_idx) {
                    if let Some((prev_pos, prev_mode)) = last {
                        if (prev_mode & mode) == mode {
                            keep[pos] = false;
                            changed = true;
                        } else if (prev_mode & mode) == prev_mode {
                            keep[prev_pos] = false;
                            last = Some((pos, mode));
                            changed = true;
                        } else {
                            last = Some((pos, mode));
                        }
                    } else {
                        last = Some((pos, mode));
                    }
                } else {
                    let sync_break = match &self.insts[inst_idx as usize].op {
                        Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, _) => {
                            self.funcs[*f as usize].name == "dx.op.barrier"
                                || matches!(
                                    self.class(effects, inst_idx),
                                    Effect::Reads | Effect::Writes
                                )
                        }
                        _ => false,
                    };
                    if sync_break {
                        last = None;
                    }
                }
            }
            if changed {
                let mut k = 0;
                body.retain(|_| {
                    let r = keep[k];
                    k += 1;
                    r
                });
            }
            self.blocks[b].body = body;
        }
    }

    fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
        loop {
            if b == a {
                return true;
            }
            let p = idom[b];
            if p == b || p == usize::MAX {
                return false;
            }
            b = p;
        }
    }

    fn is_raw_srv_load(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !self.funcs[*f as usize]
            .name
            .starts_with("dx.op.rawBufferLoad.")
        {
            return false;
        }
        let Some(&V::Inst(handle)) = args.get(1) else {
            return false;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return false;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = a.get(2) else {
            return false;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return false;
        };
        words
            .first()
            .is_some_and(|&w| self.int_k(V::Const(w)) == Some((32, 11)))
    }

    /// True if `idx` can execute in the loop preheader without altering faults or
    /// wave/quad semantics (`in_header`: block unconditionally executes whenever
    /// the loop header runs).
    fn is_hoistable_pure(
        &self,
        effects: &[Effect],
        idx: u32,
        in_header: bool,
    ) -> bool {
        if self.fixed_read(idx, false) {
            return in_header;
        }
        if self.class(effects, idx) != Effect::Pure {
            return false;
        }
        match &self.insts[idx as usize].op {
            Op::Bin(op, ..) => in_header || !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("deriv") {
                    return false;
                }
                if name == "dx.op.createHandleFromHeap" {
                    let non_uniform = args
                        .get(3)
                        .is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                    if non_uniform {
                        return false;
                    }
                    return in_header || args.get(1).is_some_and(|&v| self.int_k(v).is_some());
                }
                true
            }
            _ => true,
        }
    }

    fn operands_outside_loop(&self, def_block: &[usize], in_loop: &[bool], op: &Op) -> bool {
        let mut ok = true;
        for_each_operand(op, |v| {
            if let V::Inst(d) = v {
                let db = def_block[d as usize];
                if db == usize::MAX || in_loop[db] {
                    ok = false;
                }
            }
        });
        ok
    }

    /// [`WAVE_OPT`]: hoists pure loop-invariant instructions (handles, annotations,
    /// cbuffer/immutable host-table loads, invariant address arithmetic) out of
    /// natural loops into their single unconditional preheader.
    fn hoist_loop_invariant(&mut self, effects: &[Effect]) -> bool {
        let n = self.blocks.len();
        if n < 2 {
            return false;
        }
        // A natural loop header has either a self-loop or at least two predecessors;
        // skip the dominator-tree build on acyclic straight-line/tree CFGs.
        let mut pred_cnt = vec![0u8; n];
        let mut maybe_loop = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            for &s in successors(blk.term).iter() {
                if s == b {
                    maybe_loop = true;
                }
                pred_cnt[s] = pred_cnt[s].saturating_add(1);
                if pred_cnt[s] >= 2 {
                    maybe_loop = true;
                }
            }
        }
        if !maybe_loop {
            return false;
        }
        let tree = self.dominator_tree();
        let mut headers: HashMap<usize, Vec<usize>> = HashMap::new();
        for &h in &tree.order {
            if pred_cnt[h] < 2 && !tree.preds[h].contains(&h) {
                continue;
            }
            for &p in &tree.preds[h] {
                if Self::dominates(&tree.idom, h, p) {
                    headers.entry(h).or_default().push(p);
                }
            }
        }
        if headers.is_empty() {
            return false;
        }
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }
        let mut any_changed = false;
        let mut in_loop = vec![false; n];
        let mut work = Vec::new();
        let mut loop_blocks = Vec::new();
        let mut hoisted = Vec::new();
        loop {
            let mut round_changed = false;
            for &h in tree.order.iter().rev() {
                let Some(tails) = headers.get(&h) else {
                    continue;
                };
                let preheader = tree.idom[h];
                if preheader == h
                    || preheader >= n
                    || !matches!(self.blocks[preheader].term, Some(Term::Br(t)) if t == h)
                {
                    continue;
                }
                in_loop.fill(false);
                in_loop[h] = true;
                work.clear();
                for &t in tails {
                    if !in_loop[t] {
                        in_loop[t] = true;
                        work.push(t);
                    }
                }
                while let Some(b) = work.pop() {
                    for &p in &tree.preds[b] {
                        if p < n && !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                if !tree.preds[h].iter().all(|&p| in_loop[p] || p == preheader) {
                    continue;
                }
                loop_blocks.clear();
                loop_blocks.extend(tree.order.iter().copied().filter(|&b| in_loop[b]));
                hoisted.clear();
                for &b in &loop_blocks {
                    let in_header = b == h;
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut keep = Vec::with_capacity(body.len());
                    for id in body {
                        if self.is_hoistable_pure(effects, id, in_header)
                            && self.operands_outside_loop(
                                &def_block,
                                &in_loop,
                                &self.insts[id as usize].op,
                            )
                        {
                            def_block[id as usize] = preheader;
                            hoisted.push(id);
                            round_changed = true;
                            any_changed = true;
                        } else {
                            keep.push(id);
                        }
                    }
                    self.blocks[b].body = keep;
                }
                if !hoisted.is_empty() {
                    self.blocks[preheader].body.extend(hoisted.iter().copied());
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }

    /// [`WAVE_OPT`]: narrows single-use pure chains feeding a `select(cond, t, f)`
    /// when an inner `select(cond, t2, f2)` shares the same condition.
    fn narrow_guarded_selects(&mut self, effects: &[Effect]) -> bool {
        let reached = self.reached();
        let mut cond_counts: HashMap<V, u32> = HashMap::new();
        let mut any_shared_cond = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if let Op::Select(cond, _, _) = self.insts[id as usize].op {
                    let cnt = cond_counts.entry(cond).or_insert(0);
                    *cnt += 1;
                    if *cnt == 2 {
                        any_shared_cond = true;
                    }
                }
            }
        }
        if !any_shared_cond {
            return false;
        }
        let mut uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let is_safe_passthrough = |id: u32, insts: &[super::Inst]| -> bool {
            if let Op::Call(f, _) = insts[id as usize].op
                && effects[f as usize] != Effect::Pure
            {
                return false;
            }
            matches!(
                insts[id as usize].op,
                Op::Bin(b, ..) if !matches!(b, Bin::SDiv | Bin::UDiv | Bin::URem)
            ) || matches!(
                insts[id as usize].op,
                Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..)
            )
        };
        let mut dead_q = Vec::new();
        let drop_dead_uses = |dead_q: &mut Vec<u32>, uses: &mut [u32], insts: &[super::Inst]| {
            while let Some(d) = dead_q.pop() {
                let is_pure = match &insts[d as usize].op {
                    Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !is_pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(op) = v
                        && uses[op as usize] > 0
                    {
                        uses[op as usize] -= 1;
                        if uses[op as usize] == 0 {
                            dead_q.push(op);
                        }
                    }
                });
            }
        };

        let mut changed = false;
        let mut seen_stamp = vec![0u32; self.insts.len()];
        let mut stamp = 0u32;
        let mut stack: Vec<(V, bool)> = Vec::new();
        let block_count = self.blocks.len();
        for b in (0..block_count).rev() {
            if !reached[b] {
                continue;
            }
            for idx in (0..self.blocks[b].body.len()).rev() {
                let s_id = self.blocks[b].body[idx];
                let Op::Select(cond, t, f) = self.insts[s_id as usize].op else {
                    continue;
                };
                if cond_counts.get(&cond).copied().unwrap_or(0) < 2 {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seen_stamp.fill(0);
                    stamp = 1;
                }
                stack.clear();
                stack.push((t, true));
                stack.push((f, false));
                while let Some((val, want)) = stack.pop() {
                    let V::Inst(u) = val else {
                        continue;
                    };
                    if uses[u as usize] != 1
                        || seen_stamp[u as usize] == stamp
                        || !is_safe_passthrough(u, &self.insts)
                    {
                        continue;
                    }
                    seen_stamp[u as usize] = stamp;
                    let mut has_match = false;
                    for_each_operand(&self.insts[u as usize].op, |v| {
                        if let V::Inst(s2) = v
                            && let Op::Select(c2, t2, f2) = self.insts[s2 as usize].op
                            && c2 == cond
                            && (if want { t2 } else { f2 }) != v
                        {
                            has_match = true;
                        }
                    });
                    if !has_match {
                        for_each_operand(&self.insts[u as usize].op, |v| {
                            if matches!(v, V::Inst(_)) {
                                stack.push((v, want));
                            }
                        });
                        continue;
                    }
                    let mut op = self.insts[u as usize].op.clone();
                    map_operands(&mut op, |v| {
                        if let V::Inst(s2) = v
                            && let Op::Select(c2, t2, f2) = self.insts[s2 as usize].op
                            && c2 == cond
                        {
                            let chosen = if want { t2 } else { f2 };
                            if chosen != v {
                                if uses[s2 as usize] > 0 {
                                    uses[s2 as usize] -= 1;
                                    if uses[s2 as usize] == 0 {
                                        dead_q.push(s2);
                                    }
                                }
                                if let V::Inst(cn) = chosen {
                                    uses[cn as usize] += 1;
                                }
                                drop_dead_uses(&mut dead_q, &mut uses, &self.insts);
                                if matches!(chosen, V::Inst(_)) {
                                    stack.push((chosen, want));
                                }
                                return chosen;
                            }
                        }
                        if matches!(v, V::Inst(_)) {
                            stack.push((v, want));
                        }
                        v
                    });
                    self.insts[u as usize].op = op;
                    changed = true;
                }
            }
        }
        changed
    }

    /// [`WAVE_OPT`]: hoists identical uniform `createHandleFromHeap` /
    /// `annotateHandle` chains shared across sibling branches to their LCA
    /// block when all operands dominate the LCA.
    fn hoist_heap_handles(&mut self, effects: &[Effect]) -> bool {
        if !self
            .funcs
            .iter()
            .any(|f| f.name == "dx.op.createHandleFromHeap")
        {
            return false;
        }
        #[derive(Clone, PartialEq, Eq, Hash)]
        enum HandleKey {
            Bin(u8, V, V),
            Cast(u8, Ty, V),
            Cmp(u8, V, V),
            Select(V, V, V),
            Call(u32, Vec<V>),
        }
        let make_key = |m: &Module, id: u32| -> Option<HandleKey> {
            let inst = &m.insts[id as usize];
            Some(match &inst.op {
                Op::Bin(op, a, b) => {
                    let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                        && m.int_bits(inst.ty).is_some();
                    let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                    HandleKey::Bin(*op as u8, a, b)
                }
                Op::Cast(op, v) => HandleKey::Cast(*op as u8, inst.ty, *v),
                Op::Cmp(p, a, b) => HandleKey::Cmp(*p, *a, *b),
                Op::Select(c, t, f) => HandleKey::Select(*c, *t, *f),
                Op::Call(f, args) => HandleKey::Call(*f, args.clone()),
                _ => return None,
            })
        };
        let is_pure_handle_op = |id: u32| -> bool {
            if self.class(effects, id) != Effect::Pure {
                return false;
            }
            match &self.insts[id as usize].op {
                Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) => true,
                Op::Call(f, args) => {
                    let f = &self.funcs[*f as usize];
                    f.attr == Some(Attr::ReadNone)
                        && (f.name != "dx.op.createHandleFromHeap"
                            || args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0))))
                }
                _ => false,
            }
        };

        let mut needed = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.createHandleFromHeap"
                    && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                    && !needed[id as usize]
                {
                    needed[id as usize] = true;
                    work.push(id);
                }
            }
        }
        if work.is_empty() {
            return false;
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(u) = v
                    && !needed[u as usize]
                    && is_pure_handle_op(u)
                {
                    needed[u as usize] = true;
                    work.push(u);
                }
            });
        }
        for blk in &self.blocks {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    && let Some(&V::Inst(h)) = args.get(1)
                    && needed[h as usize]
                {
                    needed[id as usize] = true;
                }
            }
        }

        let mut any_changed = false;
        for _ in 0..8 {
            let tree = self.dominator_tree();
            if tree.order.len() < 3 {
                break;
            }
            let n = self.blocks.len();
            let mut depth = vec![0usize; n];
            for &b in tree.order.iter().skip(1) {
                depth[b] = depth[tree.idom[b]] + 1;
            }
            let lca_of = |mut a: usize, mut b: usize| -> usize {
                while depth[a] > depth[b] {
                    a = tree.idom[a];
                }
                while depth[b] > depth[a] {
                    b = tree.idom[b];
                }
                while a != b {
                    a = tree.idom[a];
                    b = tree.idom[b];
                }
                a
            };

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[id as usize] = b;
                }
            }

            let mut index_by_key: HashMap<HandleKey, usize> = HashMap::new();
            let mut groups: Vec<Vec<(usize, u32)>> = Vec::new();
            for &b in &tree.order {
                if b == 0 {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if !needed[id as usize] {
                        continue;
                    }
                    let Some(key) = make_key(self, id) else {
                        continue;
                    };
                    if let Some(&gi) = index_by_key.get(&key) {
                        groups[gi].push((b, id));
                    } else {
                        index_by_key.insert(key, groups.len());
                        groups.push(vec![(b, id)]);
                    }
                }
            }

            let mut move_out = vec![false; self.insts.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut hoist_to: Vec<Vec<u32>> = vec![Vec::new(); n];
            let mut round_changed = false;

            for occs in groups {
                if occs.len() < 2 {
                    continue;
                }
                let first_b = occs[0].0;
                if occs.iter().all(|&(b, _)| b == first_b) {
                    continue;
                }
                let lca = occs
                    .iter()
                    .skip(1)
                    .fold(first_b, |acc, &(b, _)| lca_of(acc, b));
                if occs.iter().any(|&(b, _)| b == lca) {
                    continue;
                }
                let rep = occs[0].1;
                let mut ready = true;
                for_each_operand(&self.insts[rep as usize].op, |v| {
                    if let V::Inst(op) = v {
                        let db = def_block[op as usize];
                        if db == usize::MAX || !Self::dominates(&tree.idom, db, lca) {
                            ready = false;
                        }
                    }
                });
                if !ready {
                    continue;
                }
                move_out[rep as usize] = true;
                hoist_to[lca].push(rep);
                for &(_, other) in &occs[1..] {
                    repl[other as usize] = Some(V::Inst(rep));
                }
                round_changed = true;
            }

            if !round_changed {
                break;
            }
            any_changed = true;
            for &b in &tree.order {
                self.blocks[b]
                    .body
                    .retain(|&id| !move_out[id as usize] && repl[id as usize].is_none());
                if !hoist_to[b].is_empty() {
                    self.blocks[b].body.extend(hoist_to[b].iter().copied());
                }
            }
            for blk in &mut self.blocks {
                for &id in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut self.insts[id as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        any_changed
    }

    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize]
            .name
            .starts_with("dx.op.waveReadLaneFirst.")
            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Computes per-use wave uniformity across active lanes, accounting for
    /// temporal divergence when values defined inside a loop cross a divergent
    /// (or irreducible) loop exit.
    fn wave_uniformity(&self) -> WaveUniformity {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }

        struct LoopInfo {
            in_loop: Vec<bool>,
            exit_branches: Vec<(usize, V)>,
            always_divergent: bool,
        }

        let mut loops: Vec<LoopInfo> = Vec::new();
        if let Some(ref tree) = tree {
            let n = self.blocks.len();
            let mut latches_by_hdr: HashMap<usize, Vec<usize>> = HashMap::new();
            for &u in &tree.order {
                for &h in successors(self.blocks[u].term).iter() {
                    if Self::dominates(&tree.idom, h, u) {
                        latches_by_hdr.entry(h).or_default().push(u);
                    }
                }
            }
            for &h in &tree.order {
                let Some(latches) = latches_by_hdr.get(&h) else {
                    continue;
                };
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &l in latches {
                    if !in_loop[l] {
                        in_loop[l] = true;
                        work.push(l);
                    }
                }
                while let Some(x) = work.pop() {
                    for &p in &tree.preds[x] {
                        if !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                // Blocks in `L` that can leave `L` in the current iteration
                // (do not propagate back across header `h`).
                let mut can_exit = vec![false; n];
                let mut exit_work = Vec::new();
                for &b in &tree.order {
                    if !in_loop[b] {
                        continue;
                    }
                    if successors(self.blocks[b].term)
                        .iter()
                        .any(|&s| !in_loop[s])
                    {
                        can_exit[b] = true;
                        if b != h {
                            exit_work.push(b);
                        }
                    }
                }
                while let Some(x) = exit_work.pop() {
                    for &p in &tree.preds[x] {
                        if in_loop[p] && !can_exit[p] {
                            can_exit[p] = true;
                            if p != h {
                                exit_work.push(p);
                            }
                        }
                    }
                }
                // Blocks in `L` that can reach a backedge to `h` in the current iteration.
                let mut can_latch = vec![false; n];
                let mut latch_work = Vec::new();
                for &l in latches {
                    if !can_latch[l] {
                        can_latch[l] = true;
                        if l != h {
                            latch_work.push(l);
                        }
                    }
                }
                while let Some(x) = latch_work.pop() {
                    for &p in &tree.preds[x] {
                        if in_loop[p] && !can_latch[p] {
                            can_latch[p] = true;
                            if p != h {
                                latch_work.push(p);
                            }
                        }
                    }
                }
                let mut exit_branches = Vec::new();
                for &x in &tree.order {
                    if !in_loop[x] {
                        continue;
                    }
                    let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                        continue;
                    };
                    let direct_exit = !in_loop[t] || !in_loop[f];
                    let split_exit = (in_loop[t] && can_exit[t] && in_loop[f] && can_latch[f])
                        || (in_loop[f] && can_exit[f] && in_loop[t] && can_latch[t]);
                    if direct_exit || split_exit {
                        exit_branches.push((x, c));
                    }
                }
                loops.push(LoopInfo {
                    in_loop,
                    exit_branches,
                    always_divergent: false,
                });
            }

            // Detect any irreducible cycles via Tarjan's SCC on reached blocks so
            // multi-entry loops are never treated as uniform across their exits.
            let mut disc = vec![0u32; n];
            let mut low = vec![0u32; n];
            let mut on_stack = vec![false; n];
            let mut scc_stack: Vec<usize> = Vec::new();
            let mut time = 0u32;
            let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
            for &start in &tree.order {
                if disc[start] != 0 {
                    continue;
                }
                time += 1;
                disc[start] = time;
                low[start] = time;
                scc_stack.push(start);
                on_stack[start] = true;
                dfs_stack.push((start, 0));
                while let Some((u, k)) = dfs_stack.last_mut() {
                    let u = *u;
                    let succs = successors(self.blocks[u].term);
                    if *k < succs.len() {
                        let v = succs[*k];
                        *k += 1;
                        if disc[v] == 0 {
                            time += 1;
                            disc[v] = time;
                            low[v] = time;
                            scc_stack.push(v);
                            on_stack[v] = true;
                            dfs_stack.push((v, 0));
                        } else if on_stack[v] && disc[v] < low[u] {
                            low[u] = disc[v];
                        }
                    } else {
                        dfs_stack.pop();
                        if let Some(&(parent, _)) = dfs_stack.last()
                            && low[u] < low[parent]
                        {
                            low[parent] = low[u];
                        }
                        if low[u] == disc[u] {
                            let mut comp = Vec::new();
                            while let Some(w) = scc_stack.pop() {
                                on_stack[w] = false;
                                comp.push(w);
                                if w == u {
                                    break;
                                }
                            }
                            if comp.len() > 1 {
                                let has_dom_header = comp.iter().any(|&h| {
                                    comp.iter().all(|&b| Self::dominates(&tree.idom, h, b))
                                });
                                if !has_dom_header {
                                    let mut mask = vec![false; n];
                                    for b in comp {
                                        mask[b] = true;
                                    }
                                    loops.push(LoopInfo {
                                        in_loop: mask,
                                        exit_branches: Vec::new(),
                                        always_divergent: true,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let is_u_at = |v: V, use_b: usize, uni: &[bool], loop_div_exit: &[bool]| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(src) => {
                    if !uni[src as usize] {
                        return false;
                    }
                    let def_b = def_block[src as usize];
                    if def_b == use_b || def_b == usize::MAX {
                        return true;
                    }
                    if use_b == usize::MAX {
                        return false;
                    }
                    !loops.iter().enumerate().any(|(li, lp)| {
                        loop_div_exit[li] && lp.in_loop[def_b] && !lp.in_loop[use_b]
                    })
                }
            }
        };

        let op_uniform = |id: u32, use_b: usize, uni: &[bool], loop_div_exit: &[bool]| -> bool {
            let is_u = |v: V| is_u_at(v, use_b, uni, loop_div_exit);
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c)
                            || self.wave_rlf_arg(*t) == Some(*f)
                            || self.wave_rlf_arg(*f) == Some(*t))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    let b = use_b;
                    if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
                        return false;
                    }
                    if !incoming
                        .iter()
                        .all(|&(v, pred)| is_u_at(v, pred, uni, loop_div_exit) && is_u(v))
                    {
                        return false;
                    }
                    let n_blocks = self.blocks.len();
                    let mut visited = vec![false; n_blocks];
                    let mut can_escape = vec![false; n_blocks];
                    let mut region = Vec::new();
                    let mut stack = Vec::new();
                    for &(_, pred) in incoming {
                        if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                            return false;
                        }
                        let stop = if Self::dominates(&tree.idom, b, pred) {
                            b
                        } else {
                            tree.idom[b]
                        };
                        for &u in &region {
                            visited[u] = false;
                            can_escape[u] = false;
                        }
                        region.clear();
                        stack.clear();
                        stack.push(pred);
                        visited[pred] = true;
                        region.push(pred);
                        while let Some(x) = stack.pop() {
                            if x == stop {
                                continue;
                            }
                            if x == 0 {
                                return false;
                            }
                            for &p in &tree.preds[x] {
                                if !visited[p] {
                                    visited[p] = true;
                                    region.push(p);
                                    stack.push(p);
                                }
                            }
                        }
                        let mut changed_esc = true;
                        while changed_esc {
                            changed_esc = false;
                            for &u in &region {
                                if u == pred || u == stop || can_escape[u] {
                                    continue;
                                }
                                let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                                    !visited[s]
                                        || (stop == b && s == stop)
                                        || (s != pred && s != stop && can_escape[s])
                                });
                                if escapes {
                                    can_escape[u] = true;
                                    changed_esc = true;
                                }
                            }
                        }
                        for &x in &region {
                            let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                                continue;
                            };
                            if is_u_at(c, x, uni, loop_div_exit) {
                                continue;
                            }
                            if x == pred || x == stop {
                                return false;
                            }
                            if !visited[t]
                                || !visited[f]
                                || (stop == b && (t == stop || f == stop))
                                || can_escape[t]
                                || can_escape[f]
                            {
                                return false;
                            }
                        }
                    }
                    true
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.is_raw_srv_load(id)
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(
                                    off,
                                    V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef)
                                ) || is_u(off)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };

        for id in 0..self.insts.len() as u32 {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Call(..)
            ) {
                uni[id as usize] = true;
            }
        }
        let mut loop_div_exit: Vec<bool> = loops.iter().map(|lp| lp.always_divergent).collect();
        loop {
            let mut changed = false;
            for (li, lp) in loops.iter().enumerate() {
                if !loop_div_exit[li]
                    && lp
                        .exit_branches
                        .iter()
                        .any(|&(xb, cond)| !is_u_at(cond, xb, &uni, &loop_div_exit))
                {
                    loop_div_exit[li] = true;
                    changed = true;
                }
            }
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, def_block[id as usize], &uni, &loop_div_exit)
                {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let div_exit_loops = loops
            .into_iter()
            .zip(loop_div_exit)
            .filter_map(|(lp, div)| div.then_some(lp.in_loop))
            .collect();
        WaveUniformity {
            uni,
            def_block,
            div_exit_loops,
        }
    }

    /// [`WAVE_OPT`]: eliminates `dx.op.waveReadLaneFirst.*(v)` when `v` is
    /// provably wave-uniform at the call's block, and clears `nonUniformIndex`
    /// on `dx.op.createHandleFromHeap` when its index is provably wave-uniform
    /// at that block and the handle does not escape a divergent-exit loop.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        if !self.funcs.iter().any(|f| {
            f.name.starts_with("dx.op.waveReadLaneFirst.")
                || f.name == "dx.op.createHandleFromHeap"
        }) {
            return false;
        }
        let uni = self.wave_uniformity();
        let mut users: Vec<Vec<(usize, u32)>> = vec![Vec::new(); self.insts.len()];
        if !uni.div_exit_loops.is_empty() {
            for (b, blk) in self.blocks.iter().enumerate() {
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            users[src as usize].push((b, id));
                        }
                    });
                }
            }
        }
        let handle_escapes_div_loop = |root_id: u32, def_b: usize| -> bool {
            if !uni.div_exit_loops.iter().any(|in_loop| in_loop[def_b]) {
                return false;
            }
            let mut work = vec![root_id];
            let mut seen = HashSet::new();
            seen.insert(root_id);
            while let Some(cur) = work.pop() {
                for &(use_b, user_id) in &users[cur as usize] {
                    if uni
                        .div_exit_loops
                        .iter()
                        .any(|in_loop| in_loop[def_b] && !in_loop[use_b])
                    {
                        return true;
                    }
                    if matches!(
                        &self.insts[user_id as usize].op,
                        Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.annotateHandle"
                    ) || matches!(
                        &self.insts[user_id as usize].op,
                        Op::Phi(..) | Op::Select(..)
                    ) {
                        if seen.insert(user_id) {
                            work.push(user_id);
                        }
                    }
                }
            }
            false
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut any_repl = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name.starts_with("dx.op.waveReadLaneFirst.")
                        && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
                        && let Some(&arg) = args.get(1)
                        && uni.is_uniform_at(arg, b)
                    {
                        repl[id as usize] = Some(arg);
                        any_repl = true;
                    } else if name == "dx.op.createHandleFromHeap"
                        && let Some(&idx) = args.get(1)
                        && let Some(&nu) = args.get(3)
                        && self.int_k(nu) == Some((1, 1))
                        && uni.is_uniform_at(idx, b)
                        && !handle_escapes_div_loop(id, b)
                    {
                        clear_nu.push(id as usize);
                    }
                }
            }
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }


    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let narrow = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.native_half |= narrow(inst.ty);
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let ty = self.type_of(v);
                    u.native_half |= narrow(ty);
                    u.int64 |= wide(ty);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

    fn float_bits_k(&self, v: V) -> Option<u32> {
        let V::Const(i) = v else { return None };
        let (_, Const::Float(bits)) = &self.consts[i as usize] else {
            return None;
        };
        Some(*bits)
    }

    fn float_k(&self, v: V) -> Option<f32> {
        self.float_bits_k(v).map(f32::from_bits)
    }

    /// [`FINITE_MUL`]: eliminates or narrows `v_mul_legacy_f32` zero-guards
    /// (`select(a == 0 || b == 0, +0.0, a * b)`) whenever sound float interval
    /// analysis proves `0 * Inf` / `0 * NaN` cannot occur and `-0.0` is either
    /// impossible or unobservable at every use (accounting for host FTZ).
    fn simplify_legacy_mul(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }

        #[derive(Clone, Copy)]
        struct FBound {
            lo: f32,
            hi: f32,
            no_nan: bool,
            /// Guaranteed not to hold `-0.0` (including after host FTZ).
            no_neg_zero: bool,
        }
        impl FBound {
            const UNKNOWN: Self = Self {
                lo: f32::NEG_INFINITY,
                hi: f32::INFINITY,
                no_nan: false,
                no_neg_zero: false,
            };
            fn exact_bits(bits: u32) -> Self {
                let x = f32::from_bits(bits);
                if x.is_nan() {
                    Self {
                        lo: f32::NEG_INFINITY,
                        hi: f32::INFINITY,
                        no_nan: false,
                        no_neg_zero: true,
                    }
                } else {
                    // Under host FTZ, negative subnormals can flush to `-0.0`.
                    let no_neg_zero =
                        bits != 0x8000_0000 && !(x < 0.0 && x > -f32::MIN_POSITIVE);
                    Self {
                        lo: x,
                        hi: x,
                        no_nan: true,
                        no_neg_zero,
                    }
                }
            }
            fn is_finite(self) -> bool {
                self.no_nan && self.lo.is_finite() && self.hi.is_finite()
            }
            fn is_nonzero(self) -> bool {
                // Require normal magnitude (`>= f32::MIN_POSITIVE`) so host FTZ
                // cannot flush the value to zero.
                self.no_nan && (self.lo >= f32::MIN_POSITIVE || self.hi <= -f32::MIN_POSITIVE)
            }
            fn can_be_pos_zero(self) -> bool {
                // Treat any subnormal (`|x| < f32::MIN_POSITIVE`) as possibly zero under FTZ.
                !self.no_nan || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE)
            }
            fn can_be_neg_zero(self) -> bool {
                !self.no_neg_zero
                    && (!self.no_nan
                        || (self.lo < f32::MIN_POSITIVE && self.hi > -f32::MIN_POSITIVE))
            }
            fn can_be_neg(self) -> bool {
                !self.no_nan || self.lo < 0.0 || self.can_be_neg_zero()
            }
            fn can_be_pos(self) -> bool {
                !self.no_nan || self.hi > 0.0 || self.can_be_pos_zero()
            }
            fn join(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                    no_nan: self.no_nan && other.no_nan,
                    no_neg_zero: self.no_neg_zero && other.no_neg_zero,
                }
            }
        }

        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut bounds = vec![FBound::UNKNOWN; n_insts];
        let mut computed = vec![false; n_insts];

        let is_float_ty = |m: &Self, ty: Ty| {
            matches!(m.types.get(ty.0 as usize), Some(TypeDef::Float))
        };
        let get_bound = |m: &Self, bounds: &[FBound], v: V| -> FBound {
            match v {
                V::Const(c) => match m.consts.get(c as usize).map(|x| &x.1) {
                    Some(Const::Float(bits)) => FBound::exact_bits(*bits),
                    _ => FBound::UNKNOWN,
                },
                V::Inst(i) => bounds[i as usize],
                _ => FBound::UNKNOWN,
            }
        };

        let mul_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let corners = [
                f64::from(a.lo) * f64::from(b.lo),
                f64::from(a.lo) * f64::from(b.hi),
                f64::from(a.hi) * f64::from(b.lo),
                f64::from(a.hi) * f64::from(b.hi),
            ];
            let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
            let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
            if lo.is_finite() && hi.is_finite() {
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (!a.can_be_neg() && !b.can_be_neg())
                    || (a.hi < 0.0 && b.hi < 0.0);
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let add_bound = |a: FBound, b: FBound| -> FBound {
            if !(a.is_finite() && b.is_finite()) {
                return FBound::UNKNOWN;
            }
            let lo = (f64::from(a.lo) + f64::from(b.lo)) as f32;
            let hi = (f64::from(a.hi) + f64::from(b.hi)) as f32;
            if lo.is_finite() && hi.is_finite() {
                // Under FTZ, a negative subnormal sum flushes to `-0.0`, so
                // `a.no_neg_zero || b.no_neg_zero` only prevents `-0.0` when
                // the result cannot be a negative subnormal (`lo >= 0.0`) or
                // is guaranteed normal nonzero.
                let no_neg_zero = lo >= f32::MIN_POSITIVE
                    || hi <= -f32::MIN_POSITIVE
                    || (lo >= 0.0 && (a.no_neg_zero || b.no_neg_zero));
                FBound { lo, hi, no_nan: true, no_neg_zero }
            } else {
                FBound::UNKNOWN
            }
        };

        let is_max_min_zero_fixup = |m: &Self, cond: V, t: V, f: V| -> Option<(bool, V, V)> {
            let V::Inst(fi) = f else { return None };
            let Op::Call(ff, ref fargs) = m.insts[fi as usize].op else {
                return None;
            };
            if fargs.len() != 3 || m.funcs[ff as usize].name != "dx.op.binary.f32" {
                return None;
            }
            let is_max = match m.int_k(fargs[0]) {
                Some((_, 35)) => true,
                Some((_, 36)) => false,
                _ => return None,
            };
            let t_ok = match t {
                V::Inst(ti) => matches!(m.insts[ti as usize].op, Op::Cast(Cast::Bitcast, _)),
                _ => matches!(m.float_bits_k(t), Some(0 | 0x8000_0000)),
            };
            if !t_ok {
                return None;
            }
            let V::Inst(ci) = cond else { return None };
            let Op::Cmp(pred::EQ, lhs, rhs) = m.insts[ci as usize].op else {
                return None;
            };
            let masked = if m.int_k(rhs) == Some((32, 0)) {
                lhs
            } else if m.int_k(lhs) == Some((32, 0)) {
                rhs
            } else {
                return None;
            };
            let V::Inst(mi) = masked else { return None };
            let Op::Bin(Bin::And, m1, m2) = m.insts[mi as usize].op else {
                return None;
            };
            let inner = if m.int_k(m2) == Some((32, 0x7FFF_FFFF)) {
                m1
            } else if m.int_k(m1) == Some((32, 0x7FFF_FFFF)) {
                m2
            } else {
                return None;
            };
            let matches_arg = |iv: V, fv: V| -> bool {
                if let (Some((32, ibits)), Some(fbits)) = (m.int_k(iv), m.float_bits_k(fv)) {
                    return ibits as u32 == fbits;
                }
                let V::Inst(bi) = iv else { return false };
                matches!(m.insts[bi as usize].op, Op::Cast(Cast::Bitcast, src) if src == fv)
            };
            let matched = if let V::Inst(oi) = inner
                && let Op::Bin(Bin::Or, ia, ib) = m.insts[oi as usize].op
            {
                (matches_arg(ia, fargs[1]) && matches_arg(ib, fargs[2]))
                    || (matches_arg(ia, fargs[2]) && matches_arg(ib, fargs[1]))
            } else {
                (matches_arg(inner, fargs[1]) && m.float_bits_k(fargs[2]) == Some(0))
                    || (matches_arg(inner, fargs[2]) && m.float_bits_k(fargs[1]) == Some(0))
            };
            if matched {
                Some((is_max, fargs[1], fargs[2]))
            } else {
                None
            }
        };

        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                let ty = self.insts[p as usize].ty;
                if is_float_ty(self, ty)
                    && let Op::Phi(ref inc) = self.insts[p as usize].op
                    && !inc.is_empty()
                {
                    let mut acc: Option<FBound> = None;
                    let mut all_ready = true;
                    for &(v, _) in inc {
                        if let V::Inst(vi) = v
                            && !computed[vi as usize]
                        {
                            all_ready = false;
                            break;
                        }
                        let vb = get_bound(self, &bounds, v);
                        acc = Some(match acc {
                            Some(cur) => cur.join(vb),
                            None => vb,
                        });
                    }
                    if all_ready && let Some(ab) = acc {
                        bounds[p as usize] = ab;
                    }
                }
                computed[p as usize] = true;
            }
            for &i in &self.blocks[b].body {
                let ty = self.insts[i as usize].ty;
                if is_float_ty(self, ty) {
                    let bnd = match &self.insts[i as usize].op {
                        Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if bits <= 64 => {
                                let hi = if bits == 64 {
                                    u64::MAX as f32
                                } else {
                                    ((1u64 << bits) - 1) as f32
                                };
                                FBound { lo: 0.0, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                            Some(bits) if (1..=64).contains(&bits) => {
                                let (lo, hi) = if bits == 64 {
                                    (i64::MIN as f32, i64::MAX as f32)
                                } else {
                                    (-(1i64 << (bits - 1)) as f32, ((1i64 << (bits - 1)) - 1) as f32)
                                };
                                FBound { lo, hi, no_nan: true, no_neg_zero: true }
                            }
                            _ => FBound::UNKNOWN,
                        },
                        Op::Bin(Bin::Add, a, b) => {
                            add_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::Sub, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            let neg_b = FBound {
                                lo: -bb.hi,
                                hi: -bb.lo,
                                no_nan: bb.no_nan,
                                no_neg_zero: bb.is_nonzero(),
                            };
                            if self.float_bits_k(*a) == Some(0x8000_0000) {
                                neg_b
                            } else {
                                add_bound(ba, neg_b)
                            }
                        }
                        Op::Bin(Bin::Mul, a, b) => {
                            mul_bound(get_bound(self, &bounds, *a), get_bound(self, &bounds, *b))
                        }
                        Op::Bin(Bin::SDiv, a, b) => {
                            let ba = get_bound(self, &bounds, *a);
                            let bb = get_bound(self, &bounds, *b);
                            if ba.is_finite() && bb.is_finite() && bb.is_nonzero() {
                                let corners = [
                                    f64::from(ba.lo) / f64::from(bb.lo),
                                    f64::from(ba.lo) / f64::from(bb.hi),
                                    f64::from(ba.hi) / f64::from(bb.lo),
                                    f64::from(ba.hi) / f64::from(bb.hi),
                                ];
                                let lo = corners.iter().copied().fold(f64::INFINITY, f64::min) as f32;
                                let hi = corners.iter().copied().fold(f64::NEG_INFINITY, f64::max) as f32;
                                if lo.is_finite() && hi.is_finite() {
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || hi <= -f32::MIN_POSITIVE
                                        || (!ba.can_be_neg() && bb.lo > 0.0);
                                    FBound { lo, hi, no_nan: true, no_neg_zero }
                                } else {
                                    FBound::UNKNOWN
                                }
                            } else {
                                FBound::UNKNOWN
                            }
                        }
                        Op::Select(cond, t, f) => {
                            if let Some((is_max, a, b)) = is_max_min_zero_fixup(self, *cond, *t, *f) {
                                let mut rb = get_bound(self, &bounds, *f);
                                let ba = get_bound(self, &bounds, a);
                                let bb = get_bound(self, &bounds, b);
                                rb.no_neg_zero = if is_max {
                                    rb.lo >= f32::MIN_POSITIVE
                                        || (ba.no_neg_zero && bb.no_neg_zero)
                                        || (ba.no_neg_zero && ba.lo >= 0.0)
                                        || (bb.no_neg_zero && bb.lo >= 0.0)
                                } else {
                                    rb.hi <= -f32::MIN_POSITIVE || (ba.no_neg_zero && bb.no_neg_zero)
                                };
                                rb
                            } else {
                                get_bound(self, &bounds, *t).join(get_bound(self, &bounds, *f))
                            }
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let op = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, op) {
                                ("dx.op.unary.f32", Some(7)) => {
                                    FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                }
                                ("dx.op.unary.f32", Some(6)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if !a.no_nan {
                                        FBound {
                                            lo: f32::NEG_INFINITY,
                                            hi: f32::INFINITY,
                                            no_nan: false,
                                            no_neg_zero: true,
                                        }
                                    } else if a.lo >= 0.0 {
                                        FBound { no_neg_zero: true, ..a }
                                    } else if a.hi <= 0.0 {
                                        FBound { lo: -a.hi, hi: -a.lo, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound {
                                            lo: 0.0,
                                            hi: (-a.lo).max(a.hi),
                                            no_nan: true,
                                            no_neg_zero: true,
                                        }
                                    }
                                }
                                ("dx.op.unary.f32", Some(12 | 13)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: -1.0, hi: 1.0, no_nan: true, no_neg_zero: false }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(21)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.hi <= 126.0 {
                                        let (lo, hi) = (a.lo.exp2(), a.hi.exp2());
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(22)) if args.len() == 2 => {
                                    if get_bound(self, &bounds, args[1]).is_finite() {
                                        FBound { lo: 0.0, hi: 1.0, no_nan: true, no_neg_zero: true }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(23)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = (a.lo.log2(), a.hi.log2());
                                        FBound {
                                            lo,
                                            hi,
                                            no_nan: true,
                                            no_neg_zero: lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(24)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= 0.0 {
                                        FBound {
                                            lo: a.lo.sqrt(),
                                            hi: a.hi.sqrt(),
                                            no_nan: true,
                                            no_neg_zero: a.no_neg_zero,
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(25)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() && a.lo >= f32::MIN_POSITIVE {
                                        let (lo, hi) = (1.0 / a.hi.sqrt(), 1.0 / a.lo.sqrt());
                                        if lo.is_finite() && hi.is_finite() {
                                            FBound { lo, hi, no_nan: true, no_neg_zero: true }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.unary.f32", Some(code @ 26..=29)) if args.len() == 2 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    if a.is_finite() {
                                        let (lo, hi) = (a.lo.floor(), a.hi.ceil());
                                        if lo.is_finite() && hi.is_finite() {
                                            let no_neg_zero = lo >= f32::MIN_POSITIVE
                                                || hi <= -f32::MIN_POSITIVE
                                                || (a.no_neg_zero && (code == 27 || a.lo >= 0.0));
                                            FBound { lo, hi, no_nan: true, no_neg_zero }
                                        } else {
                                            FBound::UNKNOWN
                                        }
                                    } else {
                                        FBound::UNKNOWN
                                    }
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let lo = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.lo.max(b.lo),
                                        (true, false) => a.lo,
                                        (false, true) => b.lo,
                                        (false, false) => f32::NEG_INFINITY,
                                    };
                                    let hi = a.hi.max(b.hi);
                                    let no_neg_zero = lo >= f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.binary.f32", Some(36)) if args.len() == 3 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let no_nan = a.no_nan || b.no_nan;
                                    let hi = match (a.no_nan, b.no_nan) {
                                        (true, true) => a.hi.min(b.hi),
                                        (true, false) => a.hi,
                                        (false, true) => b.hi,
                                        (false, false) => f32::INFINITY,
                                    };
                                    let lo = a.lo.min(b.lo);
                                    let no_neg_zero = hi <= -f32::MIN_POSITIVE
                                        || (a.no_neg_zero && b.no_neg_zero);
                                    FBound { lo, hi, no_nan, no_neg_zero }
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let a = get_bound(self, &bounds, args[1]);
                                    let b = get_bound(self, &bounds, args[2]);
                                    let c = get_bound(self, &bounds, args[3]);
                                    add_bound(mul_bound(a, b), c)
                                }
                                _ => FBound::UNKNOWN,
                            }
                        }
                        _ => FBound::UNKNOWN,
                    };
                    bounds[i as usize] = bnd;
                }
                computed[i as usize] = true;
            }
        }

        let mut has_use = vec![false; n_insts];
        let mut use_count = vec![0u32; n_insts];
        let mut all_nan_zero_sink = vec![true; n_insts];
        let mut all_neg_zero_insensitive = vec![true; n_insts];
        for b in 0..self.blocks.len() {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        use_count[s as usize] = use_count[s as usize].saturating_add(1);
                        all_nan_zero_sink[s as usize] = false;
                        all_neg_zero_insensitive[s as usize] = false;
                    }
                });
            }
            for &j in &self.blocks[b].body {
                let op = &self.insts[j as usize].op;
                let check_use = |target: u32| -> (bool, bool) {
                    match op {
                        Op::Cmp(p, _, _) if *p <= pred::TRUE => (false, true),
                        Op::Bin(Bin::Add, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let other = if *x == V::Inst(target) {
                                Some(*y)
                            } else if *y == V::Inst(target) {
                                Some(*x)
                            } else {
                                None
                            };
                            let nz = other.is_some_and(|o| {
                                o != V::Inst(target) && get_bound(self, &bounds, o).no_neg_zero
                            });
                            (false, nz)
                        }
                        Op::Bin(Bin::Sub, x, y) if is_float_ty(self, self.insts[j as usize].ty) => {
                            let nz = if *x == V::Inst(target) && *y != V::Inst(target) {
                                get_bound(self, &bounds, *y).is_nonzero()
                            } else if *y == V::Inst(target) && *x != V::Inst(target) {
                                get_bound(self, &bounds, *x).no_neg_zero
                            } else {
                                false
                            };
                            (false, nz)
                        }
                        Op::Call(f, args) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            let code = args.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                            match (name, code) {
                                ("dx.op.unary.f32", Some(7)) if args.len() == 2 => {
                                    let m = args[1] == V::Inst(target);
                                    (m, m)
                                }
                                ("dx.op.unary.f32", Some(6 | 12 | 21)) if args.len() == 2 => {
                                    (false, args[1] == V::Inst(target))
                                }
                                ("dx.op.binary.f32", Some(35)) if args.len() == 3 => {
                                    let other = if args[1] == V::Inst(target) {
                                        Some(args[2])
                                    } else if args[2] == V::Inst(target) {
                                        Some(args[1])
                                    } else {
                                        None
                                    };
                                    let pos = other.is_some_and(|o| {
                                        self.float_k(o)
                                            .is_some_and(|k| k.is_finite() && k >= f32::MIN_POSITIVE)
                                    });
                                    (pos, pos)
                                }
                                ("dx.op.tertiary.f32", Some(46)) if args.len() == 4 => {
                                    let nz = args[3] == V::Inst(target)
                                        && args[1] != V::Inst(target)
                                        && args[2] != V::Inst(target)
                                        && mul_bound(
                                            get_bound(self, &bounds, args[1]),
                                            get_bound(self, &bounds, args[2]),
                                        )
                                        .no_neg_zero;
                                    (false, nz)
                                }
                                _ => (false, false),
                            }
                        }
                        _ => (false, false),
                    }
                };
                for_each_operand(op, |v| {
                    if let V::Inst(s) = v {
                        has_use[s as usize] = true;
                        use_count[s as usize] = use_count[s as usize].saturating_add(1);
                        let (nan_sink, nz_insens) = check_use(s);
                        if !nan_sink {
                            all_nan_zero_sink[s as usize] = false;
                        }
                        if !nz_insens {
                            all_neg_zero_insensitive[s as usize] = false;
                        }
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(s), _, _)) = self.blocks[b].term {
                has_use[s as usize] = true;
                use_count[s as usize] = use_count[s as usize].saturating_add(1);
                all_nan_zero_sink[s as usize] = false;
                all_neg_zero_insensitive[s as usize] = false;
            }
        }

        let is_zero_f32 = |m: &Self, v: V| -> bool {
            m.float_k(v).is_some_and(|k| k == 0.0 && !k.is_nan())
        };
        let oeq_zero_of = |m: &Self, v: V| -> Option<V> {
            let V::Inst(ci) = v else { return None };
            let Op::Cmp(p, x, y) = m.insts[ci as usize].op else {
                return None;
            };
            if p != pred::OEQ {
                return None;
            }
            if is_zero_f32(m, y) {
                Some(x)
            } else if is_zero_f32(m, x) {
                Some(y)
            } else {
                None
            }
        };

        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let Op::Select(cond, t_v, f_v) = self.insts[i as usize].op else {
                    continue;
                };
                if !is_float_ty(self, self.insts[i as usize].ty)
                    || self.float_bits_k(t_v) != Some(0)
                {
                    continue;
                }
                let V::Inst(mi) = f_v else { continue };
                let Op::Bin(Bin::Mul, a, b_op) = self.insts[mi as usize].op else {
                    continue;
                };

                let strip_fabs = |m: &Self, v: V| -> V {
                    if let V::Inst(ui) = v
                        && let Op::Call(f, ref args) = m.insts[ui as usize].op
                        && m.funcs[f as usize].name == "dx.op.unary.f32"
                        && args.len() == 2
                        && m.int_k(args[0]) == Some((32, 6))
                    {
                        args[1]
                    } else {
                        v
                    }
                };
                enum GuardKind {
                    Both(V, V),
                    BothMin(u32, V),
                    SingleA,
                    SingleB,
                }
                let guard = if let Some(x) = oeq_zero_of(self, cond) {
                    if x == a {
                        Some(GuardKind::SingleA)
                    } else if x == b_op {
                        Some(GuardKind::SingleB)
                    } else if let V::Inst(ci) = cond
                        && let Op::Cmp(_, cx, cy) = self.insts[ci as usize].op
                        && let V::Inst(min_i) = x
                        && let Op::Call(f, ref args) = self.insts[min_i as usize].op
                        && self.funcs[f as usize].name == "dx.op.binary.f32"
                        && args.len() == 3
                        && self.int_k(args[0]) == Some((32, 36))
                    {
                        let zero_v = if cx == x { cy } else { cx };
                        let (u, v) = (strip_fabs(self, args[1]), strip_fabs(self, args[2]));
                        if (u == a && v == b_op) || (u == b_op && v == a) {
                            Some(GuardKind::BothMin(ci, zero_v))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else if let V::Inst(oi) = cond
                    && let Op::Bin(Bin::Or, c1, c2) = self.insts[oi as usize].op
                    && let (Some(x1), Some(x2)) = (oeq_zero_of(self, c1), oeq_zero_of(self, c2))
                {
                    if x1 == a && x2 == b_op {
                        Some(GuardKind::Both(c1, c2))
                    } else if x1 == b_op && x2 == a {
                        Some(GuardKind::Both(c2, c1))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some(guard) = guard else { continue };

                let ba = get_bound(self, &bounds, a);
                let bb = get_bound(self, &bounds, b_op);

                let nz_ok = has_use[i as usize] && all_neg_zero_insensitive[i as usize];
                let a_zero_neg_zero = !nz_ok
                    && ((ba.can_be_pos_zero() && bb.can_be_neg())
                        || (ba.can_be_neg_zero() && bb.can_be_pos()));
                let b_zero_neg_zero = !nz_ok
                    && ((bb.can_be_pos_zero() && ba.can_be_neg())
                        || (bb.can_be_neg_zero() && ba.can_be_pos()));

                let a_zero_danger = !ba.is_nonzero() && (!bb.is_finite() || a_zero_neg_zero);
                let b_zero_danger = !bb.is_nonzero() && (!ba.is_finite() || b_zero_neg_zero);
                let sink_safe = has_use[i as usize] && all_nan_zero_sink[i as usize];

                let fully_safe = sink_safe
                    || (!a_zero_danger && !b_zero_danger)
                    || matches!(guard, GuardKind::SingleA) && !a_zero_danger
                    || matches!(guard, GuardKind::SingleB) && !b_zero_danger;

                if fully_safe {
                    repl[i as usize] = Some(f_v);
                    changed = true;
                } else if let GuardKind::Both(cmp_a, cmp_b) = guard {
                    if !a_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_b, t_v, f_v);
                        changed = true;
                    } else if !b_zero_danger {
                        self.insts[i as usize].op = Op::Select(cmp_a, t_v, f_v);
                        changed = true;
                    }
                } else if let GuardKind::BothMin(ci, zero_v) = guard
                    && use_count[ci as usize] == 1
                {
                    if !a_zero_danger {
                        self.insts[ci as usize].op = Op::Cmp(pred::OEQ, b_op, zero_v);
                        changed = true;
                    } else if !b_zero_danger {
                        self.insts[ci as usize].op = Op::Cmp(pred::OEQ, a, zero_v);
                        changed = true;
                    }
                }
            }
        }

        if changed && repl.iter().any(Option::is_some) {
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    map_operands(&mut self.insts[p as usize].op, |v| resolve(&repl, v));
                }
                for &i in &self.blocks[b].body {
                    map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    self.blocks[b].term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
                self.blocks[b]
                    .body
                    .retain(|&i| repl[i as usize].is_none());
            }
        }

        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;
    #[cfg(windows)]
    use crate::emit::validator::Validator;

    struct OptGuard {
        prev_v2: Option<bool>,
        prev_fast: Option<bool>,
    }

    impl OptGuard {
        fn set(v2: bool, fast: bool) -> Self {
            Self {
                prev_v2: crate::emit::TEST_OPT_V2.replace(Some(v2)),
                prev_fast: crate::emit::TEST_FAST_LEGACY_MUL.replace(Some(fast)),
            }
        }
    }

    impl Drop for OptGuard {
        fn drop(&mut self) {
            crate::emit::TEST_OPT_V2.set(self.prev_v2);
            crate::emit::TEST_FAST_LEGACY_MUL.set(self.prev_fast);
        }
    }

    fn count_calls(m: &Module, prefix: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for blk in &m.blocks {
            for &id in &blk.body {
                if let Op::Call(f, _) = m.insts[id as usize].op
                    && m.funcs[f as usize].name.starts_with(prefix)
                {
                    out.push(id);
                }
            }
        }
        out
    }

    #[test]
    fn umin_elided_by_range_and_slot_shifts() {
        let build_shader = || {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let zero = s.m.i32(0);
            let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
            let sh_h = s.root_srv_handle(SLOT_SHIFTS);
            let u = s.m.undef(s.t.i32);
            let m1 = s.m.i8(1);
            let al4 = s.m.i32(4);
            let sh_ld = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[sh_h, zero, u, m1, al4],
            );
            let sh_f = s.m.extract(b, sh_ld, 0);
            let sh = s.m.cast(b, Cast::Bitcast, sh_f, s.t.i32);
            let b0 = s.m.i32(0x7FFF_FFB0);
            let clamped = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[tid, b0]);
            let biased = s.m.bin(b, Bin::Add, clamped, sh);
            let b1 = s.m.i32(0x7FFF_FFC0);
            let outer = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[biased, b1]);
            let uav = s.root_uav_handle(0);
            let ui = s.m.undef(s.t.i32);
            let void = s.t.void;
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[uav, zero, u, outer, ui, ui, ui, m1, al4],
            );
            s.m.terminate(b, Term::Ret);
            s
        };

        {
            let _g = OptGuard::set(true, false);
            let mut s = build_shader();
            s.m.optimise(ALL);
            let umins: Vec<_> = count_calls(&s.m, "dx.op.binary.i32")
                .into_iter()
                .filter(|&id| {
                    matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
                })
                .collect();
            assert_eq!(umins.len(), 1, "expected outer 0x7FFF_FFC0 UMin to be elided");
        }
        {
            let _g = OptGuard::set(false, false);
            let mut s = build_shader();
            s.m.optimise(ALL);
            let umins: Vec<_> = count_calls(&s.m, "dx.op.binary.i32")
                .into_iter()
                .filter(|&id| {
                    matches!(&s.m.insts[id as usize].op, Op::Call(_, args) if s.m.int_k(args[0]) == Some((32, 40)))
                })
                .collect();
            assert_eq!(umins.len(), 2, "expected outer 0x7FFF_FFC0 UMin to remain when opt_v2=false");
        }
    }

    #[test]
    fn const_table_load_folds_to_constant() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let arr_ty = s.m.array(4, s.t.i32);
        let vals = [s.m.i32(10), s.m.i32(20), s.m.i32(0x1234_5678), s.m.i32(40)];
        let agg = s.m.aggregate(arr_ty, &vals);
        let tbl = s.m.constant_global("tbl", agg);
        let idx2 = s.m.i32(2);
        let ptr = s.m.element(b, tbl, idx2);
        let loaded = s.m.load(b, ptr);
        let uav = s.root_uav_handle(0);
        let zero = s.m.i32(0);
        let ui = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, ui, loaded, ui, ui, ui, m1, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);
        for &id in &s.m.blocks[b].body {
            assert!(
                !matches!(s.m.insts[id as usize].op, Op::Load(..) | Op::Gep(..)),
                "unexpected remaining Load/Gep after const-table fold"
            );
        }
        assert!(s.m.globals.iter().all(|g| g.init.is_none()), "unused table should be dropped");
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 1);
        let Op::Call(_, args) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(args[4]), Some((32, 0x1234_5678)));
    }

    #[test]
    fn disjoint_loads_and_lds_store_forwarding() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let uav = s.root_uav_handle(0);
        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);

        let l1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x1 = s.m.extract(b, l1, 0);

        let lds_arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", lds_arr, 3);
        let ptr = s.m.element(b, lds, tid);
        s.m.store(b, ptr, tid);
        let lds_val = s.m.load(b, ptr);

        // LDS store must not invalidate res_read.
        let l2 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x2 = s.m.extract(b, l2, 0);

        // storeOutput must not invalidate either.
        let void = s.t.void;
        let col0 = s.m.i8(0);
        s.op(b, "storeOutput.f32", Attr::NoUnwind, void, 5, &[zero, zero, col0, x1]);
        let l3 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x3 = s.m.extract(b, l3, 0);

        // rawBufferStore invalidates res_read.
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, lds_val, u, u, u, m1, al4]);
        let l4 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m1, al4]);
        let x4 = s.m.extract(b, l4, 0);

        let s12 = s.m.bin(b, Bin::Add, x1, x2);
        let s34 = s.m.bin(b, Bin::Add, x3, x4);
        let sum = s.m.bin(b, Bin::Add, s12, s34);
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let raw_loads = count_calls(&s.m, "dx.op.rawBufferLoad.f32");
        assert_eq!(raw_loads.len(), 2, "expected 3 loads before store to merge into 1, plus 1 after store");
        for &id in &s.m.blocks[b].body {
            assert!(!matches!(s.m.insts[id as usize].op, Op::Load(..)), "LDS load should forward");
        }
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        assert_eq!(stores.len(), 2);
        let Op::Call(_, first_store) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(first_store[4], tid, "forwarded LDS store should feed tid directly");
    }

    #[test]
    fn float_neg_select_bitcast_and_cmp_select_fold() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let eight = s.m.i32(8);
        let twelve = s.m.i32(12);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);
        let cond = s.m.cmp(b, pred::EQ, tid, zero);
        let t = s.m.bool(true);
        let f = s.m.bool(false);
        let k1 = s.m.i32(1);
        let inv = s.m.bin(b, Bin::Xor, cond, t);

        let srv = s.root_srv_handle(1);
        let u = s.m.undef(s.t.i32);
        let m4 = s.m.i8(15);
        let al4 = s.m.i32(4);
        let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv, zero, u, m4, al4]);
        let fa = s.m.extract(b, ld, 0);
        let fb = s.m.extract(b, ld, 1);

        let nz = s.m.f32(0x8000_0000);
        let neg_b = s.m.bin(b, Bin::Sub, nz, fb);
        let sub_via_add = s.m.bin(b, Bin::Add, fa, neg_b);
        let neg_a = s.m.bin(b, Bin::Sub, nz, fa);
        let dneg_a = s.m.bin(b, Bin::Sub, nz, neg_a);

        let sel_swapped = s.m.select(b, inv, fa, fb);
        let sel_i1_inv = s.m.select(b, inv, t, f);
        let sel_one_zero = s.m.select(b, cond, k1, zero);
        let cmp_sel = s.m.cmp(b, pred::EQ, sel_one_zero, k1);
        let both_flags = s.m.bin(b, Bin::And, sel_i1_inv, cmp_sel);
        let bit_i = s.m.cast(b, Cast::ZExt, both_flags, s.t.i32);

        let fa_i = s.m.cast(b, Cast::Bitcast, fa, s.t.i32);
        let one_i = s.m.i32(1.0f32.to_bits());
        let sel_i = s.m.select(b, cond, fa_i, one_i);
        let uncast = s.m.cast(b, Cast::Bitcast, sel_i, s.t.f32);

        let fsum1 = s.m.bin(b, Bin::Add, sub_via_add, dneg_a);
        let fsum2 = s.m.bin(b, Bin::Add, sel_swapped, uncast);
        let fsum = s.m.bin(b, Bin::Add, fsum1, fsum2);
        let fbits = s.m.cast(b, Cast::Bitcast, fsum, s.t.i32);

        let k_hi = s.m.i32(0x0080_0000);
        let k_shi = s.m.i32(0x8000_0001);
        let fhi = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 33, &[k_hi]);
        let fshi = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 34, &[k_shi]);
        let fhi0 = s.op(b, "unaryBits.i32", Attr::ReadNone, s.t.i32, 33, &[zero]);

        let uav = s.root_uav_handle(0);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, u, fbits, bit_i, fhi, fshi, m4, al4],
        );
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, four, u, fhi0, zero, eight, twelve, m4, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        assert!(count_calls(&s.m, "dx.op.unaryBits.i32").is_empty());
        let float_neg_or_sub = s
            .m
            .blocks[b]
            .body
            .iter()
            .filter(|&&id| matches!(s.m.insts[id as usize].op, Op::Bin(Bin::Sub, ..)))
            .count();
        assert_eq!(float_neg_or_sub, 1, "only single fsub(fa, fb) should remain");
        for &id in &s.m.blocks[b].body {
            if let Op::Select(c, t, _) = s.m.insts[id as usize].op
                && s.m.int_bits(s.m.type_of(t)).is_none()
            {
                assert_eq!(c, cond, "Select(Xor(cond, true), ...) should swap condition to cond");
            }
            if let Op::Cast(Cast::Bitcast, inner) = s.m.insts[id as usize].op {
                assert_ne!(inner, sel_i, "Bitcast(Select(...)) should push down");
            }
        }
        let stores = count_calls(&s.m, "dx.op.rawBufferStore.i32");
        let Op::Call(_, s0) = &s.m.insts[stores[0] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(s0[6]), Some((32, 8)));
        assert_eq!(s.m.int_k(s0[7]), Some((32, 1)));
        let Op::Call(_, s1) = &s.m.insts[stores[1] as usize].op else {
            unreachable!();
        };
        assert_eq!(s.m.int_k(s1[4]), Some((32, u64::from(u32::MAX))));
    }

    #[test]
    fn vectorize_raw_loads_coalesces_const_and_aligned_and_skips_unsafe() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let four = s.m.i32(4);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let tid = s.op(b, "threadId.i32", Attr::ReadNone, s.t.i32, 93, &[zero]);

        let uav = s.root_uav_handle(0);
        let srv1 = s.root_srv_handle(1);
        let srv2 = s.root_srv_handle(2);
        let srv3 = s.root_srv_handle(3);
        let srv4 = s.root_srv_handle(4);
        let srv5 = s.root_srv_handle(5);

        // Positive 1: 4 const-offset loads [0, 4, 8, 12] across an LDS store -> mask=15.
        let lds_arr = s.m.array(4, s.t.i32);
        let lds = s.m.global("lds", lds_arr, 3);
        let c_offs = [0u32, 4, 8, 12];
        let mut pos1_vals = Vec::new();
        for (idx, &k) in c_offs.iter().enumerate() {
            let ko = s.m.i32(k);
            let ld = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv1, ko, u, m1, al4]);
            pos1_vals.push(s.m.extract(b, ld, 0));
            if idx == 1 {
                let lp = s.m.element(b, lds, zero);
                s.m.store(b, lp, tid);
            }
        }

        // Positive 2: 2 dynamic aligned loads Or(Shl(tid, 4), 0/4) -> mask=3.
        let base_shl = s.m.bin(b, Bin::Shl, tid, four);
        let o0 = s.m.bin(b, Bin::Or, base_shl, zero);
        let o4 = s.m.bin(b, Bin::Or, base_shl, four);
        let la0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv2, o0, u, m1, al4]);
        let la1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv2, o4, u, m1, al4]);
        let va0 = s.m.extract(b, la0, 0);
        let va1 = s.m.extract(b, la1, 0);

        // Negative 1: unaligned dynamic loads tid + 0 / tid + 4 (unbounded) -> stay 2 scalar loads.
        let u4 = s.m.bin(b, Bin::Add, tid, four);
        let lu0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv3, tid, u, m1, al4]);
        let lu1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv3, u4, u, m1, al4]);
        let vu0 = s.m.extract(b, lu0, 0);
        let vu1 = s.m.extract(b, lu1, 0);

        // Negative 2: const-offset loads [100, 104] separated by rawBufferStore -> stay 2 scalar loads.
        let c100 = s.m.i32(100);
        let c104 = s.m.i32(104);
        let ls0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv4, c100, u, m1, al4]);
        let vs0 = s.m.extract(b, ls0, 0);
        let void = s.t.void;
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, four, u, tid, u, u, u, m1, al4]);
        let ls1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv4, c104, u, m1, al4]);
        let vs1 = s.m.extract(b, ls1, 0);

        // Negative 3: off0 defined after earliest_load (bounded dynamic base, valid no-wrap) -> skipped.
        let kff = s.m.i32(0xFF);
        let tid_b = s.m.bin(b, Bin::And, tid, kff);
        let k200 = s.m.i32(200);
        let k204 = s.m.i32(204);
        let off_late_base = s.m.bin(b, Bin::Add, tid_b, k204);
        let ld1 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv5, off_late_base, u, m1, al4]);
        let off0_late = s.m.bin(b, Bin::Add, tid_b, k200);
        let ld0 = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[srv5, off0_late, u, m1, al4]);
        let vd0 = s.m.extract(b, ld0, 0);
        let vd1 = s.m.extract(b, ld1, 0);

        let all_f = [
            pos1_vals[0], pos1_vals[1], pos1_vals[2], pos1_vals[3], va0, va1, vu0, vu1, vs0, vs1,
            vd0, vd1,
        ];
        let mut sum = all_f[0];
        for &fv in &all_f[1..] {
            sum = s.m.bin(b, Bin::Add, sum, fv);
        }
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, zero, u, bits, u, u, u, m1, al4]);
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let masks_for = |h: V| -> Vec<u64> {
            count_calls(&s.m, "dx.op.rawBufferLoad.f32")
                .into_iter()
                .filter_map(|id| match &s.m.insts[id as usize].op {
                    Op::Call(_, args) if args[1] == h => s.m.int_k(args[4]).map(|(_, k)| k),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(masks_for(srv1), vec![15]);
        assert_eq!(masks_for(srv2), vec![3]);
        assert_eq!(masks_for(srv3), vec![1, 1]);
        assert_eq!(masks_for(srv4), vec![1, 1]);
        // `WIDE` safely synthesizes `tid_b + 200` before `ld1` (`tid_b <= 255` dominates `ld1`).
        assert_eq!(masks_for(srv5), vec![3]);

        #[cfg(windows)]
        if let Some(path) = Validator::default_path()
            && let Ok(mut val) = Validator::load(Some(&path))
        {
            let mut dxil = s.finish();
            if let Err(err) = val.validate(&mut dxil) {
                panic!("dxil.dll rejected vectorized loads: {err}");
            }
        }
    }

    /// A constant view is read through a CBV handle (annotate kind 13), and
    /// its dwords that lie together coalesce into one wide load, as an SRV's
    /// do.
    #[test]
    fn vectorize_raw_loads_coalesces_constant_view_reads() {
        let _g = OptGuard::set(true, false);
        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b = s.entry;
        let zero = s.m.i32(0);
        let u = s.m.undef(s.t.i32);
        let m1 = s.m.i8(1);
        let al4 = s.m.i32(4);
        let cbv = s.root_cbv_handle(0);
        let uav = s.root_uav_handle(0);

        let mut vals = Vec::new();
        for k in [0u32, 4, 8, 12] {
            let ko = s.m.i32(k);
            let ld = s.op(
                b,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[cbv, ko, u, m1, al4],
            );
            vals.push(s.m.extract(b, ld, 0));
        }
        let mut sum = vals[0];
        for &v in &vals[1..] {
            sum = s.m.bin(b, Bin::Add, sum, v);
        }
        let bits = s.m.cast(b, Cast::Bitcast, sum, s.t.i32);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, zero, u, bits, u, u, u, m1, al4],
        );
        s.m.terminate(b, Term::Ret);
        s.m.optimise(ALL);

        let loads: Vec<(u64, u64)> = count_calls(&s.m, "dx.op.rawBufferLoad.f32")
            .into_iter()
            .filter_map(|id| match &s.m.insts[id as usize].op {
                Op::Call(_, args) if args[1] == cbv => {
                    Some((s.m.int_k(args[2])?.1, s.m.int_k(args[4])?.1))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            loads,
            vec![(0, 15)],
            "a constant view's four dwords coalesce into one wide load"
        );
    }
}

#[cfg(test)]
mod hoist_tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Bin, Term, pred};

    #[test]
    fn hoist_loops_does_not_speculate_heap_handles_from_conditional_blocks() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i8_ptr = m.ptr(i8t);
        let handle_ty = m.ty(TypeDef::Struct(Some("dx.types.Handle".into()), vec![i8_ptr]));
        let pre = m.new_block();
        let header = m.new_block();
        let guarded = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();

        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let tid_fn = m.function("dx.op.threadId.i32", tid_ty, Some(Attr::ReadNone), false);
        let zero = m.i32(0);
        let one = m.i32(1);
        let op_tid = m.i32(93);
        let op_heap = m.i32(218);
        let b_false = m.bool(false);
        let idx = m.call(pre, tid_fn, vec![op_tid, zero]);
        let cond = m.cmp(pre, pred::NE, idx, zero);
        m.terminate(pre, Term::Br(header));

        // Header: unconditional handle (safe to hoist) + branch into guarded block.
        let h_header = m.call(header, f_heap, vec![op_heap, zero, b_false, b_false]);
        m.terminate(header, Term::CondBr(cond, guarded, latch));

        // Guarded block (`b != header`): handle with loop-invariant `idx` that may be
        // invalid when `cond` is false — MUST NOT be hoisted into `pre`.
        let h_guarded = m.call(guarded, f_heap, vec![op_heap, idx, b_false, b_false]);
        let pure_math = m.bin(guarded, Bin::Add, idx, one);
        m.terminate(guarded, Term::Br(latch));

        m.terminate(latch, Term::CondBr(cond, header, exit));
        m.terminate(exit, Term::Ret);

        let changed = m.hoist_loops(FIXED);
        assert!(changed);
        let V::Inst(h_hdr_id) = h_header else { panic!() };
        let V::Inst(h_grd_id) = h_guarded else { panic!() };
        let V::Inst(math_id) = pure_math else { panic!() };
        assert!(m.blocks[pre].body.contains(&h_hdr_id), "header handle should hoist to preheader");
        assert!(m.blocks[pre].body.contains(&math_id), "pure ALU should hoist to preheader");
        assert!(
            !m.blocks[pre].body.contains(&h_grd_id) && m.blocks[guarded].body.contains(&h_grd_id),
            "conditional createHandleFromHeap must NOT be hoisted speculatively out of guarded block"
        );
    }

    struct Kit {
        m: Module,
        b: usize,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            reads,
            writes,
        }
    }

    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn simplify_cfg_coalesces_chains_dead_diamonds_and_unlocks_cross_block_loads() {
        // 1. Chain `entry -> b1 -> b2` with chained single-pred phis and duplicate
        //    shared loads after an LDS store: coalescing into `entry` unlocks
        //    within-block `LOADS` reuse across the former block boundary.
        let mut k = kit();
        let i32t = k.m.int(32);
        let arr = k.m.array(4, i32t);
        let lds = k.m.global("lds", arr, 3);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let (b1, b2) = (k.m.new_block(), k.m.new_block());

        let ptr0 = k.m.element(k.b, lds, k0);
        let ld0 = k.m.load(k.b, ptr0);
        k.m.store(k.b, ptr0, ld0);
        k.m.terminate(k.b, Term::Br(b1));

        let p1 = k.m.phi(b1, i32t);
        k.m.set_phi(p1, vec![(ld0, k.b)]);
        let ld1 = k.m.load(b1, ptr0);
        k.m.terminate(b1, Term::Br(b2));

        let p2 = k.m.phi(b2, i32t);
        k.m.set_phi(p2, vec![(p1, b1)]);
        let ld2 = k.m.load(b2, ptr0);
        let sum = k.m.bin(b2, Bin::Add, p2, ld1);
        let sum2 = k.m.bin(b2, Bin::Add, sum, ld2);
        k.m.call(b2, k.writes, vec![sum2, k1]);
        k.m.terminate(b2, Term::Ret);

        k.m.optimise(FOLD | REUSE | LOADS | DEAD);
        let reached = k.m.reached();
        assert_eq!(reached.iter().filter(|&&r| r).count(), 1);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        let load_count = k.m.blocks[k.b]
            .body
            .iter()
            .filter(|&&id| matches!(k.m.insts[id as usize].op, Op::Load(_)))
            .count();
        assert!(load_count <= 2, "cross-block duplicate LDS load after store must reuse (got {load_count})");
        k.m.write();

        // 2. Empty dead diamond collapses completely into a single straight-line block.
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (one, two) = (m.i32(1), m.i32(2));
        let x = m.call(b, reads, vec![one, one]);
        let y = m.call(b, reads, vec![two, two]);
        let c = m.cmp(b, pred::IULT, x, y);
        let (then, other, join) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(c, then, other));
        let _dead_then = m.bin(then, Bin::Add, x, y);
        let _dead_other = m.bin(other, Bin::Xor, x, y);
        m.terminate(then, Term::Br(join));
        m.terminate(other, Term::Br(join));
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (x, other)]);
        m.call(join, writes, vec![p, y]);
        m.terminate(join, Term::Ret);
        m.optimise(ALL);
        assert_eq!(m.reached().iter().filter(|&&r| r).count(), 1);
        assert!(matches!(m.blocks[b].term, Some(Term::Ret)));
        assert_eq!(stores(&m, b), [[x, y]]);
        m.write();

        // 3. Negative controls: live loop header and degenerate dead phi cycle.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let (head, pre, dead_cyc, exit) =
            (k.m.new_block(), k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::Br(head));
        let iv = k.m.phi(head, i32t);
        let next = k.m.bin(head, Bin::Add, iv, k1);
        let more = k.m.cmp(head, pred::IULT, next, k4);
        k.m.terminate(head, Term::CondBr(more, head, pre));
        k.m.set_phi(iv, vec![(k0, k.b), (next, head)]);
        k.m.call(pre, k.writes, vec![next, k0]);
        k.m.terminate(pre, Term::Br(dead_cyc));
        let ca = k.m.phi(dead_cyc, i32t);
        let cb = k.m.phi(dead_cyc, i32t);
        k.m.set_phi(ca, vec![(cb, pre)]);
        k.m.set_phi(cb, vec![(ca, pre)]);
        k.m.call(dead_cyc, k.writes, vec![next, k1]);
        k.m.terminate(dead_cyc, Term::Br(exit));
        k.m.terminate(exit, Term::Ret);
        // Without DEAD first, dead phi cycle prevents merging `dead_cyc` into `pre`.
        k.m.optimise(FOLD);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Br(t)) if t == dead_cyc));
        assert!(!k.m.blocks[dead_cyc].phis.is_empty());
        k.m.write();
        // With FULL passes, `drop_dead_insts` clears the dead cycle and coalesces cleanly.
        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[pre].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, pre), [[next, k0], [next, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_resolves_descending_block_phi_chain() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x_val = k.m.call(k.b, k.reads, vec![one, one]);
        let y_val = k.m.call(k.b, k.reads, vec![two, two]);
        let cond = k.m.cmp(k.b, pred::IULT, x_val, y_val);
        // Blocks in non-topological index order: chain `x(3) -> a(1) -> b(2)`.
        let a = k.m.new_block(); // 1
        let b = k.m.new_block(); // 2
        let x = k.m.new_block(); // 3
        let alt = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(cond, x, alt));
        k.m.call(alt, k.writes, vec![y_val, one]);
        k.m.terminate(alt, Term::Ret);

        // Allocate `p_b` before `p_a` so `p_b < p_a` in `insts`.
        let p_b = k.m.phi(b, i32t);
        let p_a = k.m.phi(a, i32t);
        k.m.set_phi(p_a, vec![(x_val, x)]);
        k.m.set_phi(p_b, vec![(p_a, a)]);

        k.m.terminate(x, Term::Br(a));
        k.m.terminate(a, Term::Br(b));
        k.m.call(b, k.writes, vec![p_b, two]);
        k.m.terminate(b, Term::Ret);

        k.m.optimise(FOLD | DEAD);
        let reached = k.m.reached();
        assert!(!reached[a] && !reached[b], "a and b must coalesce into x");
        assert!(reached[x]);
        assert!(matches!(k.m.blocks[x].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, x), [[x_val, two]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_prune_then_coalesce_resolves_phi_via_repl() {
        // Exercises `prune()` -> `simplify_cfg` coalesce `repl` rewriting in one round.
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let true_k = k.m.bool(true);
        // Descending block indices: exit(3) -> alt(2) -> join `j`(1), dead `o`(4).
        let j = k.m.new_block(); // 1
        let alt = k.m.new_block(); // 2
        let exit = k.m.new_block(); // 3
        let o = k.m.new_block(); // 4
        k.m.terminate(k.b, Term::CondBr(true_k, j, o));
        k.m.terminate(o, Term::Br(j));

        let phi = k.m.phi(j, i32t);
        k.m.set_phi(phi, vec![(v1, k.b), (v2, o)]);
        let cond_in = k.m.call(k.b, k.reads, vec![k2, k2]);
        let c = k.m.cmp(j, pred::IULT, phi, cond_in);
        k.m.terminate(j, Term::CondBr(c, exit, alt));

        k.m.call(alt, k.writes, vec![phi, k2]);
        k.m.terminate(alt, Term::Br(exit));
        let succ_phi = k.m.phi(exit, i32t);
        k.m.set_phi(succ_phi, vec![(phi, j), (k0, alt)]);
        k.m.call(exit, k.writes, vec![succ_phi, k1]);
        k.m.terminate(exit, Term::Ret);

        // Run `prune` + `simplify_cfg` directly (no `merge` beforehand) so `repl` fires.
        assert!(k.m.prune());
        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[j] && !reached[o], "j must coalesce into entry after prune");
        let Some(Term::CondBr(term_c, _, _)) = k.m.blocks[k.b].term else {
            panic!("expected CondBr in entry");
        };
        let &Op::Cmp(_, ca, _) = &k.m.insts[match term_c {
            V::Inst(id) => id as usize,
            _ => panic!("expected cmp inst as condition"),
        }]
        .op
        else {
            panic!("expected cmp op");
        };
        assert_eq!(ca, v1, "cmp operand must resolve through repl to v1");
        assert_eq!(stores(&k.m, alt), [[v1, k2]], "store operand must resolve to v1");
        let Op::Phi(inc) = &k.m.insts[match succ_phi {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi inst"),
        }]
        .op
        else {
            panic!("expected phi");
        };
        assert_eq!(inc, &[(v1, k.b), (k0, alt)], "successor phi must rewrite operand and block");
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_agreeing_phis_folds() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k2) = (k.m.i32(0), k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let z = k.m.new_block();
        let t = k.m.new_block();
        let br_c = k.m.cmp(b, pred::IULT, y, k2);
        k.m.terminate(k.b, Term::CondBr(cond, b, z));
        k.m.terminate(b, Term::CondBr(br_c, t, t));
        k.m.terminate(z, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (x, b), (y, z)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(x, b), (y, z)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_same_target_disagreeing_phis_kept() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let b = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.terminate(b, Term::CondBr(cond, t, t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(x, b), (y, b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, c)) if a == t && c == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc.len(), 2);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_condbr_self_loop_same_target() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let b = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b));
        k.m.call(b, k.writes, vec![x, k0]);
        k.m.terminate(b, Term::CondBr(cond, b, b));

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[k.b] && reached[b], "loop entry k.b and self-loop b remain distinct");
        assert!(matches!(k.m.blocks[b].term, Some(Term::Br(dst)) if dst == b));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_thread_into_existing_pred_target_phi_free() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let y = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, x, y);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k1]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(!reached[e] && !reached[t]);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[x, k1]]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_thread_into_phi_target() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let v1 = k.m.call(k.b, k.reads, vec![k0, k0]);
        let v2 = k.m.call(k.b, k.reads, vec![k1, k1]);
        let cond = k.m.cmp(k.b, pred::IULT, v1, v2);
        let e = k.m.new_block();
        let t = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e, t));
        k.m.terminate(e, Term::Br(t));
        let p = k.m.phi(t, i32t);
        k.m.set_phi(p, vec![(v1, e), (v2, k.b)]);
        k.m.call(t, k.writes, vec![p, k0]);
        k.m.terminate(t, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[e] && reached[t], "empty edge block e must stay for t's phi");
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::CondBr(_, a, b)) if a == e && b == t));
        let Op::Phi(inc) = &k.m.insts[match p {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(v1, e), (v2, k.b)]);
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_cycle_terminates() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cond = k.m.cmp(k.b, pred::IULT, x, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cond, e1, exit));
        k.m.terminate(e1, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.call(exit, k.writes, vec![x, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        let live_empty: Vec<usize> = [e1, e2].into_iter().filter(|&b| reached[b]).collect();
        assert_eq!(live_empty.len(), 1, "cycle collapses to a single self-loop block");
        let rep = live_empty[0];
        assert!(matches!(k.m.blocks[rep].term, Some(Term::Br(dst)) if dst == rep));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_trampoline_chain_descending_indices() {
        let mut k = kit();
        let (k0, k1, k2, k3, k4, k5) = (
            k.m.i32(0),
            k.m.i32(1),
            k.m.i32(2),
            k.m.i32(3),
            k.m.i32(4),
            k.m.i32(5),
        );
        let x = k.m.call(k.b, k.reads, vec![k0, k0]);
        let c0 = k.m.cmp(k.b, pred::IULT, x, k1);
        let c1 = k.m.cmp(k.b, pred::IULT, x, k2);
        let c2 = k.m.cmp(k.b, pred::IULT, x, k3);
        let c3 = k.m.cmp(k.b, pred::IULT, x, k4);
        let c4 = k.m.cmp(k.b, pred::IULT, x, k5);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let e3 = k.m.new_block();
        let t = k.m.new_block();
        let p0 = k.m.new_block();
        let p1 = k.m.new_block();
        let p2 = k.m.new_block();
        let p3 = k.m.new_block();
        let p4 = k.m.new_block();
        // Every node in `e3 -> e2 -> e1 -> t` has `pred_count >= 2` (e3: 3, e2: 2, e1: 2, t: 2),
        // blocking Step 2 coalescing so Step 3 threads `p4`, folds `p0`/`p2`, and reaps `e3 -> e2 -> e1`.
        k.m.terminate(k.b, Term::CondBr(c0, p0, p1));
        k.m.call(p0, k.writes, vec![x, k0]);
        k.m.terminate(p0, Term::CondBr(c1, e3, e2));
        k.m.call(p1, k.writes, vec![x, k1]);
        k.m.terminate(p1, Term::CondBr(c2, p2, p3));
        k.m.call(p2, k.writes, vec![x, k2]);
        k.m.terminate(p2, Term::CondBr(c3, e3, e1));
        k.m.call(p3, k.writes, vec![x, k3]);
        k.m.terminate(p3, Term::CondBr(c4, p4, t));
        k.m.call(p4, k.writes, vec![x, k4]);
        k.m.terminate(p4, Term::Br(e3));
        k.m.terminate(e3, Term::Br(e2));
        k.m.terminate(e2, Term::Br(e1));
        k.m.terminate(e1, Term::Br(t));
        k.m.call(t, k.writes, vec![x, k0]);
        k.m.terminate(t, Term::Ret);

        assert!(k.m.simplify_cfg(None));
        let reached = k.m.reached();
        assert!(!reached[e3] && !reached[e2] && !reached[e1] && reached[t]);
        assert!(matches!(k.m.blocks[p0].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p2].term, Some(Term::Br(dst)) if dst == t));
        assert!(matches!(k.m.blocks[p4].term, Some(Term::Br(dst)) if dst == t));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_latch_into_header_self_loop() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h = k.m.new_block();
        let l = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h));
        let iv = k.m.phi(h, i32t);
        k.m.terminate(h, Term::Br(l));
        let next = k.m.bin(l, Bin::Add, iv, k1);
        let c = k.m.cmp(l, pred::IULT, next, k4);
        k.m.terminate(l, Term::CondBr(c, h, exit));
        k.m.set_phi(iv, vec![(k0, k.b), (next, l)]);
        k.m.call(exit, k.writes, vec![next, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[h] && !reached[l], "latch l must coalesce into h");
        let Op::Phi(inc) = &k.m.insts[match iv {
            V::Inst(id) => id as usize,
            _ => panic!("expected phi"),
        }]
        .op
        else {
            panic!("expected phi op");
        };
        assert_eq!(inc, &[(k0, k.b), (next, h)]);
        k.m.single_latches();
        k.m.write();
    }

    #[test]
    fn simplify_cfg_ignores_unreachable_preds_fold_only_and_dead() {
        for passes in [FOLD, ALL] {
            let mut k = kit();
            let i32t = k.m.int(32);
            let (k0, k1) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(k.b, k.reads, vec![k0, k0]);
            let c = k.m.cmp(k.b, pred::IULT, x, k1);
            let b = k.m.new_block();
            let u1 = k.m.new_block();
            let u2 = k.m.new_block();
            k.m.terminate(k.b, Term::Br(b));
            let p = k.m.phi(b, i32t);
            k.m.set_phi(p, vec![(x, k.b)]);
            k.m.call(b, k.writes, vec![p, k0]);
            k.m.terminate(b, Term::Ret);
            // Unreachable cycle referencing `p` and branching into `b`.
            let bt = k.m.bool(true);
            let uc = k.m.bin(u1, Bin::Xor, c, bt);
            let _ = k.m.bin(u1, Bin::Add, p, k1);
            k.m.terminate(u1, Term::CondBr(uc, u2, b));
            k.m.terminate(u2, Term::Br(u1));

            k.m.optimise(passes);
            k.m.write();
        }
    }

    #[test]
    fn simplify_cfg_preserves_dedicated_loop_exit() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let init_v = k.m.call(k.b, k.reads, vec![k0, k0]);
        let init_c = k.m.cmp(k.b, pred::IULT, init_v, k4);
        let h = k.m.new_block();
        let exit_edge = k.m.new_block();
        let other_arm = k.m.new_block();
        let multi_exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(init_c, h, other_arm));
        let iv = k.m.phi(h, i32t);
        let next = k.m.bin(h, Bin::Add, iv, k1);
        let cont = k.m.cmp(h, pred::IULT, next, k4);
        k.m.terminate(h, Term::CondBr(cont, h, exit_edge));
        k.m.set_phi(iv, vec![(k0, k.b), (next, h)]);
        k.m.terminate(exit_edge, Term::Br(multi_exit));
        k.m.call(other_arm, k.writes, vec![init_v, k1]);
        k.m.terminate(other_arm, Term::Br(multi_exit));
        k.m.call(multi_exit, k.writes, vec![init_v, k0]);
        k.m.terminate(multi_exit, Term::Ret);

        k.m.optimise(ALL);
        let reached = k.m.reached();
        assert!(reached[exit_edge], "dedicated loop exit edge must be preserved");
        assert!(matches!(k.m.blocks[h].term, Some(Term::CondBr(_, back, ex)) if back == h && ex == exit_edge));
        k.m.write();
    }

    #[test]
    fn simplify_cfg_no_shared_latch_created() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let (k0, k1, k4) = (k.m.i32(0), k.m.i32(1), k.m.i32(4));
        let h_out = k.m.new_block();
        let h_in = k.m.new_block();
        let l_out = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::Br(h_out));

        let iv_out = k.m.phi(h_out, i32t);
        let next_out = k.m.bin(h_out, Bin::Add, iv_out, k1);
        let cond_out = k.m.cmp(h_out, pred::IULT, next_out, k4);
        k.m.terminate(h_out, Term::CondBr(cond_out, h_in, exit));
        k.m.set_phi(iv_out, vec![(k0, k.b), (next_out, l_out)]);

        let iv_in = k.m.phi(h_in, i32t);
        let next_in = k.m.bin(h_in, Bin::Add, iv_in, k1);
        let cond_in = k.m.cmp(h_in, pred::IULT, next_in, k4);
        k.m.call(h_in, k.writes, vec![iv_in, iv_out]);
        k.m.terminate(h_in, Term::CondBr(cond_in, h_in, l_out));
        k.m.set_phi(iv_in, vec![(k0, h_out), (next_in, h_in)]);

        k.m.terminate(l_out, Term::Br(h_out));
        k.m.call(exit, k.writes, vec![next_out, k0]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        k.m.single_latches();
        let reached = k.m.reached();
        // Ensure no single block branches back to both h_out and h_in.
        for (b, blk) in k.m.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            if let Some(Term::CondBr(_, t, f)) = blk.term {
                assert!(
                    !((t == h_in && f == h_out) || (t == h_out && f == h_in)),
                    "block {b} must not share a latch for both loops"
                );
            }
        }
        k.m.write();
    }

    #[test]
    fn optimise_final_dce_runs_after_last_cfg_change() {
        let mut k = kit();
        let (k0, k1) = (k.m.i32(0), k.m.i32(1));
        let dead_arg = k.m.call(k.b, k.reads, vec![k0, k0]);
        let cmp = k.m.cmp(k.b, pred::IULT, dead_arg, k1);
        let e1 = k.m.new_block();
        let e2 = k.m.new_block();
        let exit = k.m.new_block();
        k.m.terminate(k.b, Term::CondBr(cmp, e1, e2));
        k.m.terminate(e1, Term::Br(exit));
        k.m.terminate(e2, Term::Br(exit));
        k.m.call(exit, k.writes, vec![k0, k1]);
        k.m.terminate(exit, Term::Ret);

        k.m.optimise(ALL);
        assert!(matches!(k.m.blocks[k.b].term, Some(Term::Ret)));
        assert_eq!(stores(&k.m, k.b), [[k0, k1]]);
        assert!(
            !k.m.funcs.iter().any(|f| f.name == "dx.op.bufferLoad.i32"),
            "now-unused ReadOnly declaration must be dropped after final DCE"
        );
        k.m.write();
    }

    #[test]
    fn loads_lanes_reuse_after_coalesce_but_not_across_join() {
        let build_wave_kit = || {
            let mut k = kit();
            let i1 = k.m.int(1);
            let i32t = k.m.int(32);
            let wty = k.m.func_ty(i1, vec![i32t, i1]);
            k.m.ptr(wty);
            let wave = k.m.function("waveAnyTrue.i1", wty, Some(Attr::ReadOnly), false);
            (k, wave)
        };
        let wave_calls = |m: &Module| -> usize {
            let reached = m.reached();
            m.blocks
                .iter()
                .enumerate()
                .filter(|&(b, _)| reached[b])
                .flat_map(|(_, blk)| blk.body.iter())
                .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "waveAnyTrue.i1"))
                .count()
        };

        // 1. Coalesced `b -> b1` allows identical wave ops to merge within the combined block.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w1 = k.m.call(k.b, wave, vec![op101, bcond]);
        let b1 = k.m.new_block();
        k.m.terminate(k.b, Term::Br(b1));
        let w2 = k.m.call(b1, wave, vec![op101, bcond]);
        let s1 = k.m.select(b1, w1, k1, k0);
        let s2 = k.m.select(b1, w2, k1, k0);
        let sum = k.m.bin(b1, Bin::Add, s1, s2);
        k.m.call(b1, k.writes, vec![sum, k0]);
        k.m.terminate(b1, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 1, "wave ops must reuse once b -> b1 coalesces");
        k.m.write();

        // 2. Across a non-empty diamond join, `join` cannot reuse `b`'s wave op.
        let (mut k, wave) = build_wave_kit();
        let (k0, k1, k2, op101) = (k.m.i32(0), k.m.i32(1), k.m.i32(2), k.m.i32(101));
        let cond_src = k.m.call(k.b, k.reads, vec![k0, k0]);
        let bcond = k.m.cmp(k.b, pred::IULT, cond_src, k1);
        let w_pre = k.m.call(k.b, wave, vec![op101, bcond]);
        let (bt, bf, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(bcond, bt, bf));
        k.m.call(bt, k.writes, vec![k1, k0]);
        k.m.terminate(bt, Term::Br(join));
        k.m.call(bf, k.writes, vec![k2, k0]);
        k.m.terminate(bf, Term::Br(join));
        let w_join = k.m.call(join, wave, vec![op101, bcond]);
        let s_pre = k.m.select(join, w_pre, k1, k0);
        let s_join = k.m.select(join, w_join, k1, k0);
        let sum = k.m.bin(join, Bin::Add, s_pre, s_join);
        k.m.call(join, k.writes, vec![sum, k1]);
        k.m.terminate(join, Term::Ret);
        k.m.optimise(ALL);
        assert_eq!(wave_calls(&k.m), 2, "wave op in join must not reuse pre-branch wave op");
        k.m.write();
    }

    fn mk_fm_module() -> (Module, usize, Ty, Ty) {
        let mut m = Module::default();
        let f32t = m.float();
        let i32t = m.int(32);
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        m.blocks[b].term = Some(Term::Ret);
        (m, b, f32t, i32t)
    }

    fn emit_legacy_mul(m: &mut Module, b: usize, a: V, bb: V) -> V {
        let mul = m.bin(b, Bin::Mul, a, bb);
        let zero = m.f32(0);
        let az = m.cmp(b, pred::OEQ, a, zero);
        let bz = m.cmp(b, pred::OEQ, bb, zero);
        let z = m.bin(b, Bin::Or, az, bz);
        m.select(b, z, zero, mul)
    }

    fn emit_unary_f32(m: &mut Module, b: usize, f32t: Ty, i32t: Ty, code: u32, x: V) -> V {
        let ft = m.func_ty(f32t, vec![i32t, f32t]);
        let fid = m.function("dx.op.unary.f32", ft, Some(Attr::ReadNone), false);
        let op = m.i32(code);
        m.call(b, fid, vec![op, x])
    }

    fn emit_sink(m: &mut Module, b: usize, f32t: Ty, v: V) {
        let void = m.void();
        let ft = m.func_ty(void, vec![f32t]);
        let fid = m.function("sink", ft, None, false);
        m.call(b, fid, vec![v]);
    }

    fn emit_unknown_f32(m: &mut Module, b: usize, f32t: Ty, name: &str) -> V {
        let ft = m.func_ty(f32t, vec![]);
        let fid = m.function(name, ft, Some(Attr::ReadOnly), false);
        m.call(b, fid, vec![])
    }

    fn count_selects(m: &Module) -> usize {
        m.blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count()
    }

    #[test]
    fn finite_mul_drops_guard_for_nonneg_finite_operands() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let bb = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1);
        let res = emit_legacy_mul(&mut m, b, a, bb);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_observable() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let res = emit_legacy_mul(&mut m, b, a, neg2);
        emit_sink(&mut m, b, f32t, res);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_when_neg_zero_unobservable_in_fadd() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg2);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_narrows_one_sided_guard_for_finite_times_unknown() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut m, b, a, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
        let or_count = m
            .blocks
            .iter()
            .flat_map(|blk| &blk.body)
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Or, ..)))
            .count();
        assert_eq!(or_count, 0);
    }

    #[test]
    fn finite_mul_preserves_guard_for_unknown_times_unknown() {
        let (mut m, b, f32t, _i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_drops_guard_feeding_saturate_sink() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let prod = emit_legacy_mul(&mut m, b, u0, u1);
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, prod);
        emit_sink(&mut m, b, f32t, sat);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 0);
    }

    #[test]
    fn finite_mul_tracks_max_min_zero_fixup_bounds() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let emit_max_min = |m: &mut Module, is_max: bool, a: V, bb: V| -> V {
            let op = m.i32(if is_max { 35 } else { 36 });
            let r = m.call(b, bin_fn, vec![op, a, bb]);
            let ia = m.cast(b, Cast::Bitcast, a, i32t);
            let ib = m.cast(b, Cast::Bitcast, bb, i32t);
            let either = m.bin(b, Bin::Or, ia, ib);
            let mag = m.i32(0x7FFF_FFFF);
            let either = m.bin(b, Bin::And, either, mag);
            let iz = m.i32(0);
            let zeros = m.cmp(b, pred::EQ, either, iz);
            let sign = m.bin(b, if is_max { Bin::And } else { Bin::Or }, ia, ib);
            let signed = m.cast(b, Cast::Bitcast, sign, f32t);
            m.select(b, zeros, signed, r)
        };
        let zero = m.f32(0);
        let one = m.f32(1.0f32.to_bits());
        let clamped_lo = emit_max_min(&mut m, true, u0, zero);
        let clamped = emit_max_min(&mut m, false, clamped_lo, one);
        let two = m.f32(2.0f32.to_bits());
        let res = emit_legacy_mul(&mut m, b, clamped, two);
        emit_sink(&mut m, b, f32t, res);

        assert_eq!(count_selects(&m), 3);
        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_max_min_neg_const_can_return_neg_zero() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let x = emit_unknown_f32(&mut m, b, f32t, "x");
        let y = emit_unknown_f32(&mut m, b, f32t, "y");
        let u = emit_unknown_f32(&mut m, b, f32t, "u");
        let bin_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        let bin_fn = m.function("dx.op.binary.f32", bin_ty, Some(Attr::ReadNone), false);
        let neg1 = m.f32((-1.0f32).to_bits());
        let op = m.i32(35);
        let r = m.call(b, bin_fn, vec![op, u, neg1]);
        let ia = m.cast(b, Cast::Bitcast, u, i32t);
        let ib = m.cast(b, Cast::Bitcast, neg1, i32t);
        let either = m.bin(b, Bin::Or, ia, ib);
        let mag = m.i32(0x7FFF_FFFF);
        let either = m.bin(b, Bin::And, either, mag);
        let iz = m.i32(0);
        let zeros = m.cmp(b, pred::EQ, either, iz);
        let sign = m.bin(b, Bin::And, ia, ib);
        let signed = m.cast(b, Cast::Bitcast, sign, f32t);
        let max_neg1 = m.select(b, zeros, signed, r);

        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
        let sy = emit_unary_f32(&mut m, b, f32t, i32t, 7, y);
        let sin_y = emit_unary_f32(&mut m, b, f32t, i32t, 13, sy);
        let t = emit_legacy_mul(&mut m, b, sx, sin_y);
        let sum = m.bin(b, Bin::Add, t, max_neg1);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 2);
    }

    #[test]
    fn finite_mul_keeps_guard_when_rounding_can_create_neg_zero() {
        for code in [26u32, 28, 29] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let x = emit_unknown_f32(&mut m, b, f32t, "x");
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, x);
            let neg2 = m.f32((-2.0f32).to_bits());
            let t = emit_legacy_mul(&mut m, b, sx, neg2);

            let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let fr = emit_unary_f32(&mut m, b, f32t, i32t, 22, su);
            let half = m.f32(0.5f32.to_bits());
            let centered = m.bin(b, Bin::Sub, fr, half);
            let rounded = emit_unary_f32(&mut m, b, f32t, i32t, code, centered);
            let sum = m.bin(b, Bin::Add, t, rounded);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_nonzero_bound_is_subnormal() {
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, sat, c140);
        let subnorm = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in);
        let prod = emit_legacy_mul(&mut m, b, subnorm, u1);
        let one = m.f32(1.0f32.to_bits());
        let sum = m.bin(b, Bin::Add, prod, one);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_subnormal_exp_times_negative() {
        // `x in [-140, 0]` -> `a = exp2(x) in [7.2e-43, 1.0]`: `a.lo` is a
        // positive subnormal that an FTZ host flushes to `+0.0`. Multiplying by
        // `-1.5` produces `-0.0` under plain `fmul` vs `+0.0` under legacy_mul.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let scaled = m.bin(b, Bin::Mul, sat, c140); // [0, 140]
        let x = m.bin(b, Bin::Sub, scaled, c140); // [-140, 0]
        let a = emit_unary_f32(&mut m, b, f32t, i32t, 21, x); // [exp2(-140), 1.0]
        let neg = m.f32((-1.5f32).to_bits());
        let prod = emit_legacy_mul(&mut m, b, a, neg);
        emit_sink(&mut m, b, f32t, prod);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(
            count_selects(&m),
            1,
            "subnormal lower bound can FTZ to +0.0 so multiplying by negative must keep guard"
        );
    }

    #[test]
    fn finite_mul_keeps_guard_for_ftz_negative_subnormal_product_in_fadd() {
        // Negative subnormal product in `[-3e-41, -3.6e-43]` flushes to `-0.0`
        // under FTZ, so `fadd` with it must NOT claim `no_neg_zero`.
        let (mut m, b, f32t, i32t) = mk_fm_module();
        let u0 = emit_unknown_f32(&mut m, b, f32t, "u0");
        let u1 = emit_unknown_f32(&mut m, b, f32t, "u1");
        let sx = emit_unary_f32(&mut m, b, f32t, i32t, 7, u0);
        let neg2 = m.f32((-2.0f32).to_bits());
        let t = emit_legacy_mul(&mut m, b, sx, neg2);

        let su = emit_unary_f32(&mut m, b, f32t, i32t, 7, u1); // [0, 1]
        let c140 = m.f32(140.0f32.to_bits());
        let exp_in = m.bin(b, Bin::Sub, su, c140); // [-140, -139]
        let pos_sub = emit_unary_f32(&mut m, b, f32t, i32t, 21, exp_in); // positive subnormal
        let neg_half = m.f32((-0.5f32).to_bits());
        let neg_sub = m.bin(b, Bin::Mul, pos_sub, neg_half); // negative subnormal -> FTZ -0.0
        let sum = m.bin(b, Bin::Add, t, neg_sub);
        emit_sink(&mut m, b, f32t, sum);

        m.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m), 1);
    }

    #[test]
    fn finite_mul_preserves_guard_for_zero_times_inf_and_nan() {
        for bits in [0x7F80_0000u32, 0xFF80_0000, 0x7FC0_0000] {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let non_finite = m.f32(bits);
            let prod = emit_legacy_mul(&mut m, b, a, non_finite);
            let one = m.f32(1.0f32.to_bits());
            let sum = m.bin(b, Bin::Add, prod, one);
            emit_sink(&mut m, b, f32t, sum);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_keeps_guard_when_neg_zero_consumed_by_sign_sensitive_ops() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let bits = m.cast(b, Cast::Bitcast, prod, i32t);
            let void = m.void();
            let st = m.func_ty(void, vec![i32t]);
            let sf = m.function("sink_i32", st, None, false);
            m.call(b, sf, vec![bits]);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let one = m.f32(1.0f32.to_bits());
            let inv = m.bin(b, Bin::SDiv, one, prod);
            emit_sink(&mut m, b, f32t, inv);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let a = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let neg2 = m.f32((-2.0f32).to_bits());
            let prod = emit_legacy_mul(&mut m, b, a, neg2);
            let rsq = emit_unary_f32(&mut m, b, f32t, i32t, 25, prod);
            emit_sink(&mut m, b, f32t, rsq);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn finite_mul_tracks_and_preserves_guards_across_phi_merges() {
        let build_diamond = |both_finite: bool| -> Module {
            let mut m = Module::default();
            let f32t = m.float();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let void = m.void();
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let merge = m.new_block();
            let cond_ty = m.func_ty(i1t, vec![]);
            let cond_fn = m.function("cond", cond_ty, Some(Attr::ReadOnly), false);
            let c = m.call(entry, cond_fn, vec![]);
            let u0 = emit_unknown_f32(&mut m, entry, f32t, "u0");
            let u1 = emit_unknown_f32(&mut m, entry, f32t, "u1");
            m.blocks[entry].term = Some(Term::CondBr(c, left, right));

            let vl = emit_unary_f32(&mut m, left, f32t, i32t, 7, u0);
            m.blocks[left].term = Some(Term::Br(merge));

            let vr = if both_finite {
                emit_unary_f32(&mut m, right, f32t, i32t, 7, u1)
            } else {
                u1
            };
            m.blocks[right].term = Some(Term::Br(merge));

            let phi = m.phi(merge, f32t);
            m.set_phi(phi, vec![(vl, left), (vr, right)]);
            let two = m.f32(2.0f32.to_bits());
            let prod = emit_legacy_mul(&mut m, merge, phi, two);
            let sat_u0 = emit_unary_f32(&mut m, merge, f32t, i32t, 7, u0);
            let prod2 = emit_legacy_mul(&mut m, merge, prod, sat_u0);
            emit_sink(&mut m, merge, f32t, prod2);
            m.blocks[merge].term = Some(Term::Ret);
            m
        };

        let mut m_safe = build_diamond(true);
        m_safe.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&m_safe), 0);

        let mut m_unsafe = build_diamond(false);
        m_unsafe.optimise(DEAD | FOLD | FINITE_MUL);
        assert!(count_selects(&m_unsafe) >= 1);

        let mut ml = Module::default();
        let f32t = ml.float();
        let i32t = ml.int(32);
        let i1t = ml.int(1);
        let void = ml.void();
        let main_ty = ml.func_ty(void, vec![]);
        ml.function("main", main_ty, None, true);
        let entry = ml.new_block();
        let header = ml.new_block();
        let exit = ml.new_block();
        let u0 = emit_unknown_f32(&mut ml, entry, f32t, "u0");
        let init = emit_unary_f32(&mut ml, entry, f32t, i32t, 7, u0);
        ml.blocks[entry].term = Some(Term::Br(header));
        let loop_phi = ml.phi(header, f32t);
        let u1 = emit_unknown_f32(&mut ml, header, f32t, "u1");
        let next = ml.bin(header, Bin::Add, loop_phi, u1);
        ml.set_phi(loop_phi, vec![(init, entry), (next, header)]);
        let cond_ty = ml.func_ty(i1t, vec![]);
        let cond_fn = ml.function("cond", cond_ty, Some(Attr::ReadOnly), false);
        let c = ml.call(header, cond_fn, vec![]);
        ml.blocks[header].term = Some(Term::CondBr(c, header, exit));
        let sat_u0 = emit_unary_f32(&mut ml, exit, f32t, i32t, 7, u0);
        let prod = emit_legacy_mul(&mut ml, exit, loop_phi, sat_u0);
        emit_sink(&mut ml, exit, f32t, prod);
        ml.blocks[exit].term = Some(Term::Ret);

        ml.optimise(DEAD | FOLD | FINITE_MUL);
        assert_eq!(count_selects(&ml), 1);
    }

    #[test]
    fn finite_mul_is_conservative_on_bitcast_and_unsupported_opcodes() {
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let it = m.func_ty(i32t, vec![]);
            let ifn = m.function("raw_u32", it, Some(Attr::ReadOnly), false);
            let raw = m.call(b, ifn, vec![]);
            let f = m.cast(b, Cast::Bitcast, raw, f32t);
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, f);
            let prod = emit_legacy_mul(&mut m, b, sat, f);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
        {
            let (mut m, b, f32t, i32t) = mk_fm_module();
            let u = emit_unknown_f32(&mut m, b, f32t, "u");
            let sat = emit_unary_f32(&mut m, b, f32t, i32t, 7, u);
            let ft = m.func_ty(f32t, vec![i32t, f32t]);
            let unk_fn = m.function("dx.op.unknown.f32", ft, Some(Attr::ReadNone), false);
            let op = m.i32(999);
            let unk = m.call(b, unk_fn, vec![op, sat]);
            let prod = emit_legacy_mul(&mut m, b, sat, unk);
            emit_sink(&mut m, b, f32t, prod);

            m.optimise(DEAD | FOLD | FINITE_MUL);
            assert_eq!(count_selects(&m), 1);
        }
    }

    #[test]
    fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
        for (uav, write, back_edge, different_offset, same) in [
            (false, false, false, false, true),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (true, false, false, false, false),
            (false, false, false, true, false),
        ] {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let k0 = m.i32(0);
            let k1 = m.i32(1);
            let x = m.call(b, reads, vec![k0, k0]);
            let y = m.call(b, reads, vec![k1, k0]);
            let c = m.cmp(b, pred::EQ, x, y);
            let then = m.new_block();
            let other = m.new_block();
            let join = m.new_block();
            m.terminate(b, Term::CondBr(c, then, other));
            m.terminate(then, Term::Br(join));
            m.terminate(other, Term::Br(join));
            m.terminate(join, Term::Ret);

            let i32t = m.int(32);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
            let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
            let (op, zero) = (m.i32(216), m.i32(0));
            let kind = m.i32(if uav { 0x100b } else { 11 });
            let desc = m.aggregate(props, &[kind, zero]);
            let h = m.call(b, annotate, vec![op, x, desc]);
            let op = m.i32(139);
            let first = m.call(b, load, vec![op, h, x]);
            if write {
                m.call(other, writes, vec![x, y]);
            }
            if back_edge {
                let tail = m.new_block();
                m.terminate(join, Term::CondBr(c, then, tail));
                m.terminate(tail, Term::Ret);
                // The next iteration observes this store before reaching join.
                m.call(then, writes, vec![y, x]);
            }
            let second = m.call(
                join,
                load,
                vec![op, h, if different_offset { y } else { x }],
            );
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            assert_eq!(
                stores(&m, join),
                [vec![first, if same { first } else { second }]]
            );
        }
    }

    fn emit_dx_op(
        m: &mut Module,
        block: usize,
        suffix: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let i32t = m.int(32);
        let mut params = Vec::with_capacity(args.len() + 1);
        params.push(i32t);
        for &a in args {
            params.push(m.type_of(a));
        }
        let fty = m.func_ty(ret, params);
        m.ptr(fty);
        let fn_v = m.function(&format!("dx.op.{suffix}"), fty, Some(attr), false);
        let mut call_args = Vec::with_capacity(args.len() + 1);
        call_args.push(m.i32(opcode));
        call_args.extend_from_slice(args);
        m.call(block, fn_v, call_args)
    }

    #[test]
    fn redundant_barriers_collapse_unless_separated_by_memory_ops() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let void = k.m.void();
        let fty = k.m.func_ty(void, vec![i32t, i32t]);
        k.m.ptr(fty);
        let barrier = k
            .m
            .function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let op80 = k.m.i32(80);
        let m9 = k.m.i32(9);
        let m1 = k.m.i32(1);
        let zero = k.m.i32(0);
        k.m.call(k.b, barrier, vec![op80, m1]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.call(k.b, k.writes, vec![zero, zero]);
        k.m.call(k.b, barrier, vec![op80, m9]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD | WAVE_OPT);
        let barriers: Vec<u32> = k.m.blocks[k.b]
            .body
            .iter()
            .filter_map(|&idx| k.m.barrier_mode(idx))
            .collect();
        assert_eq!(barriers, vec![9, 9]);
        k.m.write();
    }

    #[test]
    fn shared_sibling_heap_handles_hoist_to_lca() {
        let Kit { mut m, b: entry, reads, writes, .. } = kit();
        let i32t = m.int(32);
        let pure_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let pure = m.function("dx.op.binary.i32", pure_ty, Some(Attr::ReadNone), false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let base = m.call(entry, reads, vec![k0, k0]);
        let cond_v = m.call(entry, reads, vec![k1, k0]);
        let c = m.cmp(entry, pred::EQ, base, cond_v);
        let left = m.new_block();
        let right = m.new_block();
        let join = m.new_block();
        m.terminate(entry, Term::CondBr(c, left, right));
        m.terminate(left, Term::Br(join));
        m.terminate(right, Term::Br(join));
        m.terminate(join, Term::Ret);

        let i1t = m.int(1);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let heap_ty = m.func_ty(i32t, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function("dx.op.createHandleFromHeap", heap_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let ann = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let (k11, k448, k5, k40, k999999, k218, k216) = (
            m.i32(11),
            m.i32(448),
            m.i32(5),
            m.i32(40),
            m.i32(999999),
            m.i32(218),
            m.i32(216),
        );
        let f_false = m.bool(false);
        let props = m.aggregate(props_ty, &[k11, k0]);

        for b in [left, right] {
            let sum = m.bin(b, Bin::Add, base, k448);
            let idx = m.bin(b, Bin::LShr, sum, k5);
            let clamped = m.call(b, pure, vec![k40, idx, k999999]);
            let h = m.call(b, heap, vec![k218, clamped, f_false, f_false]);
            let ah = m.call(b, ann, vec![k216, h, props]);
            let bk = m.i32(b as u32);
            m.call(b, writes, vec![ah, bk]);
        }

        m.optimise(ALL);
        let count_in = |blk: usize, op_name: &str| {
            m.blocks[blk]
                .body
                .iter()
                .filter(|&&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) => m.funcs[*f as usize].name == op_name,
                    _ => false,
                })
                .count()
        };
        assert_eq!(count_in(entry, "dx.op.createHandleFromHeap"), 1);
        assert_eq!(count_in(entry, "dx.op.annotateHandle"), 1);
        assert_eq!(count_in(left, "dx.op.createHandleFromHeap"), 0);
        assert_eq!(count_in(right, "dx.op.createHandleFromHeap"), 0);
    }

    #[test]
    fn guarded_select_chains_collapse() {
        let Kit { mut m, b: entry, reads, writes, .. } = kit();
        let f32t = m.float();
        let i32t = m.int(32);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let half_f = m.f32(0.5f32.to_bits());
        let scale_f = m.f32(2.0f32.to_bits());

        let raw_a = m.call(entry, reads, vec![zero_i, zero_i]);
        let raw_b = m.call(entry, reads, vec![one_i, one_i]);
        let cond = m.cmp(entry, pred::NE, raw_a, zero_i);
        let sel1_i = m.select(entry, cond, raw_a, zero_i);
        let sel1_f = m.cast(entry, Cast::Bitcast, sel1_i, f32t);
        let sum_f = m.bin(entry, Bin::Add, sel1_f, half_f);
        let sum_i = m.cast(entry, Cast::Bitcast, sum_f, i32t);
        let sel2_i = m.select(entry, cond, sum_i, raw_b);
        let sel2_f = m.cast(entry, Cast::Bitcast, sel2_i, f32t);
        let prod_f = m.bin(entry, Bin::Mul, scale_f, sel2_f);
        let prod_i = m.cast(entry, Cast::Bitcast, prod_f, i32t);
        let final_i = m.select(entry, cond, prod_i, zero_i);
        m.call(entry, writes, vec![final_i, zero_i]);
        m.terminate(entry, Term::Ret);

        m.optimise(ALL);
        let selects = m.blocks[entry]
            .body
            .iter()
            .filter(|&&id| matches!(m.insts[id as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 1, "expected intermediate guarded selects to collapse");
    }

    #[test]
    fn uniform_wave_read_lane_first_folds() {
        let Kit { mut m, b: entry, writes, .. } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k5 = m.i32(5);
        let gid = emit_dx_op(&mut m, entry, "groupId.i32", Attr::ReadNone, i32t, 94, &[k0]);
        let scaled = m.bin(entry, Bin::Shl, gid, k5);
        let rd = emit_dx_op(
            &mut m,
            entry,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[scaled],
        );
        m.call(entry, writes, vec![rd, k0]);
        m.terminate(entry, Term::Ret);
        m.optimise(ALL);
        assert!(
            !m.blocks[entry].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32")
            }),
            "uniform waveReadLaneFirst should fold away"
        );
    }

    #[test]
    fn reconvergent_divergent_branch_in_loop_preserves_uniform_counter_phi() {
        let Kit { mut m, b: entry, reads, writes, .. } = kit();
        let i1t = m.int(1);
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);

        let start = emit_dx_op(&mut m, entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k0]);
        let limit = emit_dx_op(&mut m, entry, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[k1]);
        let hdr = m.new_block();
        let body = m.new_block();
        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let idx = m.phi(hdr, i32t);
        let rlf = emit_dx_op(&mut m, hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[idx]);
        let helper = emit_dx_op(&mut m, hdr, "isHelperLane.i1", Attr::ReadNone, i1t, 221, &[]);
        let uni_idx = m.select(hdr, helper, idx, rlf);
        let next = m.bin(hdr, Bin::Add, uni_idx, k1);
        let more = m.cmp(hdr, pred::IULT, uni_idx, limit);
        m.terminate(hdr, Term::CondBr(more, body, exit));

        // Divergent if/else diamond inside loop that reconverges cleanly at `latch`.
        let lane_val = m.call(body, reads, vec![uni_idx, k0]);
        let div_cond = m.cmp(body, pred::EQ, lane_val, k0);
        m.terminate(body, Term::CondBr(div_cond, arm_t, arm_f));
        let _wt = m.call(arm_t, writes, vec![uni_idx, k0]);
        m.terminate(arm_t, Term::Br(latch));
        let _wf = m.call(arm_f, writes, vec![uni_idx, k1]);
        m.terminate(arm_f, Term::Br(latch));
        m.terminate(latch, Term::Br(hdr));

        m.set_phi(idx, vec![(start, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        for b in [entry, hdr, body, arm_t, arm_f, latch, exit] {
            for &id in &m.blocks[b].body {
                if let Op::Call(f, _) = &m.insts[id as usize].op {
                    let name = &m.funcs[*f as usize].name;
                    assert!(
                        !name.starts_with("dx.op.waveReadLaneFirst"),
                        "uniform loop counter Phi with reconvergent inner branch should fold {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn divergent_cbuffer_load_keeps_wave_read_lane_first() {
        let Kit { mut m, b: entry, writes, .. } = kit();
        let i32t = m.int(32);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t; 4]);
        let h_ty = m.named_struct("dx.types.Handle", vec![i32t]);
        let k0 = m.i32(0);
        let bfalse = m.bool(false);

        let tid = emit_dx_op(&mut m, entry, "threadId.i32", Attr::ReadNone, i32t, 93, &[k0]);
        let h = emit_dx_op(&mut m, entry, "createHandleFromHeap", Attr::ReadNone, h_ty, 218, &[k0, bfalse, bfalse]);
        let cb = emit_dx_op(&mut m, entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf_ty, 59, &[h, tid]);
        let w0 = m.extract(entry, cb, 0);
        let rlf = emit_dx_op(&mut m, entry, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[w0]);
        let _w = m.call(entry, writes, vec![rlf, k0]);
        m.terminate(entry, Term::Ret);

        m.optimise(ALL);
        let has_rlf = m.blocks[entry]
            .body
            .iter()
            .any(|&id| m.wave_rlf_arg(V::Inst(id)).is_some());
        assert!(has_rlf, "divergent cbufferLoadLegacy row must not fold waveReadLaneFirst");
    }

    #[test]
    fn waterfall_exit_value_keeps_wave_read_lane_first() {
        // Regression test for temporal divergence across a divergent loop exit:
        // `v = waveReadLaneFirst(x)` is uniform inside `hdr` among still-looping
        // lanes, but after exiting to `hit` each lane left on its own iteration
        // (`v == x`), so `v` is per-lane at `hit` and must NOT fold `waveReadLaneFirst(v)`.
        let Kit { mut m, b: entry, reads, writes, .. } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let hdr = m.new_block();
        let hit = m.new_block();
        let x = m.call(entry, reads, vec![k0, k0]);
        m.terminate(entry, Term::Br(hdr));
        let v = emit_dx_op(&mut m, hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        let eq = m.cmp(hdr, pred::EQ, x, v);
        m.terminate(hdr, Term::CondBr(eq, hit, hdr));
        let w = emit_dx_op(&mut m, hit, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[v]);
        let _ = m.call(hit, writes, vec![w, k0]);
        m.terminate(hit, Term::Ret);

        m.optimise(ALL);
        let kept = m.blocks[hit].body.iter().any(|&id| {
            matches!(
                &m.insts[id as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst")
            )
        });
        assert!(kept, "post-exit waveReadLaneFirst of a per-lane value was folded");
    }

    #[test]
    fn waterfall_exit_value_keeps_non_uniform_heap_handle() {
        // 1. Inside `hdr`, `h_in` uses uniform `v` and is only consumed inside `hdr`
        //    -> clears `nonUniformIndex` to `0`.
        // 2. `h_escape` is created in `hdr` with `v` (different heap/flag) and
        //    escapes to `hit` after the divergent exit -> MUST keep `nonUniformIndex = 1`.
        // 3. `h_derived` is created in `hit` with `v + 1` -> MUST keep `nonUniformIndex = 1`.
        let Kit { mut m, b: entry, reads, writes, .. } = kit();
        let i32t = m.int(32);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let bfalse = m.bool(false);
        let btrue = m.bool(true);
        let hdr = m.new_block();
        let hit = m.new_block();
        let x = m.call(entry, reads, vec![k0, k0]);
        m.terminate(entry, Term::Br(hdr));

        let v = emit_dx_op(&mut m, hdr, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        let h_in = emit_dx_op(&mut m, hdr, "createHandleFromHeap", Attr::ReadNone, i32t, 218, &[v, bfalse, btrue]);
        let _ = m.call(hdr, writes, vec![h_in, k0]);
        let h_escape = emit_dx_op(&mut m, hdr, "createHandleFromHeap", Attr::ReadNone, i32t, 218, &[v, btrue, btrue]);
        let eq = m.cmp(hdr, pred::EQ, x, v);
        m.terminate(hdr, Term::CondBr(eq, hit, hdr));

        let v1 = m.bin(hit, Bin::Add, v, k1);
        let h_derived = emit_dx_op(&mut m, hit, "createHandleFromHeap", Attr::ReadNone, i32t, 218, &[v1, bfalse, btrue]);
        let _ = m.call(hit, writes, vec![h_escape, h_derived]);
        m.terminate(hit, Term::Ret);

        m.optimise(ALL);

        let handle_nu = |blk: usize| -> Vec<u64> {
            m.blocks[blk]
                .body
                .iter()
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.createHandleFromHeap" => {
                        Some(m.int_k(args[3]).unwrap().1)
                    }
                    _ => None,
                })
                .collect()
        };
        assert_eq!(
            handle_nu(hdr),
            vec![0, 1],
            "in-loop-only handle should clear nonUniformIndex while escaping handle keeps it"
        );
        assert_eq!(
            handle_nu(hit),
            vec![1],
            "post-exit handle derived from waterfall value must keep nonUniformIndex"
        );
    }

    #[test]
    fn loop_invariant_handles_and_host_table_reads_hoist_to_preheader() {
        let Kit { mut m, b: entry, reads, writes, .. } = kit();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let create_ty = m.func_ty(i32t, vec![i32t, bind_ty, i32t, i1t]);
        let create = m.function("dx.op.createHandleFromBinding", create_ty, Some(Attr::ReadNone), false);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let limit = m.call(entry, reads, vec![k0, k0]);
        let hdr = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(hdr));

        let idx = m.phi(hdr, i32t);
        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_kind = m.i8(0);
        let bind = m.aggregate(bind_ty, &[slot, slot, space, srv_kind]);
        let k11 = m.i32(11);
        let props = m.aggregate(props_ty, &[k11, k0]);
        let op_create = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let non_unif = m.bool(false);
        let raw_h = m.call(hdr, create, vec![op_create, bind, k0, non_unif]);
        let h = m.call(hdr, annotate, vec![op_ann, raw_h, props]);
        let tbl = m.call(hdr, load, vec![op_load, h, k0]);
        let sum = m.bin(hdr, Bin::Add, tbl, idx);
        m.call(hdr, writes, vec![sum, idx]);
        let next = m.bin(hdr, Bin::Add, idx, k1);
        let more = m.cmp(hdr, pred::IULT, next, limit);
        m.terminate(hdr, Term::CondBr(more, hdr, exit));
        m.set_phi(idx, vec![(k0, entry), (next, hdr)]);
        m.terminate(exit, Term::Ret);

        m.optimise(WAVE_OPT | DEAD);
        let in_entry = |name: &str| {
            m.blocks[entry].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == name)
            })
        };
        let in_hdr = |name: &str| {
            m.blocks[hdr].body.iter().any(|&id| {
                matches!(&m.insts[id as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == name)
            })
        };
        assert!(in_entry("dx.op.createHandleFromBinding"));
        assert!(in_entry("dx.op.annotateHandle"));
        assert!(in_entry("dx.op.rawBufferLoad.i32"));
        assert!(!in_hdr("dx.op.rawBufferLoad.i32"));
    }
}
