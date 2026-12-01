#pragma once
/*
 * gecode_bab_gnn_batched.hpp — integrates
 * GNNSdEditNativeBatched into the actual B&B engine, by breaking the
 * commit()→more()→status() fusion of MKPSpaceSLD (gecode_bab.hpp) — here, commit()
 * just fixes the variable, NO bound computation. The computation is deferred,
 * grouped by bucket of n_g, and performed in
 * ONE SINGLE call GNNSdEditNativeBatched::query_batch() per bucket flush.
 *
 * New class MKPSpaceGNNBatched (NOT a reuse of MKPSpaceSLD).
 * b_res IS inherited incrementally (see
 * MKPSpaceGNNBatched::b_res/apply_item_fixed) — previously, the GNN mode
 * did not need it since GNNSdEditNativeBatched::query_batch()
 * rebuilt b_res entirely from the mask at each call (cost
 * growing with depth); this is no longer the case, the GNN backend now receives
 * b_res already up to date (see GNNBoundBackendBatch::query_batch).
 * fixed_mask/fp_running, on the other hand, are not maintained (fp is still extracted through a
 * scan in extract_pending, O(n) cost deemed negligible compared with b_res). Reuses
 * MKPSharedData (gecode_bab.hpp) AS IS for the problem data
 * (c/A/b/c_int/A_int/b_int/branch_order/obj_max/initial_lb_int/SCALE).
 *
 * Separate file from gecode_bab.hpp/.cpp — NO change to the sequential
 * driver.
 */

#include "gecode_bab.hpp"
#include "gnn_sd_edit_native_batched.hpp"

#include <limits>

// ═════════════════════════════════════════════════════════════════════════════
// MKPSpaceGNNBatched — Gecode search space, bound computed EXTERNALLY
// ═════════════════════════════════════════════════════════════════════════════
class MKPSpaceGNNBatched : public IntMaximizeSpace {
public:
    BoolVarArray x, z;
    IntVar       obj;
    const MKPSharedData* data;   // read-only, not cloned (same pattern as MKPSpaceSLD)

    // Residual capacities, INHERITED from the parent at cloning (simple copy,
    // O(N*m)) then updated incrementally by apply_item_fixed()
    // (O(N*m), ONLY when the item has just been fixed to 1 — nothing to do
    // otherwise, the inherited b_res stays correct) — replaces the reconstruction
    // from the full mask (O(depth*N*m), cost growing with
    // depth) that was previously done IN the GNN backend at each
    // query_batch call (same principle already
    // used by MKPSharedData::b_res in the sequential engine,
    // gecode_bab.hpp).
    Vec2d b_res;

    // ── SimpleBrancher — identical to BoundBrancher (gecode_bab.hpp) except that
    // commit() COMPUTES NO BOUND: it just fixes the variable. The computation
    // is done by the driver (solve_gecode_bab_mkp_gnn_batched), outside the
    // commit()/status() cycle of Gecode. ────────────────────────────────────
    class SimpleBrancher : public Brancher {
    public:
        // Public (not protected): the driver (gecode_bab_gnn_batched.cpp)
        // needs to read pos/val after commit() to update
        // MKPSpaceGNNBatched::b_res incrementally (ONLY the item
        // pos has just changed), without rescanning the whole mask — see the doc
        // of b_res below (incremental inheritance).
        struct PosVal : public Choice {
            int pos, val;
            PosVal(const SimpleBrancher& b, int p, int v) : Choice(b, 2), pos(p), val(v) {}
            void archive(Archive& e) const override { Choice::archive(e); e << pos << val; }
        };

    protected:
        ViewArray<Int::BoolView> vars;

    public:
        SimpleBrancher(Home home, ViewArray<Int::BoolView>& v) : Brancher(home), vars(v) {}

        static void post(Home home, ViewArray<Int::BoolView>& v) { new (home) SimpleBrancher(home, v); }

        size_t dispose(Space& home) override { Brancher::dispose(home); return sizeof(*this); }

        SimpleBrancher(Space& home, SimpleBrancher& b) : Brancher(home, b) { vars.update(home, b.vars); }

        Brancher* copy(Space& home) override { return new (home) SimpleBrancher(home, *this); }

        bool status(const Space&) const override {
            for (int i = 0; i < vars.size(); ++i)
                if (!vars[i].assigned()) return true;
            return false;
        }

        Choice* choice(Space& home) override {
            const auto& order = static_cast<MKPSpaceGNNBatched&>(home).data->branch_order;
            for (int k : order)
                if (!vars[k].assigned())
                    return new PosVal(*this, k, 1);
            GECODE_NEVER;
            return nullptr;
        }

        Choice* choice(const Space&, Archive& e) override {
            int pos, val; e >> pos >> val;
            return new PosVal(*this, pos, val);
        }

        // commit(): fixes vars[pos]=val, NOTHING ELSE — no more(), no
        // bound. This is the structural difference with BoundBrancher.
        ExecStatus commit(Space& home, const Choice& c, unsigned int a) override {
            const PosVal& pv = static_cast<const PosVal&>(c);
            int pos = pv.pos;
            int val = (a == 0) ? 1 : 0;
            return me_failed(vars[pos].eq(home, val)) ? ES_FAILED : ES_OK;
        }

        void print(const Space&, const Choice& c, unsigned int a, std::ostream& os) const override {
            const PosVal& pv = static_cast<const PosVal&>(c);
            os << "x[" << pv.pos << "] = " << (a == 0 ? 1 : 0);
        }
    };

    // ── Root constructor — IDENTICAL to the CP model of MKPSpaceSLD (channel,
    // reification z_i=1→A_i x≤b_i, chance constraint, objective, initial
    // incumbent) — see gecode_bab.hpp, just SimpleBrancher instead of
    // BoundBrancher. ─────────────────────────────────────────────────────────
    explicit MKPSpaceGNNBatched(const MKPSharedData* d)
        : x(*this, d->n, 0, 1), z(*this, d->N, 0, 1), obj(*this, 0, d->obj_max), data(d), b_res(d->b)
    {
        int n = d->n, m = d->m, N = d->N;
        int min_feas = static_cast<int>(std::ceil((1.0 - d->epsilon) * N));

        IntVarArgs x_int(n);
        for (int k = 0; k < n; ++k) x_int[k] = channel(*this, x[k]);

        for (int i = 0; i < N; ++i)
            for (int j = 0; j < m; ++j) {
                IntArgs coefs(n);
                for (int k = 0; k < n; ++k) coefs[k] = d->A_int[i][j][k];
                linear(*this, coefs, x_int, IRT_LQ, d->b_int[i][j], Reify(z[i], RM_IMP));
            }

        linear(*this, z, IRT_GQ, min_feas);

        IntArgs c_args(n);
        for (int k = 0; k < n; ++k) c_args[k] = d->c_int[k];
        linear(*this, c_args, x_int, IRT_EQ, obj);

        if (d->initial_lb_int > 0)
            rel(*this, obj >= d->initial_lb_int);

        BoolVarArgs x_args(n);
        for (int k = 0; k < n; ++k) x_args[k] = x[k];
        ViewArray<Int::BoolView> xv(*this, x_args);
        SimpleBrancher::post(*this, xv);

        branch(*this, z, BOOL_VAR_NONE(), BOOL_VAL_MAX());
    }

    MKPSpaceGNNBatched(MKPSpaceGNNBatched& s) : IntMaximizeSpace(s), data(s.data), b_res(s.b_res)
    {
        x.update(*this, s.x);
        z.update(*this, s.z);
        obj.update(*this, s.obj);
    }

    Space* copy() override { return new MKPSpaceGNNBatched(*this); }

    IntVar cost() const override { return obj; }

    // Updates b_res to account for the ONLY item k just fixed
    // to 1 (O(N*m)) — to be called by the driver right after commit() when
    // pv.val==1 (see SimpleBrancher::PosVal, made public for this). Nothing to
    // do if the item is fixed to 0: the b_res inherited from the parent stays correct.
    void apply_item_fixed(int k) {
        for (int i = 0; i < data->N; ++i)
            for (int j = 0; j < data->m; ++j)
                b_res[i][j] -= data->A[i][j][k];
    }

    // true as long as an x variable remains unassigned. Lets the driver
    // know WHETHER the next choice()/commit() concerns x (SimpleBrancher,
    // PosVal usable for b_res) or z (native Gecode brancher once
    // all x are fixed, see the "z-branching" zone — casting its Choice to
    // PosVal would be undefined behavior). A node with all x fixed
    // can very well remain SS_BRANCH (z not yet resolved) and come back
    // through this point later, see the ng_depth==0 bypass that pushes such
    // nodes into `open`.
    bool has_free_x() const {
        for (int k = 0; k < data->n; ++k)
            if (!x[k].assigned()) return true;
        return false;
    }

    // Extracts (x_mask, fp) for the GNN call — same logic as Step 1 of
    // more() (gecode_bab.hpp). b_res is maintained separately (see
    // apply_item_fixed) — no longer rebuilt from the full mask by the
    // GNN backend at each call.
    void extract_pending(std::vector<int8_t>& x_mask, double& fp) const {
        int n = data->n;
        x_mask.assign(n, 2);
        fp = 0.0;
        for (int k = 0; k < n; ++k) {
            if (!x[k].assigned()) continue;
            int val = x[k].val();
            x_mask[k] = static_cast<int8_t>(val);
            if (val == 1) fp += data->c[k];
        }
    }

    // Posts the bound computed EXTERNALLY (by GNNSdEditNativeBatched) — the
    // tail of more() (gecode_bab.hpp), without the computation.
    void post_gnn_bound(int ub_int) {
        if (ub_int < obj.max())
            rel(*this, obj <= ub_int);
    }
};

// ═════════════════════════════════════════════════════════════════════════════
// Result + entry point
// ═════════════════════════════════════════════════════════════════════════════
struct GNNBatchedBabResult : public GecodeSLDResult {
    int     K                         = 1;
    int64_t n_bucket_flushes          = 0;
    double  mean_bucket_fill_at_flush = 0.0;
    int64_t max_pending_live          = 0;
    // Number of children (ng_depth > 0, so not the z-branching zone) processed
    // IMMEDIATELY without going through a bucket/GNN call, because
    // depth = n - ng_depth exceeded gnn_max_depth_frac * n (see the doc of this
    // parameter below). 0 if gnn_max_depth_frac = 1.0 (historical
    // behavior, never bypassed).
    int64_t nodes_bypassed_depth_cutoff = 0;
    // Symmetric, for gnn_node_stride (see the doc below): number of children
    // candidate for a GNN call (ng_depth>0, depth_here<=cutoff) skipped because
    // it was not their turn in the stride cycle. 0 if
    // gnn_node_stride <= 1 (historical behavior, never bypassed).
    int64_t nodes_bypassed_stride = 0;
    // GNN bound at the first level actually computed (direct children of the
    // root, gnn_depth==1) — the root itself never has a GNN bound
    // in this engine (see the "Root" comment in gecode_bab_gnn_batched.cpp).
    // Serves as a proxy for the "root gap" reported by the gnn/
    // gnn_root modes (bound_mode != gnn_batched): max(ub) over the members of this
    // first bucket flushed at gnn_depth==1 (at most 2: the two children of the
    // root branching), since UB(root) = max_i UB(child_i) for an
    // admissible relaxation. NaN if never captured (n<=1 or bucket emptied without
    // a flush before the timeout).
    double  first_level_bound_value      = std::numeric_limits<double>::quiet_NaN();
    int64_t first_level_bound_n_members  = 0;
};

// gnn_max_depth_frac: symmetric of MKPSharedData::gnn_max_depth_frac
// (gecode_bab.hpp) — but here the semantics of depth differ slightly from the
// sequential version: each bucket pending[ng_depth] already contains
// nodes at depth EXACTLY depth = n - ng_depth (bucketing by n_g IS
// bucketing by depth), so the threshold applies bucket by bucket,
// not node by node. Beyond the threshold, the child is pushed directly into
// `open` with its current obj.max() (post-CP, without GNN bound) — same
// behavior as the ng_depth==0 zone (z-branching), not a GNN call
// "silently skipped" as in more() (here the pending
// entry is not even buffered, all work is avoided, except extract_pending for
// x_mask/fp, which has already happened but whose result is simply discarded).
// Default 1.0 = never bypassed (historical behavior).
// use_surrogate_zeta: see the doc of GNNSdEditNativeBatched (gnn_sd_edit_native_batched.hpp).
// Default false = historical behavior unchanged (MkpBnB).
//
// gnn_node_stride: throttle ORTHOGONAL to gnn_max_depth_frac — instead of a
// fixed depth threshold, subsamples the candidates for a GNN call
// with a global counter (incremented ONLY on the candidates that
// would pass the depth_cutoff/z-branching filter): 1 candidate out of
// gnn_node_stride actually gets its GNN bound, the others are bypassed
// EXACTLY like with the depth cutoff (pushed into `open` with their
// post-CP obj.max(), no bound posted). Motivation: field diagnostic
// (many ub_tightened, few fails_from_bound — the GNN bound rarely prunes
// while it is expensive at each node) — tests whether solving THIS
// problem by pure subsampling (independent of depth) does
// better than the depth gating already measured as modest.
// Default 1 = never bypassed (historical behavior, one call per candidate).
//
// gnn_backend: "native" only (TorchScript, GNNSdEditNativeBatched).
GNNBatchedBabResult solve_gecode_bab_mkp_gnn_batched(
    int n, int m, int N, double epsilon,
    const Vec1d& c, const Vec1d& p, const Vec3d& A, const Vec2d& b,
    double time_lim, int K,
    std::string gnn_checkpoint_path, std::string gnn_device = "cuda",
    double gnn_max_depth_frac = 1.0,
    bool use_surrogate_zeta = false,
    int gnn_node_stride = 1,
    std::string gnn_backend = "native");
