// The KV cache's region providers -- see `llama-kv-region.h` for what this file is and why it is its own TU
// (patch-restructure T5; split into one TU per block at T7).  Moved VERBATIM out of `src/llama-kv-cache.cpp`;
// no behaviour changed.  This file is block 14's; the two other groups T5 had parked here moved to their own
// TUs, because a block's patch may carry only its own code: the DERIVED kq mask (block 05) to
// `llama-kv-mask.cpp` and sequence PARKING (block 12) to `llama-kv-park.cpp`.

#include "llama-kv-region.h"

#include "llama-kv-cache.h"
#include "llama-context.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>  // std::runtime_error (MSVC's STL does not pull it in; issue #406)

//
// wip/kv-residency (TODO #117): provider P1 for the KV cache -- a growable VMM region instead of one
// `cudaMalloc` of the whole context.
//
// The KV buffer is allocated BEFORE the movable-boundary slab exists, so `SLAB_INIT` maps `free VRAM -
// reserve` and every token of context comes out of the MoE expert arena 1:1.  A region reserves the KV's VA
// up front and maps physical only for the cells a run reaches, which keeps that arithmetic exact at any
// context length without touching a kernel: the region's base never moves, so a captured graph's baked
// pointers stay valid, and the graph's existing "view is [0, n_kv) cells" contract is exactly the mapped
// extent.
//
// Gated OFF (`LLAMA_KV_REGION=1` enables).  When the backend cannot provide a region -- no VMM, a driver
// refusal, or no such hook at all -- the plain device buffer type is used and the numbers are the old ones.
//

// `n_cells` = the PADDED extent the graph's views use (what must be MAPPED); `n_used` = the cells that
// actually exist (the windowed KV's spill boundary follows THIS -- issue #314 F7).

// Is the region PROVIDER usable at all?  Default yes: the buffer type is only ever taken when the cache is
// region-backed, so the default path is the plain device buffer and this switch exists for A/B testing and
// bisection.  `LLAMA_KV_REGION=0` disables the provider outright.
bool llama_kv_region_enabled() {
    static const bool on = [] {
        const char * s = getenv("LLAMA_KV_REGION");
        return s == nullptr || s[0] == '\0' || strcmp(s, "0") != 0;
    }();
    return on;
}

// The backend reg a device's KV-region proc addresses hang off, or nullptr when the device has none.  A Meta
// (tensor-split) device carries no reg of its own (`device->reg == NULL`), so `ggml_backend_dev_backend_reg`
// must not be fed to `ggml_backend_reg_get_proc_address` for it: every caller below reads nullptr as "the
// backend does not provide this", which is how the window is DECLINED on a tensor split instead of aborting
// inside an assert.  (A Meta device could not host a per-device VMM region anyway: the window is one VA range
// per device, and a tensor split combines the plain buffer types.)
ggml_backend_reg_t llama_kv_region_dev_reg(ggml_backend_dev_t dev) {
    return dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
}

// The backend's region buffer type WITHOUT a window (`cells = 0`, the base shape): the growable VMM region the
// cache takes when it is region-backed.  `cells = 0` means no resident window -- the whole extent is eligible
// for mapping, and the grow hook decides how far to map.
typedef ggml_backend_buffer_type_t (*llama_kv_region_buft_fn)(ggml_backend_dev_t dev);

ggml_backend_buffer_type_t llama_kv_region_buft(ggml_backend_dev_t dev) {
    if (!llama_kv_region_enabled() || dev == nullptr) {
        return nullptr;
    }
    if (ggml_backend_dev_is_meta(dev)) {
        // TODO #124: a tensor split needs the Meta build of the same buffer type (one region per child); it
        // declines unless every child answers.
        return ggml_backend_meta_kv_region_buft(dev, 0);
    }
    ggml_backend_reg_t reg = llama_kv_region_dev_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    auto fn = (llama_kv_region_buft_fn) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_kv_region_buft");
    return fn != nullptr ? fn(dev) : nullptr;
}


bool llama_kv_region_is_enabled(void) {
    return llama_kv_region_enabled();
}

// The grow hook is the same for every device, so resolve it once.
llama_kv_region_grow_fn llama_kv_region_grow_hook() {
    static llama_kv_region_grow_fn fn = nullptr;
    static bool done = false;
    if (!done) {
        done = true;
        if (llama_kv_region_enabled()) {
            for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_reg_get(i);
                fn = (llama_kv_region_grow_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_region_grow");
                if (fn != nullptr) {
                    break;
                }
            }
        }
    }
    return fn;
}
llama_kv_cache::~llama_kv_cache() = default;
void llama_kv_cache::grow_regions(uint32_t n_kv, uint32_t n_kv_used) const {
    // `kv_region` is the growable VMM region: map physical for the cells the graph is about to read.
    if (!kv_region || ctxs_bufs.empty()) {
        return;
    }
    // `n_kv` is the PADDED extent (what the graph's views read, so what must be mapped); `n_kv_used` is what
    // exists, and the mapped extent never needs to exceed it.
    if (n_kv_used > n_kv) {
        n_kv_used = n_kv;
    }
    llama_kv_region_grow_fn fn = llama_kv_region_grow_hook();
    for (const auto & [_, buf] : ctxs_bufs) {
        // TODO #124: under a tensor split the KV is ONE Meta buffer over per-device region buffers, and the
        // CUDA grow hook returns 0 (= "not a region buffer") for it -- a silent success on unmapped VA, which
        // the next batch would fault on.  Fan the same grow out to every child instead, and treat a child that
        // cannot be reached as a refusal (never as a 0).
        const ggml_backend_dev_t buf_dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf.get()));
        const int r = buf_dev != nullptr && ggml_backend_dev_is_meta(buf_dev)
                ? ggml_backend_meta_kv_region_grow(buf.get(), n_kv, n_kv_used)
                : (fn != nullptr ? fn(buf.get(), n_kv, n_kv_used) : 0);
        if (r < 0) {
            // A refused grow is not something to continue past: the graph this batch would build reads cells
            // above the mapped extent, and that faults the GPU (it does not return an error).  The backend has
            // already logged the numbers; refuse loudly instead of hanging the card.
            GGML_ABORT("%s: the KV region cannot be grown to %u cells and a batch that needs more than the "
                       "mapped extent would fault the GPU.  Lower -c, raise LLAMA_KV_REGION_MAP_MAX_MIB, or "
                       "`--kv-region 0`.\n", __func__, n_kv);
        }
    }
}
//
// the KV cache's placement accounting and the ring placement (patch-restructure T5: moved out of
// `src/llama-kv-cache.cpp`; T7: the parking entry points left for `llama-kv-park.cpp`).
//

// the KV buffers' placement: the buffer sizes, the simulated sizes with `no_alloc` (patch-restructure T5:
// moved out of `memory_breakdown`, which adds the rotation constants).
std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::kv_memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;

    for (const auto & [ctx, buf] : ctxs_bufs.bufs) {
        if (!buf) {
            continue; // a KV stream pool that could not be allocated
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (ctxs_bufs.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }

    return ret;
}


// find_slot's ring scan: the free-cell search over `n_cells` from `head_cur`, plus the truncating-window
// cache's fallback that evicts the sequence's oldest cells when position-based reclaim cannot place the batch
// (patch-restructure T5: moved out of `find_slot`).  Returns false when nothing could be placed; `head_cur`
// and `idxs` are in/out.  `func` is `find_slot`'s name.
bool llama_kv_cache::find_slot_ring(const llama_ubatch & ubatch, llama_seq_id seq_id, const llama_kv_cells & cells,
        uint32_t n_cells, uint32_t n_test, uint32_t n_tokens, bool cont, uint32_t & head_cur,
        std::vector<uint32_t> & idxs, const char * func) const {
    // A TRUNCATING window cache (`swa_ring`, the MTP drafter's) can run out of position-reclaimable cells
    // while it is NOT full: an M-RoPE image chunk puts ~1k tokens on ONE temporal position, so
    // `seq_pos_max` barely moves while the batch eats cells, and the `win + batch` spare room runs out
    // mid-chunk with every remaining cell still inside the window (issue #297).  The window is a lossy
    // bound by design (the target verifies every proposal), so the second pass below makes it a TRUE
    // ring: when position-based reclaim cannot place the batch, the sequence's OLDEST cells are evicted.
    //
    // Only cells holding a position strictly BELOW every position this batch writes for the sequence are
    // evicted (`pos_first`), so `apply_ubatch`'s purge of the overwritten range can never reach a cell
    // this batch has just written -- which is what makes the eviction safe on a re-decode as well.
    llama_pos pos_first = -1;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] > 0 && ubatch.seq_id[i][0] == seq_id) {
            pos_first = pos_first < 0 ? ubatch.pos[i] : std::min(pos_first, ubatch.pos[i]);
        }
    }

    // one full scan of the ring, collecting cells for this sequence.  `evict_below` >= 0 additionally
    // accepts a cell of THIS sequence holding a position below it (the ring fallback described above).
    auto scan = [&](llama_pos evict_below) -> bool {
        uint32_t n_tested_scan = 0;

        while (true) {
            if (head_cur + n_test > n_cells) {
                n_tested_scan += n_cells - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested_scan++;

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos    pos_cell    = cells.pos_get(idx);
                    const llama_seq_id seq_id_cell = cells.seq_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    // SWA mask
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                        can_use = true;
                    }

                    // the truncating window's ring fallback (issue #297): the sequence's own oldest cells
                    if (!can_use && evict_below >= 0 && seq_id_cell == seq_id && pos_cell < evict_below) {
                        can_use = true;
                    }
                }

                if (can_use) {
                    idxs.push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (idxs.size() == n_tokens) {
                break;
            }

            if (cont) {
                idxs.clear();
            }

            if (n_tested_scan >= n_cells) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", func, n_tokens);
                return false;
            }
        }

        return true;
    };

    if (!scan(-1)) {
        idxs.clear();

        // the ring fallback: evict the sequence's oldest cells, but only as many as the batch needs and
        // only from below `pos_first`.  `nth_element` finds the age threshold the batch needs without
        // sorting the cache; cells sharing the threshold position are all eligible, which can evict a
        // few cells more than strictly needed (harmless: they are the oldest ones either way).
        bool ok = false;

        if (swa_ring && pos_first > 0) {
            std::vector<llama_pos> cand;
            cand.reserve(n_tokens + 256);

            for (uint32_t i = 0; i < n_cells; ++i) {
                if (!cells.is_empty(i) && cells.seq_count(i) == 1 && cells.seq_get(i) == seq_id) {
                    const llama_pos p = cells.pos_get(i);
                    if (p < pos_first) {
                        cand.push_back(p);
                    }
                }
            }

            if (cand.size() >= n_tokens) {
                std::nth_element(cand.begin(), cand.begin() + (n_tokens - 1), cand.end());
                const llama_pos thr = cand[n_tokens - 1];

                if (!swa_ring_reported) {
                    swa_ring_reported = true;
                    LLAMA_LOG_INFO("%s: draft window ring eviction is active: the position window could "
                            "not place a %u-token batch of seq %d (compressed / non-advancing positions, "
                            "e.g. an M-RoPE image chunk), so its oldest cells (pos <= %d) were evicted.  "
                            "The drafter's cache is lossy by design; the target verifies every token.\n",
                            func, n_tokens, (int) seq_id, (int) thr);
                } else {
                    LLAMA_LOG_DEBUG("%s: stream[%d], seq %d: ring fallback evicts cells with pos <= %d "
                            "(%zu candidates, %u needed)\n", func, seq_to_stream[seq_id], (int) seq_id,
                            (int) thr, cand.size(), n_tokens);
                }

                head_cur = 0;
                ok = scan(thr + 1);
                if (!ok) {
                    idxs.clear();
                }
            }
        }

        if (!ok) {
            return { };
        }
    }

    return true;
}

//
// the last whole function of this block: `get_n_kv_used` (the windowed KV's spill boundary and the pinned-RAM
// accounting follow the cells that EXIST, never the graph's padded extent -- issue #314 F7).  patch-restructure
// T5, moved VERBATIM; T7: the context's derived-mask forwards (block 05) left for `llama-kv-mask.cpp`.
//

uint32_t llama_kv_cache::get_n_kv_used(const slot_info & sinfo) const {
    // the cells that actually exist, with no padding: the windowed KV's spill boundary and the pinned-RAM
    // accounting follow this, never the graph's padded extent (issue #314 F7)
    uint32_t result = 0;
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];
        const uint32_t used = parked.empty() ? cells.used_max_p1() : cells.used_max_p1_below(park_bound());
        result = std::max(result, used);
    }
    return result;
}
