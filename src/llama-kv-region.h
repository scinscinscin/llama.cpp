// The KV cache's growable VMM region provider (patch-restructure T5: moved out of `src/llama-kv-cache.cpp`).
//
// The provider replaces the KV cache's single `cudaMalloc` with a growable VMM region: it reserves the KV's
// virtual address space up front and maps physical only for the cells a run reaches, so a captured graph's baked
// pointers stay valid and the slab's free-VRAM arithmetic stays exact.  It used to be a 429-line file-scope block
// inside `llama-kv-cache.cpp`; it lives here so a re-base only has to re-place the call sites, not re-resolve the
// provider.  (The attendance pool and the resident window that once lived here are retired -- the page-based KV
// stream is their replacement; see `llama-kv-stream.h`.)
//
// What is declared HERE is the cache-side half: the region buffer type a device offers and the grow hook.  The
// PUBLIC half (`llama_kv_region_is_enabled`) is declared in `llama-ext.h`, where the CLI/context surface lives.
#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// The backend hook the growable region provider resolves by proc-address.  `n_used` is the cells that actually
// exist, and the mapped extent never needs to exceed it.
typedef int (*llama_kv_region_grow_fn)(ggml_backend_buffer_t buffer, uint32_t n_cells, uint32_t n_used);

bool llama_kv_region_enabled(void);
ggml_backend_reg_t          llama_kv_region_dev_reg     (ggml_backend_dev_t dev);
ggml_backend_buffer_type_t  llama_kv_region_buft        (ggml_backend_dev_t dev);
llama_kv_region_grow_fn     llama_kv_region_grow_hook   (void);
