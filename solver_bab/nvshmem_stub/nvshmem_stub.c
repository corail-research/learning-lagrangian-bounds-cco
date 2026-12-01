/* Stub libnvshmem_host.so.3 — never called in practice: our use is
 * single-GPU GNN inference (no distributed multi-GPU communication).
 * libtorch_cuda.so has a hard NEEDED on libtorch_nvshmem.so (bundled in the
 * libtorch 2.13.0 zip), which itself has a hard NEEDED on libnvshmem_host.so.3
 * (missing from the cluster, no nvshmem module). This stub only provides the
 * versioned @NVSHMEM symbols needed for the dynamic loader to resolve
 * at startup — any actual call would crash, but no
 * path of our code calls these functions. */
int nvshmem_free(void) { return 0; }
int nvshmem_malloc(void) { return 0; }
int nvshmem_ptr(void) { return 0; }
int nvshmem_team_n_pes(void) { return 0; }
int nvshmem_team_split_strided(void) { return 0; }
int nvshmemid_hostlib_finalize(void) { return 0; }
int nvshmemid_hostlib_init_attr(void) { return 0; }
int nvshmemid_init_status(void) { return 0; }
int nvshmem_info_get_version(void) { return 0; }
int nvshmemx_alltoallmem_on_stream(void) { return 0; }
int nvshmemx_broadcastmem_on_stream(void) { return 0; }
int nvshmemx_cumodule_init(void) { return 0; }
int nvshmemx_getmem_on_stream(void) { return 0; }
int nvshmemx_get_uniqueid(void) { return 0; }
int nvshmemx_mc_ptr(void) { return 0; }
int nvshmemx_putmem_on_stream(void) { return 0; }
int nvshmemx_putmem_signal_on_stream(void) { return 0; }
int nvshmemx_set_attr_uniqueid_args(void) { return 0; }
int nvshmemx_signal_wait_until_on_stream(void) { return 0; }
