/*
 * cpu/compiler/runtime/compiler_runtime.c
 * Standalone Portable C11/AVX2+FMA3+F16C Non-Restoring Matrix & LLM Runtime
 *
 * Compiles with ZERO warnings under:
 *   gcc -std=c11 -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror
 * into BOTH:
 *   1. libnr_compiler.dll / libnr_compiler.so  (-shared -DNR_BUILD_DLL)
 *   2. nr_llm_runner.exe / nr_llm_runner       (-DNR_BUILD_CLI)
 *
 * ZERO external project dependencies. Portable Windows x64 + Linux POSIX.
 * Hardware-general: runtime CPUID check, dynamic physical core detection,
 * 1..128 thread atomic spin-pool, dynamic W_down/LM-Head deterministic chunks
 * (n_chunks = clamp(max(16, phys_cores), 1, dim/4) -> 1C==2C==4C==8C==TC==0.0),
 * 64-bit file I/O (>4 GB safe), 2 MB HugePages + automatic fallback.
 */

#if !defined(_WIN32)
  #ifndef _GNU_SOURCE
    #define _GNU_SOURCE
  #endif
  #ifndef _FILE_OFFSET_BITS
    #define _FILE_OFFSET_BITS 64
  #endif
#endif

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  #include <malloc.h>
#else
  #include <dirent.h>
  #include <pthread.h>
  #include <sched.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <time.h>
  #include <unistd.h>
#endif

#include "compiler_kernels.h"
#include "compiler_format.h"
#include "compiler_api.h"

#define NR_MAX_THREADS 128u
#define NR_MAX_CHUNKS  128u
#define NR_GEMM_K8     8u
#define NR_GEMM_K4     4u

/* ============================================================================
 * 1. Runtime CPUID ISA Verification (AVX2 + FMA + F16C)
 * ============================================================================ */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("no-avx,no-fma,no-f16c")))
#endif
NR_API int nr_rt_check_avx2(void) {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    __asm__ __volatile__(
        "cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(1u), "c"(0u)
    );
    const int has_fma     = (int)((ecx >> 12) & 1u);
    const int has_osxsave = (int)((ecx >> 27) & 1u);
    const int has_avx     = (int)((ecx >> 28) & 1u);
    const int has_f16c    = (int)((ecx >> 29) & 1u);
    if (!has_fma || !has_osxsave || !has_avx || !has_f16c) {
        return 0;
    }
    uint32_t xcr0_lo = 0u, xcr0_hi = 0u;
    __asm__ __volatile__(
        "xgetbv"
        : "=a"(xcr0_lo), "=d"(xcr0_hi)
        : "c"(0u)
    );
    (void)xcr0_hi;
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return 0;
    }
    eax = 0u; ebx = 0u; ecx = 0u; edx = 0u;
    __asm__ __volatile__(
        "cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(7u), "c"(0u)
    );
    const int has_avx2 = (int)((ebx >> 5) & 1u);
    return has_avx2 ? 1 : 0;
#else
    return 0;
#endif
}

/* ============================================================================
 * 2. Cross-Platform Memory, 64-Bit File I/O, Timer & HugePages Allocator
 * ============================================================================ */
static void *nr_aligned_alloc(size_t bytes, size_t align) {
    if (align < sizeof(void *)) align = sizeof(void *);
    size_t sz = (bytes == 0u) ? align : ((bytes + align - 1u) & ~(align - 1u));
#if defined(_WIN32)
    void *p = _aligned_malloc(sz, align);
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "ERROR: Out of memory allocating %llu bytes\n", (unsigned long long)sz);
        exit(3);
    }
    return p;
}

static void *nr_aligned_calloc(size_t bytes, size_t align) {
    size_t sz = (bytes == 0u) ? align : ((bytes + align - 1u) & ~(align - 1u));
    void *p = nr_aligned_alloc(sz, align);
    memset(p, 0, sz);
    return p;
}

static void nr_aligned_free(void *p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

#if defined(NR_BUILD_CLI)
static double nr_now_us(void) {
#if defined(_WIN32)
    static double s_qpc_inv_us = 0.0;
    if (s_qpc_inv_us == 0.0) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        s_qpc_inv_us = 1e6 / (double)freq.QuadPart;
    }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * s_qpc_inv_us;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

static int nr_fseek64(FILE *f, int64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, off, whence);
#else
    return fseeko(f, (off_t)off, whence);
#endif
}

static int64_t nr_ftell64(FILE *f) {
#if defined(_WIN32)
    return (int64_t)_ftelli64(f);
#else
    return (int64_t)ftello(f);
#endif
}

typedef struct {
    uint8_t *ptr;
    size_t   requested_bytes;
    size_t   alloc_bytes;
    int      is_hugepage;
} NrSlab;

typedef struct {
    int      requested;
    int      priv_attempted;
    int      priv_enabled;
    int      active;
    uint64_t large_page_min_bytes;
    uint64_t hugepages_bytes;
    uint64_t fallback_bytes;
} NrHugePageState;

#if defined(_WIN32)
typedef BOOL (WINAPI *FnOpenProcessToken)(HANDLE, DWORD, PHANDLE);
typedef BOOL (WINAPI *FnLookupPrivilegeValueA)(LPCSTR, LPCSTR, PLUID);
typedef BOOL (WINAPI *FnAdjustTokenPrivileges)(HANDLE, BOOL, PTOKEN_PRIVILEGES, DWORD, PTOKEN_PRIVILEGES, PDWORD);

static void nr_try_enable_lock_memory_privilege(NrHugePageState *hp) {
    if (hp->priv_attempted) return;
    hp->priv_attempted = 1;
    hp->priv_enabled = 0;

    HMODULE h_adv = LoadLibraryA("advapi32.dll");
    if (!h_adv) return;

    FARPROC p_open   = GetProcAddress(h_adv, "OpenProcessToken");
    FARPROC p_lookup = GetProcAddress(h_adv, "LookupPrivilegeValueA");
    FARPROC p_adjust = GetProcAddress(h_adv, "AdjustTokenPrivileges");
    if (!p_open || !p_lookup || !p_adjust) {
        FreeLibrary(h_adv);
        return;
    }

    FnOpenProcessToken fn_open = NULL;
    FnLookupPrivilegeValueA fn_lookup = NULL;
    FnAdjustTokenPrivileges fn_adjust = NULL;
    memcpy(&fn_open,   &p_open,   sizeof(fn_open));
    memcpy(&fn_lookup, &p_lookup, sizeof(fn_lookup));
    memcpy(&fn_adjust, &p_adjust, sizeof(fn_adjust));

    HANDLE h_tok = NULL;
    if (fn_open(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &h_tok)) {
        LUID luid;
        if (fn_lookup(NULL, "SeLockMemoryPrivilege", &luid)) {
            TOKEN_PRIVILEGES tp;
            tp.PrivilegeCount = 1;
            tp.Privileges[0].Luid = luid;
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
            SetLastError(ERROR_SUCCESS);
            if (fn_adjust(h_tok, FALSE, &tp, 0, NULL, NULL) && GetLastError() == ERROR_SUCCESS) {
                hp->priv_enabled = 1;
            }
        }
        CloseHandle(h_tok);
    }
    FreeLibrary(h_adv);
}
#endif

static void nr_hp_init(NrHugePageState *hp, int allow_hugepages) {
    memset(hp, 0, sizeof(*hp));
    hp->requested = allow_hugepages ? 1 : 0;
#if defined(_WIN32)
    hp->large_page_min_bytes = (uint64_t)GetLargePageMinimum();
#else
    hp->large_page_min_bytes = 2ULL * 1024ULL * 1024ULL;
#endif
}

static NrSlab nr_alloc_slab(size_t bytes, NrHugePageState *hp) {
    NrSlab slab;
    memset(&slab, 0, sizeof(slab));
    size_t min_bytes = (bytes == 0u) ? 64u : ((bytes + 63u) & ~((size_t)63u));
    slab.requested_bytes = bytes;

    if (hp && hp->requested && hp->large_page_min_bytes > 0ULL) {
        size_t lp = (size_t)hp->large_page_min_bytes;
        size_t rem = min_bytes % lp;
        size_t alloc_sz = (rem == 0u) ? min_bytes : (min_bytes + (lp - rem));
        if (alloc_sz >= min_bytes) {
#if defined(_WIN32)
            nr_try_enable_lock_memory_privilege(hp);
            void *p = VirtualAlloc(NULL, alloc_sz, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p != NULL) {
                slab.ptr = (uint8_t *)p;
                slab.alloc_bytes = alloc_sz;
                slab.is_hugepage = 1;
                hp->hugepages_bytes += (uint64_t)alloc_sz;
                hp->active = 1;
                return slab;
            }
#elif defined(MAP_HUGETLB)
            void *p = mmap(NULL, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
            if (p != MAP_FAILED) {
                slab.ptr = (uint8_t *)p;
                slab.alloc_bytes = alloc_sz;
                slab.is_hugepage = 1;
                hp->hugepages_bytes += (uint64_t)alloc_sz;
                hp->active = 1;
                return slab;
            }
#endif
        }
    }

    uint8_t *p = (uint8_t *)nr_aligned_alloc(min_bytes, 64u);
    slab.ptr = p;
    slab.alloc_bytes = min_bytes;
    slab.is_hugepage = 0;
    if (hp) {
        hp->fallback_bytes += (uint64_t)min_bytes;
    }
    return slab;
}

static void nr_free_slab(NrSlab *slab) {
    if (!slab || !slab->ptr) return;
    if (slab->is_hugepage) {
#if defined(_WIN32)
        VirtualFree(slab->ptr, 0, MEM_RELEASE);
#else
        munmap(slab->ptr, slab->alloc_bytes);
#endif
    } else {
        nr_aligned_free(slab->ptr);
    }
    memset(slab, 0, sizeof(*slab));
}

static void nr_print_hugepages_fields(const NrHugePageState *hp) {
    printf("\"hugepages_requested\": %s, \"hugepages_active\": %s, "
           "\"hugepages_bytes\": %llu, \"fallback_bytes\": %llu, \"large_page_min_bytes\": %llu",
           hp->requested ? "true" : "false",
           hp->active ? "true" : "false",
           (unsigned long long)hp->hugepages_bytes,
           (unsigned long long)hp->fallback_bytes,
           (unsigned long long)hp->large_page_min_bytes);
}
#endif /* NR_BUILD_CLI */

/* ============================================================================
 * 3. Portable Physical Core Discovery & 1..128 Thread Atomic Spin-Pool
 * ============================================================================ */
static uint32_t g_num_phys_cores = 0u;
static uint32_t g_num_logical_cpus = 0u;
#if defined(_WIN32)
static DWORD_PTR g_phys_masks[NR_MAX_THREADS];
static DWORD_PTR g_logical_masks[NR_MAX_THREADS];
#else
static int g_phys_cpu_ids[NR_MAX_THREADS];
static int g_logical_cpu_ids[NR_MAX_THREADS];
#endif

static void nr_detect_physical_cores(void) {
    if (g_num_phys_cores > 0u) return;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len == 0) {
        g_phys_masks[0] = 1ULL;
        g_logical_masks[0] = 1ULL;
        g_num_phys_cores = 1u;
        g_num_logical_cpus = 1u;
        return;
    }
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) {
        g_phys_masks[0] = 1ULL;
        g_logical_masks[0] = 1ULL;
        g_num_phys_cores = 1u;
        g_num_logical_cpus = 1u;
        return;
    }
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf,
            &len)) {
        free(buf);
        g_phys_masks[0] = 1ULL;
        g_logical_masks[0] = 1ULL;
        g_num_phys_cores = 1u;
        g_num_logical_cpus = 1u;
        return;
    }
    uint32_t count = 0u;
    DWORD_PTR smt_extra[NR_MAX_THREADS];
    uint32_t smt_count = 0u;
    DWORD off = 0;
    while (off < len && count < NR_MAX_THREADS) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
        if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount > 0) {
            KAFFINITY m = info->Processor.GroupMask[0].Mask;
            if (m != 0) {
                KAFFINITY lowest = m & (~m + 1ULL);
                g_phys_masks[count] = (DWORD_PTR)lowest;
                g_logical_masks[count] = (DWORD_PTR)lowest;
                count++;
                KAFFINITY rem = m & ~lowest;
                while (rem != 0 && smt_count < NR_MAX_THREADS) {
                    KAFFINITY nxt = rem & (~rem + 1ULL);
                    smt_extra[smt_count++] = (DWORD_PTR)nxt;
                    rem &= ~nxt;
                }
            }
        }
        off += info->Size;
    }
    free(buf);
    if (count == 0u) {
        g_phys_masks[0] = 1ULL;
        g_logical_masks[0] = 1ULL;
        g_num_phys_cores = 1u;
        g_num_logical_cpus = 1u;
    } else {
        g_num_phys_cores = count;
        uint32_t lcnt = count;
        for (uint32_t k = 0u; k < smt_count && lcnt < NR_MAX_THREADS; ++k) {
            g_logical_masks[lcnt++] = smt_extra[k];
        }
        g_num_logical_cpus = lcnt;
    }
#else
    /* Parse /sys/devices/system/cpu/cpu* topology: physical cores first, then SMT siblings */
    int seen_pkg[NR_MAX_THREADS];
    int seen_core[NR_MAX_THREADS];
    int smt_extra[NR_MAX_THREADS];
    uint32_t count = 0u, smt_count = 0u;
    long n_onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_onln < 1) n_onln = 1;
    if (n_onln > 1024) n_onln = 1024;
    for (long cpu = 0; cpu < n_onln; ++cpu) {
        char p_pkg[128], p_cid[128];
        snprintf(p_pkg, sizeof(p_pkg), "/sys/devices/system/cpu/cpu%ld/topology/physical_package_id", cpu);
        snprintf(p_cid, sizeof(p_cid), "/sys/devices/system/cpu/cpu%ld/topology/core_id", cpu);
        FILE *f1 = fopen(p_pkg, "r");
        FILE *f2 = fopen(p_cid, "r");
        if (!f1 || !f2) {
            if (f1) fclose(f1);
            if (f2) fclose(f2);
            continue;
        }
        int pkg = 0, cid = 0;
        int ok = (fscanf(f1, "%d", &pkg) == 1 && fscanf(f2, "%d", &cid) == 1);
        fclose(f1);
        fclose(f2);
        if (!ok) continue;
        int dup = 0;
        for (uint32_t k = 0u; k < count; ++k) {
            if (seen_pkg[k] == pkg && seen_core[k] == cid) {
                dup = 1;
                break;
            }
        }
        if (!dup && count < NR_MAX_THREADS) {
            seen_pkg[count] = pkg;
            seen_core[count] = cid;
            g_phys_cpu_ids[count] = (int)cpu;
            g_logical_cpu_ids[count] = (int)cpu;
            count++;
        } else if (dup && smt_count < NR_MAX_THREADS) {
            smt_extra[smt_count++] = (int)cpu;
        }
    }
    if (count == 0u) {
        uint32_t fallback = (n_onln >= 2) ? (uint32_t)(n_onln / 2) : 1u;
        if (fallback > NR_MAX_THREADS) fallback = NR_MAX_THREADS;
        for (uint32_t k = 0u; k < fallback; ++k) {
            g_phys_cpu_ids[k] = (int)k;
            g_logical_cpu_ids[k] = (int)k;
        }
        count = fallback;
        uint32_t lcnt = count;
        for (long cpu = (long)fallback; cpu < n_onln && lcnt < NR_MAX_THREADS; ++cpu) {
            g_logical_cpu_ids[lcnt++] = (int)cpu;
        }
        g_num_phys_cores = count;
        g_num_logical_cpus = lcnt;
    } else {
        g_num_phys_cores = count;
        uint32_t lcnt = count;
        for (uint32_t k = 0u; k < smt_count && lcnt < NR_MAX_THREADS; ++k) {
            g_logical_cpu_ids[lcnt++] = smt_extra[k];
        }
        g_num_logical_cpus = lcnt;
    }
#endif
}

NR_API uint32_t nr_rt_get_physical_cores(void) {
    nr_detect_physical_cores();
    return g_num_phys_cores;
}

/* Deterministic chunk count: independent of active thread count so 1C==2C==4C==8C==TC==0.0! */
static inline uint32_t nr_det_chunks_for_units(uint32_t n_units) {
    nr_detect_physical_cores();
    uint32_t base = (g_num_phys_cores > 16u) ? g_num_phys_cores : 16u;
    if (base > NR_MAX_CHUNKS) base = NR_MAX_CHUNKS;
    if (n_units == 0u) return 1u;
    return (n_units < base) ? n_units : base;
}

static inline void nr_compute_chunks_mult4(
    uint32_t dim, uint32_t n_chunks, uint32_t *ch_start, uint32_t *ch_len
) {
    uint32_t n_rg = dim / 4u;
    uint32_t base = n_rg / n_chunks;
    uint32_t rem  = n_rg % n_chunks;
    uint32_t off  = 0u;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        uint32_t l = (base + (c < rem ? 1u : 0u)) * 4u;
        ch_start[c] = off;
        ch_len[c]   = l;
        off += l;
    }
}

typedef void (*NrPoolTaskFn)(int tid, int nthreads, void *ctx);

typedef struct __attribute__((aligned(64))) {
    atomic_uint_fast64_t done_epoch;
    char pad[56];
} NrWorkerSlot;

#if defined(NR_BUILD_CLI)
  #define NR_POOL_HOT_SPINS 60000u
#else
  #define NR_POOL_HOT_SPINS 4000u
#endif

static struct {
    int initialized;
    int nthreads;
#if defined(_WIN32)
    HANDLE handles[NR_MAX_THREADS];
    SRWLOCK wake_lock;
    CONDITION_VARIABLE wake_cv;
#else
    pthread_t handles[NR_MAX_THREADS];
    int handle_valid[NR_MAX_THREADS];
    pthread_mutex_t wake_lock;
    pthread_cond_t wake_cv;
#endif
    atomic_uint_fast64_t epoch;
    atomic_int shutdown;
    atomic_int n_sleeping;
    NrPoolTaskFn task_fn;
    void *task_ctx;
    NrWorkerSlot slots[NR_MAX_THREADS];
} g_pool;

static inline void nr_pool_wake_if_sleeping(void) {
    if (atomic_load_explicit(&g_pool.n_sleeping, memory_order_seq_cst) > 0) {
#if defined(_WIN32)
        AcquireSRWLockExclusive(&g_pool.wake_lock);
        WakeAllConditionVariable(&g_pool.wake_cv);
        ReleaseSRWLockExclusive(&g_pool.wake_lock);
#else
        pthread_mutex_lock(&g_pool.wake_lock);
        pthread_cond_broadcast(&g_pool.wake_cv);
        pthread_mutex_unlock(&g_pool.wake_lock);
#endif
    }
}

#if defined(_WIN32)
static DWORD WINAPI nr_pool_worker_main(LPVOID arg) {
    int tid = (int)(intptr_t)arg;
#if defined(NR_BUILD_CLI)
    if (g_num_logical_cpus > 0u) {
        SetThreadAffinityMask(GetCurrentThread(), g_logical_masks[(uint32_t)tid % g_num_logical_cpus]);
    }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    uint64_t last_ep = 0;
    for (;;) {
        uint64_t ep = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
        uint32_t spins = 0u;
        while (ep == last_ep) {
            if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) return 0;
            if (spins < NR_POOL_HOT_SPINS) {
                _mm_pause();
                spins++;
            } else {
                AcquireSRWLockExclusive(&g_pool.wake_lock);
                atomic_fetch_add_explicit(&g_pool.n_sleeping, 1, memory_order_seq_cst);
                ep = atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst);
                while (ep == last_ep && !atomic_load_explicit(&g_pool.shutdown, memory_order_seq_cst)) {
                    SleepConditionVariableSRW(&g_pool.wake_cv, &g_pool.wake_lock, INFINITE, 0);
                    ep = atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst);
                }
                atomic_fetch_sub_explicit(&g_pool.n_sleeping, 1, memory_order_seq_cst);
                ReleaseSRWLockExclusive(&g_pool.wake_lock);
                spins = 0u;
                break;
            }
            ep = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
        }
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) return 0;
        last_ep = ep;
        g_pool.task_fn(tid, g_pool.nthreads, g_pool.task_ctx);
        atomic_store_explicit(&g_pool.slots[tid].done_epoch, ep, memory_order_release);
    }
}
#else
static void *nr_pool_worker_main(void *arg) {
    int tid = (int)(intptr_t)arg;
#if defined(NR_BUILD_CLI)
    if (g_num_logical_cpus > 0u) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(g_logical_cpu_ids[(uint32_t)tid % g_num_logical_cpus], &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }
#endif
    uint64_t last_ep = 0;
    for (;;) {
        uint64_t ep = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
        uint32_t spins = 0u;
        while (ep == last_ep) {
            if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) return NULL;
            if (spins < NR_POOL_HOT_SPINS) {
                _mm_pause();
                spins++;
            } else {
                pthread_mutex_lock(&g_pool.wake_lock);
                atomic_fetch_add_explicit(&g_pool.n_sleeping, 1, memory_order_seq_cst);
                ep = atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst);
                while (ep == last_ep && !atomic_load_explicit(&g_pool.shutdown, memory_order_seq_cst)) {
                    pthread_cond_wait(&g_pool.wake_cv, &g_pool.wake_lock);
                    ep = atomic_load_explicit(&g_pool.epoch, memory_order_seq_cst);
                }
                atomic_fetch_sub_explicit(&g_pool.n_sleeping, 1, memory_order_seq_cst);
                pthread_mutex_unlock(&g_pool.wake_lock);
                spins = 0u;
                break;
            }
            ep = atomic_load_explicit(&g_pool.epoch, memory_order_acquire);
        }
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_acquire)) return NULL;
        last_ep = ep;
        g_pool.task_fn(tid, g_pool.nthreads, g_pool.task_ctx);
        atomic_store_explicit(&g_pool.slots[tid].done_epoch, ep, memory_order_release);
    }
}
#endif

NR_API void nr_rt_shutdown(void) {
    if (!g_pool.initialized) return;
    int nt = g_pool.nthreads;
    atomic_store_explicit(&g_pool.shutdown, 1, memory_order_seq_cst);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_seq_cst);
#if defined(_WIN32)
    AcquireSRWLockExclusive(&g_pool.wake_lock);
    WakeAllConditionVariable(&g_pool.wake_cv);
    ReleaseSRWLockExclusive(&g_pool.wake_lock);
#else
    pthread_mutex_lock(&g_pool.wake_lock);
    pthread_cond_broadcast(&g_pool.wake_cv);
    pthread_mutex_unlock(&g_pool.wake_lock);
#endif
    for (int t = 1; t < nt; ++t) {
#if defined(_WIN32)
        if (g_pool.handles[t]) {
            WaitForSingleObject(g_pool.handles[t], 2000);
            CloseHandle(g_pool.handles[t]);
            g_pool.handles[t] = NULL;
        }
#else
        if (g_pool.handle_valid[t]) {
            pthread_join(g_pool.handles[t], NULL);
            g_pool.handle_valid[t] = 0;
        }
#endif
    }
#if !defined(_WIN32)
    pthread_cond_destroy(&g_pool.wake_cv);
    pthread_mutex_destroy(&g_pool.wake_lock);
#endif
    g_pool.initialized = 0;
    g_pool.nthreads = 0;
}

NR_API int nr_rt_init(uint32_t n_threads) {
    if (!nr_rt_check_avx2()) {
        fprintf(stderr, "ERROR: Host CPU does not support required AVX2 + FMA + F16C instruction sets.\n");
        return -1;
    }
    nr_detect_physical_cores();
    uint32_t nt = (n_threads == 0u) ? g_num_phys_cores : n_threads;
    if (nt > NR_MAX_THREADS) nt = NR_MAX_THREADS;
    if (nt < 1u) nt = 1u;

    if (g_pool.initialized) {
        if ((uint32_t)g_pool.nthreads == nt) return 0;
        nr_rt_shutdown();
    }

    g_pool.nthreads = (int)nt;
    atomic_store(&g_pool.epoch, 0);
    atomic_store(&g_pool.shutdown, 0);
    atomic_store(&g_pool.n_sleeping, 0);
#if defined(_WIN32)
    InitializeSRWLock(&g_pool.wake_lock);
    InitializeConditionVariable(&g_pool.wake_cv);
#if defined(NR_BUILD_CLI)
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    if (g_num_phys_cores > 0u) {
        SetThreadAffinityMask(GetCurrentThread(), g_phys_masks[0]);
    }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    for (int t = 1; t < (int)nt; ++t) {
        atomic_store(&g_pool.slots[t].done_epoch, 0);
        g_pool.handles[t] = CreateThread(NULL, 0, nr_pool_worker_main, (LPVOID)(intptr_t)t, 0, NULL);
    }
    if (nt > 1u) Sleep(1);
#else
    pthread_mutex_init(&g_pool.wake_lock, NULL);
    pthread_cond_init(&g_pool.wake_cv, NULL);
#if defined(NR_BUILD_CLI)
    if (g_num_phys_cores > 0u) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(g_phys_cpu_ids[0], &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }
#endif
    for (int t = 1; t < (int)nt; ++t) {
        atomic_store(&g_pool.slots[t].done_epoch, 0);
        if (pthread_create(&g_pool.handles[t], NULL, nr_pool_worker_main, (void *)(intptr_t)t) == 0) {
            g_pool.handle_valid[t] = 1;
        }
    }
#endif
    g_pool.initialized = 1;
    return 0;
}

NR_API uint32_t nr_rt_get_num_threads(void) {
    return g_pool.initialized ? (uint32_t)g_pool.nthreads : 1u;
}

static inline void nr_pool_run(NrPoolTaskFn fn, void *ctx) {
    int nt = g_pool.initialized ? g_pool.nthreads : 1;
    if (nt <= 1) {
        fn(0, 1, ctx);
        return;
    }
    g_pool.task_fn = fn;
    g_pool.task_ctx = ctx;
    uint64_t ep = atomic_load_explicit(&g_pool.epoch, memory_order_relaxed) + 1;
    atomic_store_explicit(&g_pool.epoch, ep, memory_order_seq_cst);
    nr_pool_wake_if_sleeping();
    fn(0, nt, ctx);
    for (int t = 1; t < nt; ++t) {
        while (atomic_load_explicit(&g_pool.slots[t].done_epoch, memory_order_acquire) < ep) {
            _mm_pause();
        }
    }
}

/* Single-thread fast path for tiny L1/L2 matrices (1C == TC == 0.0 bit-identical). */
static inline void nr_pool_run_work(NrPoolTaskFn fn, void *ctx, uint64_t work_elems) {
    if (work_elems <= 262144ULL) {
        fn(0, 1, ctx);
        return;
    }
    nr_pool_run(fn, ctx);
}

static inline void nr_partition_u32(int tid, int nt, uint32_t total, uint32_t *s_out, uint32_t *n_out) {
    uint32_t s0 = (uint32_t)(((uint64_t)tid * (uint64_t)total) / (uint64_t)nt);
    uint32_t s1 = (uint32_t)(((uint64_t)(tid + 1) * (uint64_t)total) / (uint64_t)nt);
    *s_out = s0;
    *n_out = s1 - s0;
}

/* ============================================================================
 * 4. Shared AVX2 Primitives, WHT (blk128 & hh1_wd1), Prep & Panel Packing
 * ============================================================================ */
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0x4E));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, 0xB1));
    return _mm_cvtss_f32(m);
}

static inline float hmin256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_shuffle_ps(m, m, 0x4E));
    m = _mm_min_ps(m, _mm_shuffle_ps(m, m, 0xB1));
    return _mm_cvtss_f32(m);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static inline float nr_bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline void avx2_add_vec_f32(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

static inline __m256 avx2_fast_exp_ps(__m256 x) {
    const __m256 c_lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 c_hi = _mm256_set1_ps(88.3762626647949f);
    const __m256 c_log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 c_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_max_ps(_mm256_min_ps(x, c_hi), c_lo);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, c_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, c_ln2_hi, x);
    r = _mm256_fnmadd_ps(fx, c_ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i ki = _mm256_cvtps_epi32(fx);
    ki = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

static inline void avx2_swiglu_chunk(const float *gate, const float *up, float *out, uint32_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = avx2_fast_exp_ps(_mm256_xor_ps(g, sign_mask));
        __m256 sig = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(sig, u));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* SplitMix64 matching primitives.py::make_global_sign_masks bit-for-bit */
static inline uint64_t nr_splitmix64_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void nr_init_s1_sign_xor(uint32_t N, uint32_t tag, uint32_t *s1_xor) {
    uint64_t st1 = 0x9E3779B97F4A7C15ULL
                 ^ ((uint64_t)N * 0x100000001B3ULL)
                 ^ ((uint64_t)tag * 0x517CC1B727220A95ULL);
    for (uint32_t i = 0u; i < N; i += 64u) {
        uint64_t w1 = nr_splitmix64_next(&st1);
        uint32_t lim = (N - i < 64u) ? (N - i) : 64u;
        for (uint32_t bit = 0u; bit < lim; ++bit) {
            s1_xor[i + bit] = ((w1 >> bit) & 1ULL) ? 0x80000000u : 0u;
        }
    }
}

/* Pure AVX2 128-point Sylvester WHT butterfly (in-register across all 16 YMMs) */
static inline void avx2_wht128_block(const float *in, float *out, const uint32_t *sign_xor) {
    const __m256 s_odd = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, (int)0x80000000u, 0, (int)0x80000000u, 0, (int)0x80000000u, 0, (int)0x80000000u));
    const __m256 s_hi2 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, (int)0x80000000u, (int)0x80000000u, 0, 0, (int)0x80000000u, (int)0x80000000u));
    const __m256 s_hi4 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, 0, 0, (int)0x80000000u, (int)0x80000000u, (int)0x80000000u, (int)0x80000000u));
    const __m256 vnorm = _mm256_set1_ps(0.08838834764831845f);

    __m256 v[16];
    if (sign_xor) {
        for (int k = 0; k < 16; ++k) {
            __m256 x = _mm256_loadu_ps(in + k * 8);
            __m256 m = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(sign_xor + k * 8)));
            x = _mm256_xor_ps(x, m);
            __m256 sw0 = _mm256_permute_ps(x, 0xB1);
            x = _mm256_add_ps(_mm256_xor_ps(x, s_odd), sw0);
            __m256 sw1 = _mm256_permute_ps(x, 0x4E);
            x = _mm256_add_ps(_mm256_xor_ps(x, s_hi2), sw1);
            __m256 sw2 = _mm256_permute2f128_ps(x, x, 0x01);
            v[k] = _mm256_add_ps(_mm256_xor_ps(x, s_hi4), sw2);
        }
    } else {
        for (int k = 0; k < 16; ++k) {
            __m256 x = _mm256_loadu_ps(in + k * 8);
            __m256 sw0 = _mm256_permute_ps(x, 0xB1);
            x = _mm256_add_ps(_mm256_xor_ps(x, s_odd), sw0);
            __m256 sw1 = _mm256_permute_ps(x, 0x4E);
            x = _mm256_add_ps(_mm256_xor_ps(x, s_hi2), sw1);
            __m256 sw2 = _mm256_permute2f128_ps(x, x, 0x01);
            v[k] = _mm256_add_ps(_mm256_xor_ps(x, s_hi4), sw2);
        }
    }
    for (int k = 0; k < 16; k += 2) {
        __m256 a = v[k], b = v[k + 1];
        v[k] = _mm256_add_ps(a, b);
        v[k + 1] = _mm256_sub_ps(a, b);
    }
    for (int k = 0; k < 16; k += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = v[k + j], b = v[k + j + 2];
            v[k + j] = _mm256_add_ps(a, b);
            v[k + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    for (int k = 0; k < 16; k += 8) {
        for (int j = 0; j < 4; ++j) {
            __m256 a = v[k + j], b = v[k + j + 4];
            v[k + j] = _mm256_add_ps(a, b);
            v[k + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    for (int j = 0; j < 8; ++j) {
        __m256 a = v[j], b = v[j + 8];
        _mm256_storeu_ps(out + j * 8,       _mm256_mul_ps(_mm256_add_ps(a, b), vnorm));
        _mm256_storeu_ps(out + (j + 8) * 8, _mm256_mul_ps(_mm256_sub_ps(a, b), vnorm));
    }
}

static inline void avx2_wht128_block_postsign(const float *in, float *out, const uint32_t *post_sign_xor) {
    const __m256 s_odd = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, (int)0x80000000u, 0, (int)0x80000000u, 0, (int)0x80000000u, 0, (int)0x80000000u));
    const __m256 s_hi2 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, (int)0x80000000u, (int)0x80000000u, 0, 0, (int)0x80000000u, (int)0x80000000u));
    const __m256 s_hi4 = _mm256_castsi256_ps(_mm256_setr_epi32(
        0, 0, 0, 0, (int)0x80000000u, (int)0x80000000u, (int)0x80000000u, (int)0x80000000u));
    const __m256 vnorm = _mm256_set1_ps(0.08838834764831845f);

    __m256 v[16];
    for (int k = 0; k < 16; ++k) {
        __m256 x = _mm256_loadu_ps(in + k * 8);
        __m256 sw0 = _mm256_permute_ps(x, 0xB1);
        x = _mm256_add_ps(_mm256_xor_ps(x, s_odd), sw0);
        __m256 sw1 = _mm256_permute_ps(x, 0x4E);
        x = _mm256_add_ps(_mm256_xor_ps(x, s_hi2), sw1);
        __m256 sw2 = _mm256_permute2f128_ps(x, x, 0x01);
        v[k] = _mm256_add_ps(_mm256_xor_ps(x, s_hi4), sw2);
    }
    for (int k = 0; k < 16; k += 2) {
        __m256 a = v[k], b = v[k + 1];
        v[k] = _mm256_add_ps(a, b);
        v[k + 1] = _mm256_sub_ps(a, b);
    }
    for (int k = 0; k < 16; k += 4) {
        for (int j = 0; j < 2; ++j) {
            __m256 a = v[k + j], b = v[k + j + 2];
            v[k + j] = _mm256_add_ps(a, b);
            v[k + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    for (int k = 0; k < 16; k += 8) {
        for (int j = 0; j < 4; ++j) {
            __m256 a = v[k + j], b = v[k + j + 4];
            v[k + j] = _mm256_add_ps(a, b);
            v[k + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    for (int j = 0; j < 8; ++j) {
        __m256 a = v[j], b = v[j + 8];
        __m256 y0 = _mm256_mul_ps(_mm256_add_ps(a, b), vnorm);
        __m256 y1 = _mm256_mul_ps(_mm256_sub_ps(a, b), vnorm);
        __m256 m0 = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(post_sign_xor + j * 8)));
        __m256 m1 = _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i *)(post_sign_xor + (j + 8) * 8)));
        _mm256_storeu_ps(out + j * 8,       _mm256_xor_ps(y0, m0));
        _mm256_storeu_ps(out + (j + 8) * 8, _mm256_xor_ps(y1, m1));
    }
}

static inline void avx2_householder_B_inplace(float *x, uint32_t B) {
    const __m256 vscale = _mm256_set1_ps(2.0f / (float)B);
    for (uint32_t j = 0u; j < 128u; j += 16u) {
        __m256 s0 = _mm256_loadu_ps(x + j);
        __m256 s1 = _mm256_loadu_ps(x + j + 8u);
        for (uint32_t b = 1u; b < B; ++b) {
            const float *xb = x + (size_t)b * 128u + j;
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(xb));
            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(xb + 8u));
        }
        s0 = _mm256_mul_ps(s0, vscale);
        s1 = _mm256_mul_ps(s1, vscale);
        for (uint32_t b = 0u; b < B; ++b) {
            float *xb = x + (size_t)b * 128u + j;
            _mm256_storeu_ps(xb,      _mm256_sub_ps(_mm256_loadu_ps(xb), s0));
            _mm256_storeu_ps(xb + 8u, _mm256_sub_ps(_mm256_loadu_ps(xb + 8u), s1));
        }
    }
}

static void nr_wht_forward(
    const float *in, float *out, uint32_t B, uint32_t rot_mode, const uint32_t *s1_xor
) {
    if (rot_mode == NR_ROT_NONE) {
        if (in != out) memcpy(out, in, (size_t)B * 128u * sizeof(float));
        return;
    }
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t *sx = s1_xor ? (s1_xor + (size_t)b * 128u) : NULL;
        avx2_wht128_block(in + (size_t)b * 128u, out + (size_t)b * 128u, sx);
    }
    if (rot_mode == NR_ROT_HH1_WD1) {
        avx2_householder_B_inplace(out, B);
    }
}

static void nr_wht_inverse(
    const float *in, float *out, float *tmp, uint32_t B, uint32_t rot_mode, const uint32_t *s1_xor
) {
    if (rot_mode == NR_ROT_NONE) {
        if (in != out) memcpy(out, in, (size_t)B * 128u * sizeof(float));
        return;
    }
    if (rot_mode == NR_ROT_HH1_WD1) {
        float *work = (tmp != NULL) ? tmp : out;
        if (work != in) memcpy(work, in, (size_t)B * 128u * sizeof(float));
        avx2_householder_B_inplace(work, B);
        for (uint32_t b = 0u; b < B; ++b) {
            if (s1_xor) {
                avx2_wht128_block_postsign(work + (size_t)b * 128u, out + (size_t)b * 128u, s1_xor + (size_t)b * 128u);
            } else {
                avx2_wht128_block(work + (size_t)b * 128u, out + (size_t)b * 128u, NULL);
            }
        }
        return;
    }
    /* NR_ROT_BLK128 */
    for (uint32_t b = 0u; b < B; ++b) {
        if (s1_xor) {
            avx2_wht128_block_postsign(in + (size_t)b * 128u, out + (size_t)b * 128u, s1_xor + (size_t)b * 128u);
        } else {
            avx2_wht128_block(in + (size_t)b * 128u, out + (size_t)b * 128u, NULL);
        }
    }
}

/* Batch=1 adaptive 1-limb / 2-limb Block-128 activation quantizer */
typedef struct {
    int8_t   *x_hi;
    int8_t   *x_lo;
    float    *scale_x;
    int32_t  *corr;
    int32_t  *corr255;
    uint16_t *idx_1l;
    uint16_t *idx_2l;
    uint32_t  n_1l;
    uint32_t  n_2l;
    uint32_t  n_blks;
    uint32_t  n_blks_pad;
} NrPrep1;

static void nr_prep1_alloc(NrPrep1 *p, uint32_t n_blks) {
    memset(p, 0, sizeof(*p));
    uint32_t nb_pad = (n_blks + 7u) & ~7u;
    if (nb_pad == 0u) nb_pad = 8u;
    size_t n_elem = (size_t)n_blks * 128u;
    if (n_elem == 0u) n_elem = 128u;

    p->x_hi    = (int8_t *)nr_aligned_calloc(n_elem, 32u);
    p->x_lo    = (int8_t *)nr_aligned_calloc(n_elem, 32u);
    p->scale_x = (float *)nr_aligned_calloc((size_t)nb_pad * sizeof(float), 32u);
    p->corr    = (int32_t *)nr_aligned_calloc((size_t)nb_pad * sizeof(int32_t), 32u);
    p->corr255 = (int32_t *)nr_aligned_calloc((size_t)nb_pad * sizeof(int32_t), 32u);
    p->idx_1l  = (uint16_t *)nr_aligned_calloc((size_t)nb_pad * sizeof(uint16_t), 32u);
    p->idx_2l  = (uint16_t *)nr_aligned_calloc((size_t)nb_pad * sizeof(uint16_t), 32u);
    p->n_blks = n_blks;
    p->n_blks_pad = nb_pad;
}

static void nr_prep1_free(NrPrep1 *p) {
    nr_aligned_free(p->idx_2l);
    nr_aligned_free(p->idx_1l);
    nr_aligned_free(p->corr255);
    nr_aligned_free(p->corr);
    nr_aligned_free(p->scale_x);
    nr_aligned_free(p->x_lo);
    nr_aligned_free(p->x_hi);
    memset(p, 0, sizeof(*p));
}

static void nr_prep1_compute(const float *x_rot, NrPrep1 *out, uint32_t n_blks) {
    out->n_1l = 0u;
    out->n_2l = 0u;
    out->n_blks = n_blks;
    for (uint32_t b = n_blks; b < out->n_blks_pad; ++b) {
        out->scale_x[b] = 0.0f;
        out->corr[b] = 0;
        out->corr255[b] = 0;
    }

    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vinv64 = _mm256_set1_ps(1.0f / 64.0f);
    const __m256i vmin63 = _mm256_set1_epi32(-63);
    const __m256i vmax63 = _mm256_set1_epi32(63);
    const __m256i vmin2047 = _mm256_set1_epi32(-2047);
    const __m256i vmax2047 = _mm256_set1_epi32(2047);
    const float crest_thr = 20.25f / 128.0f; /* crest > 4.5 */

    for (uint32_t b = 0u; b < n_blks; ++b) {
        const float *xb = x_rot + (size_t)b * 128u;
        __m256 mx0 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
        __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            __m256 v0 = _mm256_loadu_ps(xb + i);
            __m256 v1 = _mm256_loadu_ps(xb + i + 8);
            sq0 = _mm256_fmadd_ps(v0, v0, sq0);
            sq1 = _mm256_fmadd_ps(v1, v1, sq1);
            mx0 = _mm256_max_ps(mx0, _mm256_and_ps(v0, absmask));
            mx1 = _mm256_max_ps(mx1, _mm256_and_ps(v1, absmask));
        }
        float mx = hmax256_ps(_mm256_max_ps(mx0, mx1));
        if (!(mx > 1e-30f)) {
            out->scale_x[b] = 0.0f;
            out->corr[b] = 0;
            out->corr255[b] = 0;
            continue;
        }
        float sum_sq = hsum256_ps(_mm256_add_ps(sq0, sq1));
        int8_t *hi_dst = out->x_hi + (size_t)b * 128u;

        if ((mx * mx) > (crest_thr * sum_sq)) {
            out->idx_2l[out->n_2l++] = (uint16_t)b;
            out->scale_x[b] = mx * (1.0f / 2047.0f);
            __m256 vinv = _mm256_set1_ps(2047.0f / mx);
            int8_t *lo_dst = out->x_lo + (size_t)b * 128u;
            __m256i vsum_xi = _mm256_setzero_si256();
            for (int off = 0; off < 128; off += 32) {
                __m256i h[4], l[4];
                for (int k = 0; k < 4; ++k) {
                    __m256i xi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + k * 8), vinv));
                    xi = _mm256_min_epi32(_mm256_max_epi32(xi, vmin2047), vmax2047);
                    vsum_xi = _mm256_add_epi32(vsum_xi, xi);
                    __m256i hi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(xi), vinv64));
                    __m256i lo = _mm256_sub_epi32(xi, _mm256_slli_epi32(hi, 6));
                    h[k] = hi;
                    l[k] = lo;
                }
                _mm256_store_si256((__m256i *)(hi_dst + off),
                    _mm256_packs_epi16(_mm256_packs_epi32(h[0], h[1]), _mm256_packs_epi32(h[2], h[3])));
                _mm256_store_si256((__m256i *)(lo_dst + off),
                    _mm256_packs_epi16(_mm256_packs_epi32(l[0], l[1]), _mm256_packs_epi32(l[2], l[3])));
            }
            int32_t sx_sum = hsum256_epi32(vsum_xi);
            out->corr[b] = 128 * sx_sum;
            out->corr255[b] = 255 * sx_sum;
        } else {
            out->idx_1l[out->n_1l++] = (uint16_t)b;
            out->scale_x[b] = mx * (1.0f / 63.0f);
            __m256 vinv = _mm256_set1_ps(63.0f / mx);
            __m256i vsum_q = _mm256_setzero_si256();
            for (int off = 0; off < 128; off += 32) {
                __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 0),  vinv)), vmin63), vmax63);
                __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 8),  vinv)), vmin63), vmax63);
                __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 16), vinv)), vmin63), vmax63);
                __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 24), vinv)), vmin63), vmax63);
                vsum_q = _mm256_add_epi32(vsum_q, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
                _mm256_store_si256((__m256i *)(hi_dst + off),
                    _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3)));
            }
            int32_t sx_sum = hsum256_epi32(vsum_q);
            out->corr[b] = 128 * sx_sum;
            out->corr255[b] = 255 * sx_sum;
        }
    }
}

/* Batch-K=8 Packed Activation Panel: x_hi/x_lo [n_blks][4][8][32], scale_x/corr [n_blks][8] */
typedef struct {
    int8_t   *x_hi;
    int8_t   *x_lo;
    float    *scale_x;
    int32_t  *corr;
    int32_t  *corr255;
    uint16_t *idx_1l;
    uint16_t *idx_2l;
    uint32_t  n_1l;
    uint32_t  n_2l;
    uint32_t  n_blks;
    uint32_t  k_cur;
} NrGemmPanelK8;

static void nr_panel8_alloc(NrGemmPanelK8 *p, uint32_t n_blks) {
    memset(p, 0, sizeof(*p));
    size_t x_bytes = (size_t)n_blks * 128u * 8u;
    size_t sc_cnt  = (size_t)n_blks * 8u;
    p->x_hi    = (int8_t *)nr_aligned_calloc(x_bytes, 32u);
    p->x_lo    = (int8_t *)nr_aligned_calloc(x_bytes, 32u);
    p->scale_x = (float *)nr_aligned_calloc(sc_cnt * sizeof(float), 32u);
    p->corr    = (int32_t *)nr_aligned_calloc(sc_cnt * sizeof(int32_t), 32u);
    p->corr255 = (int32_t *)nr_aligned_calloc(sc_cnt * sizeof(int32_t), 32u);
    p->idx_1l  = (uint16_t *)nr_aligned_calloc((size_t)(n_blks + 1u) * sizeof(uint16_t), 32u);
    p->idx_2l  = (uint16_t *)nr_aligned_calloc((size_t)(n_blks + 1u) * sizeof(uint16_t), 32u);
    p->n_blks  = n_blks;
}

static void nr_panel8_free(NrGemmPanelK8 *p) {
    nr_aligned_free(p->idx_2l);
    nr_aligned_free(p->idx_1l);
    nr_aligned_free(p->corr255);
    nr_aligned_free(p->corr);
    nr_aligned_free(p->scale_x);
    nr_aligned_free(p->x_lo);
    nr_aligned_free(p->x_hi);
    memset(p, 0, sizeof(*p));
}

static void nr_panel8_compute(
    const float *x_rot_batch, uint32_t ld_x, uint32_t k_cur, uint32_t n_blks, NrGemmPanelK8 *out
) {
    const uint32_t K = 8u;
    out->n_1l = 0u;
    out->n_2l = 0u;
    out->n_blks = n_blks;
    out->k_cur = k_cur;

    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vinv64 = _mm256_set1_ps(1.0f / 64.0f);
    const __m256i vmin63 = _mm256_set1_epi32(-63);
    const __m256i vmax63 = _mm256_set1_epi32(63);
    const __m256i vmin2047 = _mm256_set1_epi32(-2047);
    const __m256i vmax2047 = _mm256_set1_epi32(2047);
    const __m256i v31 = _mm256_set1_epi32(31);
    const __m256i vm31 = _mm256_set1_epi32(-31);
    const __m256i vone = _mm256_set1_epi32(1);
    const __m256i vzero = _mm256_setzero_si256();
    const float crest_thr = 20.25f / 128.0f;

    const size_t blk_x_bytes = 128u * 8u;
    const size_t chk_x_bytes = 32u * 8u;

    for (uint32_t b = 0u; b < n_blks; ++b) {
        float mxs[8];
        int is_2l[8];
        int any_2l = 0;

        for (uint32_t k = 0u; k < k_cur; ++k) {
            const float *xb = x_rot_batch + (size_t)k * (size_t)ld_x + (size_t)b * 128u;
            __m256 mx0 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
            __m256 sq0 = _mm256_setzero_ps(), sq1 = _mm256_setzero_ps();
            for (int i = 0; i < 128; i += 16) {
                __m256 v0 = _mm256_loadu_ps(xb + i);
                __m256 v1 = _mm256_loadu_ps(xb + i + 8);
                sq0 = _mm256_fmadd_ps(v0, v0, sq0);
                sq1 = _mm256_fmadd_ps(v1, v1, sq1);
                mx0 = _mm256_max_ps(mx0, _mm256_and_ps(v0, absmask));
                mx1 = _mm256_max_ps(mx1, _mm256_and_ps(v1, absmask));
            }
            float mx = hmax256_ps(_mm256_max_ps(mx0, mx1));
            mxs[k] = mx;
            if (mx > 1e-30f) {
                float sum_sq = hsum256_ps(_mm256_add_ps(sq0, sq1));
                is_2l[k] = ((mx * mx) > (crest_thr * sum_sq)) ? 1 : 0;
                any_2l |= is_2l[k];
            } else {
                is_2l[k] = 0;
            }
        }

        int8_t  *hi_blk   = out->x_hi + (size_t)b * blk_x_bytes;
        int8_t  *lo_blk   = out->x_lo + (size_t)b * blk_x_bytes;
        float   *sc_blk   = out->scale_x + (size_t)b * K;
        int32_t *c_blk    = out->corr + (size_t)b * K;
        int32_t *c255_blk = out->corr255 + (size_t)b * K;

        if (!any_2l) {
            out->idx_1l[out->n_1l++] = (uint16_t)b;
            for (uint32_t k = 0u; k < k_cur; ++k) {
                float mx = mxs[k];
                if (!(mx > 1e-30f)) {
                    sc_blk[k] = 0.0f; c_blk[k] = 0; c255_blk[k] = 0;
                    for (int c = 0; c < 4; ++c)
                        _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u), vzero);
                    continue;
                }
                const float *xb = x_rot_batch + (size_t)k * (size_t)ld_x + (size_t)b * 128u;
                sc_blk[k] = mx * (1.0f / 63.0f);
                __m256 vinv = _mm256_set1_ps(63.0f / mx);
                __m256i vsum_q = vzero;
                for (int c = 0; c < 4; ++c) {
                    int off = c * 32;
                    __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 0),  vinv)), vmin63), vmax63);
                    __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 8),  vinv)), vmin63), vmax63);
                    __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 16), vinv)), vmin63), vmax63);
                    __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + 24), vinv)), vmin63), vmax63);
                    vsum_q = _mm256_add_epi32(vsum_q, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
                    _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u),
                        _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3)));
                }
                int32_t sx_sum = hsum256_epi32(vsum_q);
                c_blk[k] = 128 * sx_sum;
                c255_blk[k] = 255 * sx_sum;
            }
            for (uint32_t k = k_cur; k < K; ++k) {
                sc_blk[k] = 0.0f; c_blk[k] = 0; c255_blk[k] = 0;
                for (int c = 0; c < 4; ++c)
                    _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u), vzero);
            }
        } else {
            out->idx_2l[out->n_2l++] = (uint16_t)b;
            for (uint32_t k = 0u; k < k_cur; ++k) {
                float mx = mxs[k];
                if (!(mx > 1e-30f)) {
                    sc_blk[k] = 0.0f; c_blk[k] = 0; c255_blk[k] = 0;
                    for (int c = 0; c < 4; ++c) {
                        _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u), vzero);
                        _mm256_store_si256((__m256i *)(lo_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u), vzero);
                    }
                    continue;
                }
                const float *xb = x_rot_batch + (size_t)k * (size_t)ld_x + (size_t)b * 128u;
                if (is_2l[k]) {
                    sc_blk[k] = mx * (1.0f / 2047.0f);
                    __m256 vinv = _mm256_set1_ps(2047.0f / mx);
                    __m256i vsum_xi = vzero;
                    for (int c = 0; c < 4; ++c) {
                        int off = c * 32;
                        __m256i h[4], l[4];
                        for (int j = 0; j < 4; ++j) {
                            __m256i xi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + j * 8), vinv));
                            xi = _mm256_min_epi32(_mm256_max_epi32(xi, vmin2047), vmax2047);
                            vsum_xi = _mm256_add_epi32(vsum_xi, xi);
                            __m256i hi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(xi), vinv64));
                            __m256i lo = _mm256_sub_epi32(xi, _mm256_slli_epi32(hi, 6));
                            h[j] = hi;
                            l[j] = lo;
                        }
                        _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u),
                            _mm256_packs_epi16(_mm256_packs_epi32(h[0], h[1]), _mm256_packs_epi32(h[2], h[3])));
                        _mm256_store_si256((__m256i *)(lo_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u),
                            _mm256_packs_epi16(_mm256_packs_epi32(l[0], l[1]), _mm256_packs_epi32(l[2], l[3])));
                    }
                    int32_t sx_sum = hsum256_epi32(vsum_xi);
                    c_blk[k] = 128 * sx_sum;
                    c255_blk[k] = 255 * sx_sum;
                } else {
                    sc_blk[k] = mx * (1.0f / 63.0f);
                    __m256 vinv = _mm256_set1_ps(63.0f / mx);
                    __m256i vsum_q = vzero;
                    for (int c = 0; c < 4; ++c) {
                        int off = c * 32;
                        __m256i h[4], l[4];
                        for (int j = 0; j < 4; ++j) {
                            __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + off + j * 8), vinv));
                            q = _mm256_min_epi32(_mm256_max_epi32(q, vmin63), vmax63);
                            vsum_q = _mm256_add_epi32(vsum_q, q);
                            __m256i gt = _mm256_and_si256(_mm256_cmpgt_epi32(q, v31), vone);
                            __m256i lt = _mm256_and_si256(_mm256_cmpgt_epi32(vm31, q), vone);
                            __m256i hi = _mm256_sub_epi32(gt, lt);
                            __m256i lo = _mm256_sub_epi32(q, _mm256_slli_epi32(hi, 6));
                            h[j] = hi;
                            l[j] = lo;
                        }
                        _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u),
                            _mm256_packs_epi16(_mm256_packs_epi32(h[0], h[1]), _mm256_packs_epi32(h[2], h[3])));
                        _mm256_store_si256((__m256i *)(lo_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u),
                            _mm256_packs_epi16(_mm256_packs_epi32(l[0], l[1]), _mm256_packs_epi32(l[2], l[3])));
                    }
                    int32_t sx_sum = hsum256_epi32(vsum_q);
                    c_blk[k] = 128 * sx_sum;
                    c255_blk[k] = 255 * sx_sum;
                }
            }
            for (uint32_t k = k_cur; k < K; ++k) {
                sc_blk[k] = 0.0f; c_blk[k] = 0; c255_blk[k] = 0;
                for (int c = 0; c < 4; ++c) {
                    _mm256_store_si256((__m256i *)(hi_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u), vzero);
                    _mm256_store_si256((__m256i *)(lo_blk + (size_t)c * chk_x_bytes + (size_t)k * 32u), vzero);
                }
            }
        }
    }
}

static void nr_pack_a_panel_k4(
    const float *a_batch, uint32_t N_cols, uint32_t k_cur, float *a_panel_out
) {
    for (uint32_t j = 0u; j < N_cols; ++j) {
        float *dst = a_panel_out + (size_t)j * 4u;
        for (uint32_t k = 0u; k < k_cur; ++k) {
            dst[k] = a_batch[(size_t)k * (size_t)N_cols + (size_t)j];
        }
        for (uint32_t k = k_cur; k < 4u; ++k) {
            dst[k] = 0.0f;
        }
    }
}

/* Generalized Four-Russians (hidden/4) x 16 uint8 LUT builder */
static void nr_build_lmhead_1bit_lut_u8(
    const float *x_rot, uint8_t *lut_u8, int32_t *x_q_tmp, uint32_t hidden
) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 mx0 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
    __m256 mx2 = _mm256_setzero_ps(), mx3 = _mm256_setzero_ps();
    for (uint32_t i = 0u; i < hidden; i += 32u) {
        mx0 = _mm256_max_ps(mx0, _mm256_and_ps(_mm256_loadu_ps(x_rot + i + 0u),  absmask));
        mx1 = _mm256_max_ps(mx1, _mm256_and_ps(_mm256_loadu_ps(x_rot + i + 8u),  absmask));
        mx2 = _mm256_max_ps(mx2, _mm256_and_ps(_mm256_loadu_ps(x_rot + i + 16u), absmask));
        mx3 = _mm256_max_ps(mx3, _mm256_and_ps(_mm256_loadu_ps(x_rot + i + 24u), absmask));
    }
    float mx = hmax256_ps(_mm256_max_ps(_mm256_max_ps(mx0, mx1), _mm256_max_ps(mx2, mx3)));
    uint32_t n_groups = hidden / 4u;
    if (!(mx > 1e-30f)) {
        memset(lut_u8, 128, (size_t)n_groups * 16u);
        return;
    }
    const __m256 vinv = _mm256_set1_ps(31.0f / mx);
    const __m256i vmin31 = _mm256_set1_epi32(-31);
    const __m256i vmax31 = _mm256_set1_epi32(31);
    for (uint32_t i = 0u; i < hidden; i += 8u) {
        __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_rot + i), vinv));
        q = _mm256_min_epi32(_mm256_max_epi32(q, vmin31), vmax31);
        _mm256_store_si256((__m256i *)(x_q_tmp + i), q);
    }
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const int a = x_q_tmp[4u * g + 0u];
        const int b = x_q_tmp[4u * g + 1u];
        const int c = x_q_tmp[4u * g + 2u];
        const int d = x_q_tmp[4u * g + 3u];
        const int ab0 = -a - b, ab1 = a - b, ab2 = -ab1, ab3 = -ab0;
        const int c_m_d = c - d, c_p_d = c + d;
        const int cd0 = 128 - c_p_d, cd1 = 128 + c_m_d, cd2 = 128 - c_m_d, cd3 = 128 + c_p_d;
        uint8_t *dst = lut_u8 + (size_t)g * 16u;
        dst[0]  = (uint8_t)(cd0 + ab0); dst[1]  = (uint8_t)(cd0 + ab1);
        dst[2]  = (uint8_t)(cd0 + ab2); dst[3]  = (uint8_t)(cd0 + ab3);
        dst[4]  = (uint8_t)(cd1 + ab0); dst[5]  = (uint8_t)(cd1 + ab1);
        dst[6]  = (uint8_t)(cd1 + ab2); dst[7]  = (uint8_t)(cd1 + ab3);
        dst[8]  = (uint8_t)(cd2 + ab0); dst[9]  = (uint8_t)(cd2 + ab1);
        dst[10] = (uint8_t)(cd2 + ab2); dst[11] = (uint8_t)(cd2 + ab3);
        dst[12] = (uint8_t)(cd3 + ab0); dst[13] = (uint8_t)(cd3 + ab1);
        dst[14] = (uint8_t)(cd3 + ab2); dst[15] = (uint8_t)(cd3 + ab3);
    }
}

/* ============================================================================
 * 5. Reusable Cache-Blocked Parallel GEMM / GEMV Dispatchers (1C == TC == 0.0)
 * ============================================================================ */
#if defined(NR_BUILD_DLL)
typedef struct {
    uint32_t kind; /* NR_DTYPE_INT8_4ROW, NR_DTYPE_NF4_4ROW, NR_DTYPE_NF3_4ROW */
    uint32_t pad_m;
    uint32_t pad_n;
    uint32_t n_blks;
    const NrPrep1 *prep;
    const float *x_f32;
    float *y_out;
    const uint8_t *w_data;
    const float *bias;
    uint32_t add_bias;
    uint32_t n_sink_rows;
    const uint32_t *sink_row_idx;
    const uint16_t *sink_rows_bf16;
} NrExec4RowGemvCtx;

static void nr_task_exec_4row_gemv(int tid, int nt, void *vctx) {
    const NrExec4RowGemvCtx *c = (const NrExec4RowGemvCtx *)vctx;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, c->pad_m / 4u, &rg0, &nrg);
    if (nrg == 0u) return;
    NrGemv4RowArgs a = {
        c->prep->x_hi, c->prep->x_lo, c->prep->scale_x,
        (c->kind == NR_DTYPE_NF3_4ROW) ? c->prep->corr255 : c->prep->corr,
        c->prep->idx_1l, c->prep->idx_2l, c->x_f32, c->y_out + (size_t)rg0 * 4u,
        rg0, nrg, c->prep->n_1l, c->prep->n_2l,
        c->add_bias, c->n_sink_rows, c->w_data, c->bias,
        c->sink_row_idx, c->sink_rows_bf16, c->n_blks, 0u
    };
    if (c->kind == NR_DTYPE_INT8_4ROW)     nr_gemv_int8_u8rel_4row_nta(&a);
    else if (c->kind == NR_DTYPE_NF4_4ROW) nr_gemv_nf4_u8rel_4row_nta(&a);
    else                                   nr_gemv_nf3_u8rel_4row_nta(&a);
}
#endif

typedef struct {
    uint32_t kind; /* NR_DTYPE_INT8_4ROW, NR_DTYPE_NF4_4ROW, NR_DTYPE_NF3_4ROW */
    uint32_t pad_m;
    uint32_t pad_n;
    uint32_t n_blks;
    uint32_t batch;
    uint32_t n_panels;
    const NrGemmPanelK8 *panels;
    const float *x_f32;
    float *y_out;
    const uint8_t *w_data;
    const float *bias;
    uint32_t add_bias;
    uint32_t n_sink_rows;
    const uint32_t *sink_row_idx;
    const uint16_t *sink_rows_bf16;
} NrExec4RowGemmCtx;

static void nr_task_exec_4row_gemm(int tid, int nt, void *vctx) {
    const NrExec4RowGemmCtx *c = (const NrExec4RowGemmCtx *)vctx;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, c->pad_m / 4u, &rg0, &nrg);
    if (nrg == 0u) return;

    uint32_t blk_b = (c->kind == NR_DTYPE_INT8_4ROW) ? 516u : ((c->kind == NR_DTYPE_NF4_4ROW) ? 260u : 196u);
    uint32_t rg_stride = 8u + blk_b * c->n_blks;
    uint32_t mc_rg = 131072u / rg_stride;
    if (mc_rg < 4u) mc_rg = 4u;
    if (mc_rg > nrg) mc_rg = nrg;

    const uint64_t ld_y_bytes = (uint64_t)c->pad_m * sizeof(float);
    const uint64_t x_stride_bytes = (uint64_t)c->pad_n * sizeof(float);

    for (uint32_t off = 0u; off < nrg; off += mc_rg) {
        uint32_t cur_rg = rg0 + off;
        uint32_t step_rg = (nrg - off < mc_rg) ? (nrg - off) : mc_rg;
        for (uint32_t p = 0u; p < c->n_panels; ++p) {
            const NrGemmPanelK8 *P = &c->panels[p];
            uint32_t t0 = p * 8u;
            NrGemm4RowArgs a = {
                P->x_hi, P->x_lo, P->scale_x,
                (c->kind == NR_DTYPE_NF3_4ROW) ? P->corr255 : P->corr,
                P->idx_1l, P->idx_2l,
                c->x_f32 ? (c->x_f32 + (size_t)t0 * (size_t)c->pad_n) : NULL,
                c->y_out + (size_t)t0 * (size_t)c->pad_m + (size_t)cur_rg * 4u,
                cur_rg, step_rg, P->n_1l, P->n_2l,
                c->add_bias, c->n_sink_rows, c->w_data, c->bias,
                c->sink_row_idx, c->sink_rows_bf16,
                c->n_blks, P->k_cur, ld_y_bytes, x_stride_bytes
            };
            if (c->kind == NR_DTYPE_INT8_4ROW)     nr_gemm_int8_u8rel_4row_k8(&a);
            else if (c->kind == NR_DTYPE_NF4_4ROW) nr_gemm_nf4_u8rel_4row_k8(&a);
            else                                   nr_gemm_nf3_u8rel_4row_k8(&a);
        }
    }
}

typedef struct {
    uint32_t pad_m;
    uint32_t n_blks;
    uint32_t n_panels;
    const NrGemmPanelK8 *panels;
    const uint8_t *w_fused;
    const float *bias_gate;
    const float *bias_up;
    float *gate_out;
    float *up_out;
} NrExecFusedGemmCtx;

static void nr_task_exec_fused_gemm(int tid, int nt, void *vctx) {
    const NrExecFusedGemmCtx *c = (const NrExecFusedGemmCtx *)vctx;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, c->pad_m / 4u, &rg0, &nrg);
    if (nrg == 0u) return;

    uint32_t rg_stride = 16u + 520u * c->n_blks;
    uint32_t mc_rg = 131072u / rg_stride;
    if (mc_rg < 4u) mc_rg = 4u;
    if (mc_rg > nrg) mc_rg = nrg;

    const uint64_t ld_y_bytes = (uint64_t)c->pad_m * sizeof(float);
    for (uint32_t off = 0u; off < nrg; off += mc_rg) {
        uint32_t cur_rg = rg0 + off;
        uint32_t step_rg = (nrg - off < mc_rg) ? (nrg - off) : mc_rg;
        for (uint32_t p = 0u; p < c->n_panels; ++p) {
            const NrGemmPanelK8 *P = &c->panels[p];
            uint32_t t0 = p * 8u;
            NrGemmFusedGateUpArgs a = {
                P->x_hi, P->x_lo, P->scale_x, P->corr,
                P->idx_1l, P->idx_2l, c->w_fused,
                c->bias_gate, c->bias_up,
                c->gate_out + (size_t)t0 * (size_t)c->pad_m + (size_t)cur_rg * 4u,
                c->up_out   + (size_t)t0 * (size_t)c->pad_m + (size_t)cur_rg * 4u,
                cur_rg, step_rg, P->n_1l, P->n_2l,
                c->n_blks, P->k_cur, ld_y_bytes
            };
            nr_gemm_fused_wgate_wup_nf4_u8rel_4row_k8(&a);
        }
    }
}

typedef struct {
    uint32_t pad_m;
    uint32_t n_blks;
    uint32_t n_panels;
    const NrGemmPanelK8 *panels;
    float *y_out;
    const uint8_t *w_data;
} NrExec1RowGemmCtx;

static void nr_task_exec_1row_gemm(int tid, int nt, void *vctx) {
    const NrExec1RowGemmCtx *c = (const NrExec1RowGemmCtx *)vctx;
    uint32_t r0 = 0u, nr = 0u;
    nr_partition_u32(tid, nt, c->pad_m, &r0, &nr);
    if (nr == 0u) return;

    uint32_t row_stride = 2u + 65u * c->n_blks;
    uint32_t mc_rows = 131072u / row_stride;
    if (mc_rows < 16u) mc_rows = 16u;
    if (mc_rows > nr) mc_rows = nr;
    const uint64_t ld_y_bytes = (uint64_t)c->pad_m * sizeof(float);

    for (uint32_t off = 0u; off < nr; off += mc_rows) {
        uint32_t cur_r = r0 + off;
        uint32_t step_r = (nr - off < mc_rows) ? (nr - off) : mc_rows;
        for (uint32_t p = 0u; p < c->n_panels; ++p) {
            const NrGemmPanelK8 *P = &c->panels[p];
            uint32_t t0 = p * 8u;
            NrGemm1RowArgs a = {
                P->x_hi, P->x_lo, P->scale_x, P->corr,
                P->idx_1l, P->idx_2l, NULL,
                c->y_out + (size_t)t0 * (size_t)c->pad_m + (size_t)cur_r,
                cur_r, step_r, P->n_1l, P->n_2l,
                c->w_data, c->n_blks, P->k_cur, ld_y_bytes
            };
            nr_gemm_nf4_u8rel_1row_k8(&a);
        }
    }
}

typedef struct {
    uint32_t pad_m;
    uint32_t pad_n;
    uint32_t b_out;
    uint32_t batch;
    uint32_t n_panels;
    uint32_t n_chunks;
    uint32_t ch_start[NR_MAX_CHUNKS];
    uint32_t ch_len[NR_MAX_CHUNKS];
    const float *a_panels;      /* [n_panels][pad_n][4] */
    float *y_chunks;            /* [n_chunks][batch][pad_m] */
    float *y_sink_chunks;       /* [n_chunks][batch][n_sink_rows] */
    float *y_out;               /* [batch][pad_m] */
    float *y_sink_out;          /* [batch][n_sink_rows] */
    const uint8_t *w_data;
    const uint16_t *sink_rows_bf16;
    uint32_t n_sink_rows;
} NrExecWDownGemmCtx;

static void nr_task_exec_wdown_gemm_chunks(int tid, int nt, void *vctx) {
    const NrExecWDownGemmCtx *c = (const NrExecWDownGemmCtx *)vctx;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->n_chunks, &ch0, &nch);
    if (nch == 0u) return;

    uint32_t col_stride = 65u * c->b_out + 2u;
    uint32_t kc_outer = (229376u / col_stride);
    kc_outer = (kc_outer / 16u) * 16u;
    if (kc_outer < 16u) kc_outer = 16u;

    const size_t panel_a_floats = (size_t)c->pad_n * 4u;
    const uint64_t ld_y_bytes = (uint64_t)c->pad_m * sizeof(float);
    const uint64_t ld_sink_bytes = (uint64_t)c->n_sink_rows * sizeof(float);

    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t c_start = c->ch_start[ch];
        uint32_t c_len = c->ch_len[ch];
        float *y_ch = c->y_chunks + (size_t)ch * (size_t)c->batch * (size_t)c->pad_m;
        float *ys_ch = (c->n_sink_rows > 0u)
            ? (c->y_sink_chunks + (size_t)ch * (size_t)c->batch * (size_t)c->n_sink_rows)
            : NULL;

        if (c_len == 0u) {
            memset(y_ch, 0, (size_t)c->batch * (size_t)c->pad_m * sizeof(float));
            if (ys_ch) memset(ys_ch, 0, (size_t)c->batch * (size_t)c->n_sink_rows * sizeof(float));
            continue;
        }
        for (uint32_t p0 = 0u; p0 < c->n_panels; p0 += 16u) {
            uint32_t p_end = (p0 + 16u < c->n_panels) ? (p0 + 16u) : c->n_panels;
            for (uint32_t off = 0u; off < c_len; off += kc_outer) {
                uint32_t step = (c_len - off < kc_outer) ? (c_len - off) : kc_outer;
                uint32_t accum = (off > 0u) ? 1u : 0u;
                for (uint32_t p = p0; p < p_end; ++p) {
                    uint32_t t0 = p * 4u;
                    uint32_t k_cur = (c->batch - t0 < 4u) ? (c->batch - t0) : 4u;
                    NrGemmWDownColArgs a = {
                        c->a_panels + (size_t)p * panel_a_floats,
                        NULL,
                        y_ch + (size_t)t0 * (size_t)c->pad_m,
                        c->w_data,
                        c->sink_rows_bf16,
                        ys_ch ? (ys_ch + (size_t)t0 * (size_t)c->n_sink_rows) : NULL,
                        step, accum, c->n_sink_rows, c->pad_n,
                        c->b_out, c_start + off, k_cur, 0u,
                        ld_y_bytes, ld_sink_bytes
                    };
                    nr_gemm_wdown_col_nf4_u8rel_k4(&a);
                }
            }
        }
    }
}

static void nr_task_exec_wdown_gemm_reduce(int tid, int nt, void *vctx) {
    const NrExecWDownGemmCtx *c = (const NrExecWDownGemmCtx *)vctx;
    uint32_t t0 = 0u, nt_tok = 0u;
    nr_partition_u32(tid, nt, c->batch, &t0, &nt_tok);
    const size_t ch_y_stride = (size_t)c->batch * (size_t)c->pad_m;
    const size_t ch_s_stride = (size_t)c->batch * (size_t)c->n_sink_rows;

    for (uint32_t t = t0; t < t0 + nt_tok; ++t) {
        float *dst = c->y_out + (size_t)t * (size_t)c->pad_m;
        const float *s0 = c->y_chunks + (size_t)t * (size_t)c->pad_m;
        for (uint32_t i = 0u; i < c->pad_m; i += 8u) {
            __m256 acc = _mm256_loadu_ps(s0 + i);
            for (uint32_t ch = 1u; ch < c->n_chunks; ++ch) {
                acc = _mm256_add_ps(acc, _mm256_loadu_ps(s0 + (size_t)ch * ch_y_stride + i));
            }
            _mm256_storeu_ps(dst + i, acc);
        }
        if (c->n_sink_rows > 0u && c->y_sink_out) {
            float *sdst = c->y_sink_out + (size_t)t * (size_t)c->n_sink_rows;
            const float *ss0 = c->y_sink_chunks + (size_t)t * (size_t)c->n_sink_rows;
            for (uint32_t s = 0u; s < c->n_sink_rows; ++s) {
                float acc = ss0[s];
                for (uint32_t ch = 1u; ch < c->n_chunks; ++ch) {
                    acc += ss0[(size_t)ch * ch_s_stride + s];
                }
                sdst[s] = acc;
            }
        }
    }
}

/* ============================================================================
 * 6. Exported C API: nr_linear_exec_f32 (Compiled into DLL)
 * ============================================================================ */
#if defined(NR_BUILD_DLL)
typedef struct {
    uint32_t pad_m;
    uint32_t n_blks;
    const NrPrep1 *prep;
    float *y_out;
    const uint8_t *w_data;
} NrDll1RowGemvCtx;

static void nr_task_dll_1row_gemv(int tid, int nt, void *vctx) {
    const NrDll1RowGemvCtx *c = (const NrDll1RowGemvCtx *)vctx;
    uint32_t r0 = 0u, nr = 0u;
    nr_partition_u32(tid, nt, c->pad_m, &r0, &nr);
    if (nr == 0u) return;
    NrGemv1RowArgs a = {
        c->prep->x_hi, c->prep->x_lo, c->prep->scale_x, c->prep->corr,
        c->prep->idx_1l, c->prep->idx_2l, NULL, c->y_out + r0,
        r0, nr, c->prep->n_1l, c->prep->n_2l, c->w_data, c->n_blks, 0u
    };
    nr_gemv_nf4_u8rel_1row_nta(&a);
}

typedef struct {
    uint32_t pad_m;
    uint32_t n_blks;
    uint32_t do_swiglu;
    const NrPrep1 *prep;
    const uint8_t *w_fused;
    const float *bias_gate;
    const float *bias_up;
    float *out0;
    float *out1;
} NrDllFusedGemvCtx;

static void nr_task_dll_fused_gemv(int tid, int nt, void *vctx) {
    const NrDllFusedGemvCtx *c = (const NrDllFusedGemvCtx *)vctx;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, c->pad_m / 4u, &rg0, &nrg);
    if (nrg == 0u) return;
    uint32_t r0 = rg0 * 4u;
    NrGemvFusedGateUpArgs a = {
        c->prep->x_hi, c->prep->x_lo, c->prep->scale_x, c->prep->corr,
        c->prep->idx_1l, c->prep->idx_2l, c->w_fused,
        c->bias_gate, c->bias_up,
        c->out0 + r0,
        c->out1 ? (c->out1 + r0) : NULL,
        NULL, NULL,
        rg0, nrg, c->prep->n_1l, c->prep->n_2l,
        c->n_blks, c->do_swiglu
    };
    nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta(&a);
}

typedef struct {
    uint32_t is_nf3;
    uint32_t pad_m;
    uint32_t pad_n;
    uint32_t b_out;
    uint32_t n_chunks;
    uint32_t ch_start[NR_MAX_CHUNKS];
    uint32_t ch_len[NR_MAX_CHUNKS];
    const uint32_t *active_cols;
    const float *a_vec;
    float *y_chunks;
    float *y_sink_chunks;
    const uint8_t *w_data;
    const uint16_t *sink_rows_bf16;
    uint32_t n_sink_rows;
} NrDllWDownGemvCtx;

static void nr_task_dll_wdown_gemv(int tid, int nt, void *vctx) {
    const NrDllWDownGemvCtx *c = (const NrDllWDownGemvCtx *)vctx;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        NrGemvWDownColArgs a = {
            c->a_vec,
            c->active_cols + c->ch_start[ch],
            c->y_chunks + (size_t)ch * (size_t)c->pad_m,
            c->w_data,
            (c->n_sink_rows > 0u) ? c->sink_rows_bf16 : NULL,
            (c->n_sink_rows > 0u) ? (c->y_sink_chunks + (size_t)ch * (size_t)c->n_sink_rows) : NULL,
            c->ch_len[ch],
            0u,
            c->n_sink_rows,
            (c->n_sink_rows > 0u) ? c->pad_n : 0u,
            c->b_out,
            c->pad_n
        };
        if (c->is_nf3) nr_gemv_wdown_col_nf3_u8rel_nta(&a);
        else           nr_gemv_wdown_col_nf4_u8rel_nta(&a);
    }
}

typedef struct {
    uint32_t kind; /* NR_DTYPE_FP32, NR_DTYPE_BF16, NR_DTYPE_Q4_0 */
    uint32_t pad_m;
    uint32_t pad_n;
    const uint8_t *w_data;
    const float *bias;
    uint32_t add_bias;
    const float *x_vec;
    float *y_vec;
} NrDllBaseGemvCtx;

static void nr_task_dll_base_gemv(int tid, int nt, void *vctx) {
    const NrDllBaseGemvCtx *c = (const NrDllBaseGemvCtx *)vctx;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, c->pad_m / 4u, &rg0, &nrg);
    if (nrg == 0u) return;
    if (c->kind == NR_DTYPE_FP32) {
        NrGemvBaseF32Args a = { (const float *)c->w_data, c->bias, c->x_vec, c->y_vec + (size_t)rg0 * 4u,
                                c->pad_n, rg0, nrg, c->add_bias };
        nr_gemv_base_f32_4row(&a);
    } else if (c->kind == NR_DTYPE_BF16) {
        NrGemvBaseBf16Args a = { (const uint16_t *)c->w_data, c->bias, c->x_vec, c->y_vec + (size_t)rg0 * 4u,
                                 c->pad_n, rg0, nrg, c->add_bias };
        nr_gemv_base_bf16_4row(&a);
    } else {
        NrGemvBaseQ4_0Args a = { c->w_data, c->bias, c->x_vec, c->y_vec + (size_t)rg0 * 4u,
                                 c->pad_n, rg0, nrg, c->add_bias };
        nr_gemv_base_q4_0_4row(&a);
    }
}

typedef struct {
    const uint8_t *lut_u8;
    const uint8_t *w_data;
    float *scores;
    uint32_t total_grp;
    uint32_t n_blks;
} NrDllLmHead1BitCtx;

static void nr_task_dll_lmhead_1bit(int tid, int nt, void *vctx) {
    const NrDllLmHead1BitCtx *c = (const NrDllLmHead1BitCtx *)vctx;
    uint32_t g0 = 0u, ng = 0u;
    nr_partition_u32(tid, nt, c->total_grp, &g0, &ng);
    if (ng == 0u) return;
    NrGemvLmHead1BitArgs a = {
        c->lut_u8, c->w_data, c->scores + (size_t)g0 * 32u, NULL,
        g0, ng, c->n_blks, 0u
    };
    nr_gemv_lmhead_1bit_32row_nta(&a);
}

typedef struct {
    const uint16_t *w_bf16;
    const float *x_vec;
    const uint32_t *cids;
    float *cscores;
    uint32_t total_k;
    uint32_t pad_n;
} NrDllLmHeadS2Ctx;

static void nr_task_dll_lmhead_s2(int tid, int nt, void *vctx) {
    const NrDllLmHeadS2Ctx *c = (const NrDllLmHeadS2Ctx *)vctx;
    uint32_t k0 = 0u, nk = 0u;
    nr_partition_u32(tid, nt, c->total_k, &k0, &nk);
    if (nk == 0u) return;
    NrGemvLmHeadBf16SparseArgs sa = {
        c->w_bf16, c->x_vec, c->cids + k0, c->cscores + k0, nk, c->pad_n, 0ULL
    };
    nr_gemv_lmhead_bf16_sparse_1row(&sa);
}

static inline int nr_dll_id_better(uint32_t a, uint32_t b, const float *scores) {
    return (scores[a] > scores[b]) || (scores[a] == scores[b] && a < b);
}

static inline void nr_dll_sift_down(uint32_t *arr, uint32_t n, uint32_t i, const float *scores) {
    uint32_t val = arr[i];
    for (;;) {
        uint32_t left = 2u * i + 1u;
        if (left >= n) break;
        uint32_t best = left, right = left + 1u;
        if (right < n && nr_dll_id_better(arr[right], arr[left], scores)) best = right;
        if (!nr_dll_id_better(arr[best], val, scores)) break;
        arr[i] = arr[best];
        i = best;
    }
    arr[i] = val;
}

/* Deterministic O(V) 1024-bin histogram Top-K selection (exact tie-break by smaller row ID). */
static void nr_dll_select_topk_hist(const float *scores, uint32_t n_rows, uint32_t sk, uint32_t *cids_out) {
    if (sk >= n_rows) {
        for (uint32_t r = 0u; r < n_rows; ++r) cids_out[r] = r;
        return;
    }
    float lo = scores[0], hi = scores[0];
    uint32_t i = 0u;
    if (n_rows >= 8u) {
        __m256 vmn = _mm256_loadu_ps(scores);
        __m256 vmx = vmn;
        for (i = 8u; i + 8u <= n_rows; i += 8u) {
            __m256 v = _mm256_loadu_ps(scores + i);
            vmn = _mm256_min_ps(vmn, v);
            vmx = _mm256_max_ps(vmx, v);
        }
        __attribute__((aligned(32))) float tmp_mn[8], tmp_mx[8];
        _mm256_store_ps(tmp_mn, vmn);
        _mm256_store_ps(tmp_mx, vmx);
        lo = tmp_mn[0]; hi = tmp_mx[0];
        for (int j = 1; j < 8; ++j) {
            if (tmp_mn[j] < lo) lo = tmp_mn[j];
            if (tmp_mx[j] > hi) hi = tmp_mx[j];
        }
    }
    for (; i < n_rows; ++i) {
        float v = scores[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    float span = hi - lo;
    float scale_bin = (span > 1e-30f) ? (1023.0f / span) : 0.0f;
    if (!(hi > lo) || !isfinite(span) || !isfinite(scale_bin) || !(scale_bin > 0.0f)) {
        for (uint32_t r = 0u; r < sk; ++r) cids_out[r] = r;
        return;
    }

    uint32_t hist[1024];
    memset(hist, 0, sizeof(hist));
    const __m256 vlo = _mm256_set1_ps(lo), vsc = _mm256_set1_ps(scale_bin);
    const __m256i vzero = _mm256_setzero_si256(), vmaxb = _mm256_set1_epi32(1023);
    __attribute__((aligned(32))) int32_t b8[8];
    uint32_t r = 0u;
    for (; r + 8u <= n_rows; r += 8u) {
        __m256i vb = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + r), vlo), vsc));
        vb = _mm256_min_epi32(_mm256_max_epi32(vb, vzero), vmaxb);
        _mm256_store_si256((__m256i *)b8, vb);
        for (int j = 0; j < 8; ++j) hist[b8[j]]++;
    }
    for (; r < n_rows; ++r) {
        int b = (int)((scores[r] - lo) * scale_bin);
        if (b < 0) b = 0;
        if (b > 1023) b = 1023;
        hist[b]++;
    }

    uint32_t cum = 0u, n_bnd = 0u;
    int b_cut = 0;
    for (int b = 1023; b >= 0; --b) {
        cum += hist[b];
        if (cum >= sk) { b_cut = b; n_bnd = hist[b]; break; }
    }
    uint32_t n_strict = cum - n_bnd;
    uint32_t need_bnd = sk - n_strict;
    uint32_t *bnd_ids = (n_bnd > 0u) ? (uint32_t *)malloc((size_t)n_bnd * sizeof(uint32_t)) : NULL;

    const __m256i vbcut = _mm256_set1_epi32(b_cut);
    uint32_t sp = 0u, bp = 0u;
    r = 0u;
    for (; r + 8u <= n_rows; r += 8u) {
        __m256i vb = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + r), vlo), vsc));
        vb = _mm256_min_epi32(_mm256_max_epi32(vb, vzero), vmaxb);
        int ms = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vb, vbcut)));
        while (ms) { int lane = __builtin_ctz(ms); cids_out[sp++] = r + (uint32_t)lane; ms &= (ms - 1); }
        int mb = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, vbcut)));
        while (mb) { int lane = __builtin_ctz(mb); bnd_ids[bp++] = r + (uint32_t)lane; mb &= (mb - 1); }
    }
    for (; r < n_rows; ++r) {
        int b = (int)((scores[r] - lo) * scale_bin);
        if (b < 0) b = 0;
        if (b > 1023) b = 1023;
        if (b > b_cut) cids_out[sp++] = r;
        else if (b == b_cut) bnd_ids[bp++] = r;
    }

    if (need_bnd > 0u && bnd_ids) {
        if (need_bnd >= bp) {
            memcpy(cids_out + sp, bnd_ids, (size_t)bp * sizeof(uint32_t));
        } else {
            uint32_t heap_n = bp;
            for (uint32_t k = heap_n / 2u; k > 0u; --k) nr_dll_sift_down(bnd_ids, heap_n, k - 1u, scores);
            for (uint32_t k = 0u; k < need_bnd; ++k) {
                cids_out[sp + k] = bnd_ids[0];
                heap_n -= 1u;
                if (heap_n > 0u) { bnd_ids[0] = bnd_ids[heap_n]; nr_dll_sift_down(bnd_ids, heap_n, 0u, scores); }
            }
        }
    }
    free(bnd_ids);
}

NR_API int nr_linear_exec_f32(const NrLinearExecParams *p) {
    if (!p || !p->w_data || !p->x_in || !p->y_out) return -1;
    if (p->orig_m == 0u || p->orig_n == 0u || p->pad_m < p->orig_m || p->pad_n < p->orig_n || p->batch == 0u) {
        return -2;
    }
    if (!g_pool.initialized) {
        if (nr_rt_init(0u) != 0) return -3;
    }

    const uint32_t B = p->batch;
    const uint32_t M = p->pad_m;
    const uint32_t N = p->pad_n;
    const uint32_t kind = p->kernel_kind;

    /* Prepare padded input X_pad [B][N] if orig_n != pad_n */
    float *x_pad_alloc = NULL;
    const float *x_src = p->x_in;
    if (p->orig_n != N) {
        x_pad_alloc = (float *)nr_aligned_calloc((size_t)B * (size_t)N * sizeof(float), 32u);
        for (uint32_t t = 0u; t < B; ++t) {
            memcpy(x_pad_alloc + (size_t)t * (size_t)N,
                   p->x_in + (size_t)t * (size_t)p->orig_n,
                   (size_t)p->orig_n * sizeof(float));
        }
        x_src = x_pad_alloc;
    }

    /* Prepare padded output buffer(s) if orig_m != pad_m */
    float *y_pad_alloc = NULL;
    float *y_dst = p->y_out;
    if (p->orig_m != M) {
        y_pad_alloc = (float *)nr_aligned_calloc((size_t)B * (size_t)M * sizeof(float), 32u);
        y_dst = y_pad_alloc;
    }

    /* 1. Baseline FP32 / BF16 / Q4_0 */
    if (kind == NR_DTYPE_FP32 || kind == NR_DTYPE_BF16 || kind == NR_DTYPE_Q4_0) {
        const uint64_t work_1 = (uint64_t)M * (uint64_t)N;
        for (uint32_t t = 0u; t < B; ++t) {
            NrDllBaseGemvCtx bc = {
                kind, M, N, p->w_data, p->bias, p->bias ? 1u : 0u,
                x_src + (size_t)t * (size_t)N,
                y_dst + (size_t)t * (size_t)M
            };
            nr_pool_run_work(nr_task_dll_base_gemv, &bc, work_1);
        }
        goto finish_slice;
    }

    /* 2. Column-major W_down (NF4 or NF3) */
    if (kind == NR_DTYPE_WDOWN_COL_NF4 || kind == NR_DTYPE_WDOWN_COL_NF3) {
        if ((M % 128u) != 0u) {
            nr_aligned_free(y_pad_alloc);
            nr_aligned_free(x_pad_alloc);
            return -4;
        }
        const uint32_t b_out = M / 128u;
        uint32_t *s1_alloc = NULL;
        const uint32_t *s1_xor = p->s1_sign_xor;
        if (p->rot_mode == NR_ROT_HH1_WD1 && !s1_xor) {
            s1_alloc = (uint32_t *)nr_aligned_alloc((size_t)M * sizeof(uint32_t), 32u);
            nr_init_s1_sign_xor(M, p->rot_tag, s1_alloc);
            s1_xor = s1_alloc;
        }
        const uint32_t n_chunks = nr_det_chunks_for_units((N >= 4u) ? (N / 4u) : 1u);
        uint32_t ch_start[NR_MAX_CHUNKS], ch_len[NR_MAX_CHUNKS];
        if ((N % 4u) == 0u) {
            nr_compute_chunks_mult4(N, n_chunks, ch_start, ch_len);
        } else {
            uint32_t off = 0u;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                uint32_t s0 = 0u, ln = 0u;
                nr_partition_u32((int)c, (int)n_chunks, N, &s0, &ln);
                ch_start[c] = off;
                ch_len[c] = ln;
                off += ln;
            }
        }
        float *y_sink = (p->n_sink_rows > 0u)
            ? (float *)nr_aligned_calloc((size_t)B * (size_t)p->n_sink_rows * sizeof(float), 32u)
            : NULL;

        if (B > 1u && kind == NR_DTYPE_WDOWN_COL_NF4) {
            uint32_t n_panels = (B + 3u) / 4u;
            float *a_panels = (float *)nr_aligned_calloc((size_t)n_panels * (size_t)N * 4u * sizeof(float), 32u);
            for (uint32_t pp = 0u; pp < n_panels; ++pp) {
                uint32_t t0 = pp * 4u;
                uint32_t kc = (B - t0 < 4u) ? (B - t0) : 4u;
                nr_pack_a_panel_k4(x_src + (size_t)t0 * (size_t)N, N, kc, a_panels + (size_t)pp * (size_t)N * 4u);
            }
            float *y_chunks = (float *)nr_aligned_calloc((size_t)n_chunks * (size_t)B * (size_t)M * sizeof(float), 32u);
            float *ys_chunks = (p->n_sink_rows > 0u)
                ? (float *)nr_aligned_calloc((size_t)n_chunks * (size_t)B * (size_t)p->n_sink_rows * sizeof(float), 32u)
                : NULL;
            NrExecWDownGemmCtx wc;
            memset(&wc, 0, sizeof(wc));
            wc.pad_m = M; wc.pad_n = N; wc.b_out = b_out; wc.batch = B; wc.n_panels = n_panels;
            wc.n_chunks = n_chunks;
            memcpy(wc.ch_start, ch_start, sizeof(uint32_t) * n_chunks);
            memcpy(wc.ch_len, ch_len, sizeof(uint32_t) * n_chunks);
            wc.a_panels = a_panels; wc.y_chunks = y_chunks; wc.y_sink_chunks = ys_chunks;
            wc.y_out = y_dst; wc.y_sink_out = y_sink;
            wc.w_data = p->w_data; wc.sink_rows_bf16 = p->sink_rows_bf16; wc.n_sink_rows = p->n_sink_rows;
            nr_pool_run_work(nr_task_exec_wdown_gemm_chunks, &wc, (uint64_t)B * (uint64_t)M * (uint64_t)N);
            nr_pool_run_work(nr_task_exec_wdown_gemm_reduce, &wc, (uint64_t)B * (uint64_t)M * (uint64_t)n_chunks);
            nr_aligned_free(ys_chunks);
            nr_aligned_free(y_chunks);
            nr_aligned_free(a_panels);
        } else {
            uint32_t *id_cols = (uint32_t *)nr_aligned_alloc((size_t)N * sizeof(uint32_t), 32u);
            for (uint32_t j = 0u; j < N; ++j) id_cols[j] = j;
            float *y_chunks = (float *)nr_aligned_calloc((size_t)n_chunks * (size_t)M * sizeof(float), 32u);
            float *ys_chunks = (p->n_sink_rows > 0u)
                ? (float *)nr_aligned_calloc((size_t)n_chunks * (size_t)p->n_sink_rows * sizeof(float), 32u)
                : NULL;
            for (uint32_t t = 0u; t < B; ++t) {
                NrDllWDownGemvCtx wc;
                memset(&wc, 0, sizeof(wc));
                wc.is_nf3 = (kind == NR_DTYPE_WDOWN_COL_NF3) ? 1u : 0u;
                wc.pad_m = M; wc.pad_n = N; wc.b_out = b_out; wc.n_chunks = n_chunks;
                memcpy(wc.ch_start, ch_start, sizeof(uint32_t) * n_chunks);
                memcpy(wc.ch_len, ch_len, sizeof(uint32_t) * n_chunks);
                wc.active_cols = id_cols;
                wc.a_vec = x_src + (size_t)t * (size_t)N;
                wc.y_chunks = y_chunks; wc.y_sink_chunks = ys_chunks;
                wc.w_data = p->w_data; wc.sink_rows_bf16 = p->sink_rows_bf16; wc.n_sink_rows = p->n_sink_rows;
                nr_pool_run_work(nr_task_dll_wdown_gemv, &wc, (uint64_t)M * (uint64_t)N);

                float *yt = y_dst + (size_t)t * (size_t)M;
                for (uint32_t i = 0u; i < M; i += 8u) {
                    __m256 acc = _mm256_loadu_ps(y_chunks + i);
                    for (uint32_t ch = 1u; ch < n_chunks; ++ch) {
                        acc = _mm256_add_ps(acc, _mm256_loadu_ps(y_chunks + (size_t)ch * (size_t)M + i));
                    }
                    _mm256_storeu_ps(yt + i, acc);
                }
                if (p->n_sink_rows > 0u) {
                    for (uint32_t s = 0u; s < p->n_sink_rows; ++s) {
                        float acc = ys_chunks[s];
                        for (uint32_t ch = 1u; ch < n_chunks; ++ch) {
                            acc += ys_chunks[(size_t)ch * (size_t)p->n_sink_rows + s];
                        }
                        y_sink[(size_t)t * (size_t)p->n_sink_rows + s] = acc;
                    }
                }
            }
            nr_aligned_free(ys_chunks);
            nr_aligned_free(y_chunks);
            nr_aligned_free(id_cols);
        }

        /* Inverse transform + sink overwrite + optional bias */
        float *tmp_rot = (float *)nr_aligned_alloc((size_t)M * sizeof(float), 32u);
        for (uint32_t t = 0u; t < B; ++t) {
            float *yt = y_dst + (size_t)t * (size_t)M;
            nr_wht_inverse(yt, yt, tmp_rot, b_out, p->rot_mode, s1_xor);
            if (p->n_sink_rows > 0u && p->sink_row_idx) {
                for (uint32_t s = 0u; s < p->n_sink_rows; ++s) {
                    uint32_t ridx = p->sink_row_idx[s];
                    if (ridx < M) yt[ridx] = y_sink[(size_t)t * (size_t)p->n_sink_rows + s];
                }
            }
            if (p->bias) avx2_add_vec_f32(yt, p->bias, M);
        }
        nr_aligned_free(tmp_rot);
        nr_aligned_free(y_sink);
        nr_aligned_free(s1_alloc);
        goto finish_slice;
    }

    /* 3. 2-Stage 1-Bit + BF16 Sparse LM-Head */
    if (kind == NR_DTYPE_LMH_1BIT_SKIP) {
        if ((M % 32u) != 0u || (N % 128u) != 0u) {
            nr_aligned_free(y_pad_alloc);
            nr_aligned_free(x_pad_alloc);
            return -5;
        }
        const uint32_t n_blks = N / 128u;
        float *x_rot = (float *)nr_aligned_alloc((size_t)N * sizeof(float), 32u);
        uint8_t *lut = (uint8_t *)nr_aligned_alloc((size_t)n_blks * 512u, 32u);
        int32_t *xq  = (int32_t *)nr_aligned_alloc((size_t)N * sizeof(int32_t), 32u);
        float *coarse = (float *)nr_aligned_alloc((size_t)M * sizeof(float), 32u);

        for (uint32_t t = 0u; t < B; ++t) {
            const float *xt = x_src + (size_t)t * (size_t)N;
            nr_wht_forward(xt, x_rot, n_blks, NR_ROT_BLK128, NULL);
            nr_build_lmhead_1bit_lut_u8(x_rot, lut, xq, N);
            NrDllLmHead1BitCtx lc = { lut, p->w_data, coarse, M / 32u, n_blks };
            nr_pool_run_work(nr_task_dll_lmhead_1bit, &lc, (uint64_t)M * (uint64_t)N);

            float *yt = y_dst + (size_t)t * (size_t)M;
            if (p->lmhead_skip_k > 0u && p->sink_rows_bf16 != NULL) {
                uint32_t sk = (p->lmhead_skip_k > p->orig_m) ? p->orig_m : p->lmhead_skip_k;
                uint32_t *cids = (uint32_t *)malloc((size_t)sk * sizeof(uint32_t));
                float *csc = (float *)malloc((size_t)sk * sizeof(float));
                nr_dll_select_topk_hist(coarse, p->orig_m, sk, cids);
                NrDllLmHeadS2Ctx s2c = {
                    p->sink_rows_bf16, xt, cids, csc, sk, N
                };
                nr_pool_run_work(nr_task_dll_lmhead_s2, &s2c, (uint64_t)sk * (uint64_t)N);
                for (uint32_t r = 0u; r < M; ++r) yt[r] = -1e9f;
                for (uint32_t k = 0u; k < sk; ++k) {
                    uint32_t rid = cids[k];
                    yt[rid] = csc[k] + (p->bias ? p->bias[rid] : 0.0f);
                }
                free(csc);
                free(cids);
            } else {
                memcpy(yt, coarse, (size_t)M * sizeof(float));
                if (p->bias) avx2_add_vec_f32(yt, p->bias, M);
            }
        }
        nr_aligned_free(coarse);
        nr_aligned_free(xq);
        nr_aligned_free(lut);
        nr_aligned_free(x_rot);
        goto finish_slice;
    }

    /* 4. Row-oriented Block-128 Non-Restoring Kernels (int8_4row, nf4_4row, nf3_4row, nf4_1row, fused_gate_up) */
    if ((N % 128u) != 0u) {
        nr_aligned_free(y_pad_alloc);
        nr_aligned_free(x_pad_alloc);
        return -6;
    }
    const uint32_t n_blks = N / 128u;
    uint32_t *s1_alloc = NULL;
    const uint32_t *s1_xor = p->s1_sign_xor;
    if (p->rot_mode == NR_ROT_HH1_WD1 && !s1_xor) {
        s1_alloc = (uint32_t *)nr_aligned_alloc((size_t)N * sizeof(uint32_t), 32u);
        nr_init_s1_sign_xor(N, p->rot_tag, s1_alloc);
        s1_xor = s1_alloc;
    }

    float *x_rot = (float *)nr_aligned_alloc((size_t)B * (size_t)N * sizeof(float), 32u);
    for (uint32_t t = 0u; t < B; ++t) {
        nr_wht_forward(x_src + (size_t)t * (size_t)N, x_rot + (size_t)t * (size_t)N, n_blks, p->rot_mode, s1_xor);
    }

    if (kind == NR_DTYPE_FUSED_GATE_UP_NF4) {
        float *y2_pad_alloc = NULL;
        float *y2_dst = NULL;
        if (!p->fused_do_swiglu) {
            if (!p->y_out2) {
                nr_aligned_free(x_rot);
                nr_aligned_free(s1_alloc);
                nr_aligned_free(y_pad_alloc);
                nr_aligned_free(x_pad_alloc);
                return -7;
            }
            if (p->orig_m != M) {
                y2_pad_alloc = (float *)nr_aligned_calloc((size_t)B * (size_t)M * sizeof(float), 32u);
                y2_dst = y2_pad_alloc;
            } else {
                y2_dst = p->y_out2;
            }
        }

        if (B == 1u) {
            NrPrep1 prep1;
            nr_prep1_alloc(&prep1, n_blks);
            nr_prep1_compute(x_rot, &prep1, n_blks);
            NrDllFusedGemvCtx fc = {
                M, n_blks, p->fused_do_swiglu ? 1u : 0u, &prep1,
                p->w_data, p->bias, p->bias2, y_dst, y2_dst
            };
            nr_pool_run_work(nr_task_dll_fused_gemv, &fc, 2ULL * (uint64_t)M * (uint64_t)N);
            nr_prep1_free(&prep1);
        } else {
            uint32_t n_panels = (B + 7u) / 8u;
            NrGemmPanelK8 *panels = (NrGemmPanelK8 *)calloc(n_panels, sizeof(NrGemmPanelK8));
            for (uint32_t pp = 0u; pp < n_panels; ++pp) {
                uint32_t t0 = pp * 8u;
                uint32_t kc = (B - t0 < 8u) ? (B - t0) : 8u;
                nr_panel8_alloc(&panels[pp], n_blks);
                nr_panel8_compute(x_rot + (size_t)t0 * (size_t)N, N, kc, n_blks, &panels[pp]);
            }
            float *up_tmp = p->fused_do_swiglu
                ? (float *)nr_aligned_alloc((size_t)B * (size_t)M * sizeof(float), 32u)
                : y2_dst;
            NrExecFusedGemmCtx fc = {
                M, n_blks, n_panels, panels, p->w_data, p->bias, p->bias2, y_dst, up_tmp
            };
            nr_pool_run_work(nr_task_exec_fused_gemm, &fc, 2ULL * (uint64_t)B * (uint64_t)M * (uint64_t)N);
            if (p->fused_do_swiglu) {
                for (uint32_t t = 0u; t < B; ++t) {
                    float *gt = y_dst + (size_t)t * (size_t)M;
                    const float *ut = up_tmp + (size_t)t * (size_t)M;
                    avx2_swiglu_chunk(gt, ut, gt, M);
                }
                nr_aligned_free(up_tmp);
            }
            for (uint32_t pp = 0u; pp < n_panels; ++pp) nr_panel8_free(&panels[pp]);
            free(panels);
        }

        if (y2_pad_alloc && p->y_out2) {
            for (uint32_t t = 0u; t < B; ++t) {
                memcpy(p->y_out2 + (size_t)t * (size_t)p->orig_m,
                       y2_pad_alloc + (size_t)t * (size_t)M,
                       (size_t)p->orig_m * sizeof(float));
            }
            nr_aligned_free(y2_pad_alloc);
        }
    } else if (kind == NR_DTYPE_NF4_1ROW) {
        if (B == 1u) {
            NrPrep1 prep1;
            nr_prep1_alloc(&prep1, n_blks);
            nr_prep1_compute(x_rot, &prep1, n_blks);
            NrDll1RowGemvCtx c1 = { M, n_blks, &prep1, y_dst, p->w_data };
            nr_pool_run_work(nr_task_dll_1row_gemv, &c1, (uint64_t)M * (uint64_t)N);
            nr_prep1_free(&prep1);
        } else {
            uint32_t n_panels = (B + 7u) / 8u;
            NrGemmPanelK8 *panels = (NrGemmPanelK8 *)calloc(n_panels, sizeof(NrGemmPanelK8));
            for (uint32_t pp = 0u; pp < n_panels; ++pp) {
                uint32_t t0 = pp * 8u;
                uint32_t kc = (B - t0 < 8u) ? (B - t0) : 8u;
                nr_panel8_alloc(&panels[pp], n_blks);
                nr_panel8_compute(x_rot + (size_t)t0 * (size_t)N, N, kc, n_blks, &panels[pp]);
            }
            NrExec1RowGemmCtx c1 = { M, n_blks, n_panels, panels, y_dst, p->w_data };
            nr_pool_run_work(nr_task_exec_1row_gemm, &c1, (uint64_t)B * (uint64_t)M * (uint64_t)N);
            for (uint32_t pp = 0u; pp < n_panels; ++pp) nr_panel8_free(&panels[pp]);
            free(panels);
        }
        if (p->bias) {
            for (uint32_t t = 0u; t < B; ++t) avx2_add_vec_f32(y_dst + (size_t)t * (size_t)M, p->bias, M);
        }
    } else if (kind == NR_DTYPE_INT8_4ROW || kind == NR_DTYPE_NF4_4ROW || kind == NR_DTYPE_NF3_4ROW) {
        if (B == 1u) {
            NrPrep1 prep1;
            nr_prep1_alloc(&prep1, n_blks);
            nr_prep1_compute(x_rot, &prep1, n_blks);
            NrExec4RowGemvCtx c4 = {
                kind, M, N, n_blks, &prep1, x_src, y_dst, p->w_data,
                p->bias, p->bias ? 1u : 0u, p->n_sink_rows, p->sink_row_idx, p->sink_rows_bf16
            };
            nr_pool_run_work(nr_task_exec_4row_gemv, &c4, (uint64_t)M * (uint64_t)N);
            nr_prep1_free(&prep1);
        } else {
            uint32_t n_panels = (B + 7u) / 8u;
            NrGemmPanelK8 *panels = (NrGemmPanelK8 *)calloc(n_panels, sizeof(NrGemmPanelK8));
            for (uint32_t pp = 0u; pp < n_panels; ++pp) {
                uint32_t t0 = pp * 8u;
                uint32_t kc = (B - t0 < 8u) ? (B - t0) : 8u;
                nr_panel8_alloc(&panels[pp], n_blks);
                nr_panel8_compute(x_rot + (size_t)t0 * (size_t)N, N, kc, n_blks, &panels[pp]);
            }
            NrExec4RowGemmCtx c4 = {
                kind, M, N, n_blks, B, n_panels, panels, x_src, y_dst, p->w_data,
                p->bias, p->bias ? 1u : 0u, p->n_sink_rows, p->sink_row_idx, p->sink_rows_bf16
            };
            nr_pool_run_work(nr_task_exec_4row_gemm, &c4, (uint64_t)B * (uint64_t)M * (uint64_t)N);
            for (uint32_t pp = 0u; pp < n_panels; ++pp) nr_panel8_free(&panels[pp]);
            free(panels);
        }
    } else {
        nr_aligned_free(x_rot);
        nr_aligned_free(s1_alloc);
        nr_aligned_free(y_pad_alloc);
        nr_aligned_free(x_pad_alloc);
        return -8;
    }

    nr_aligned_free(x_rot);
    nr_aligned_free(s1_alloc);

finish_slice:
    if (y_pad_alloc) {
        for (uint32_t t = 0u; t < B; ++t) {
            memcpy(p->y_out + (size_t)t * (size_t)p->orig_m,
                   y_pad_alloc + (size_t)t * (size_t)M,
                   (size_t)p->orig_m * sizeof(float));
        }
        nr_aligned_free(y_pad_alloc);
    }
    nr_aligned_free(x_pad_alloc);
    return 0;
}
#endif /* NR_BUILD_DLL */

/* ============================================================================
 * 7. Standalone Dense + MoE LLM Runner (Compiled into nr_llm_runner.exe)
 * ============================================================================ */
#if defined(NR_BUILD_CLI)

static inline void nr_embed_lookup_bf16(
    const uint16_t *embed_bf16, uint32_t token_id, float *out, uint32_t hidden
) {
    const uint16_t *row = embed_bf16 + (size_t)token_id * (size_t)hidden;
    for (uint32_t i = 0u; i < hidden; i += 8u) {
        __m128i u = _mm_loadu_si128((const __m128i *)(row + i));
        __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 16));
        _mm256_storeu_ps(out + i, f);
    }
}

static void nr_rms_norm(const float *x, const float *w, float *out, uint32_t n, float eps) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8u);
        __m256 v2 = _mm256_loadu_ps(x + i + 16u);
        __m256 v3 = _mm256_loadu_ps(x + i + 24u);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
    }
    float sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) sum_sq += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(x + i + 8u), vinv);
        _mm256_storeu_ps(out + i,      _mm256_mul_ps(a0, _mm256_loadu_ps(w + i)));
        _mm256_storeu_ps(out + i + 8u, _mm256_mul_ps(a1, _mm256_loadu_ps(w + i + 8u)));
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(a0, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i) out[i] = x[i] * inv_rms * w[i];
}

static void nr_rms_norm_unit(
    const float *x, const float *w, float *y_norm, float *y_unit, uint32_t n, float eps
) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        __m256 v1 = _mm256_loadu_ps(x + i + 8u);
        __m256 v2 = _mm256_loadu_ps(x + i + 16u);
        __m256 v3 = _mm256_loadu_ps(x + i + 24u);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    for (; i + 8u <= n; i += 8u) {
        __m256 v0 = _mm256_loadu_ps(x + i);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
    }
    float sum_sq = hsum256_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) sum_sq += x[i] * x[i];
    float inv_rms = 1.0f / sqrtf(sum_sq / (float)n + eps);
    __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv);
        _mm256_storeu_ps(y_unit + i, a0);
        _mm256_storeu_ps(y_norm + i, _mm256_mul_ps(a0, _mm256_loadu_ps(w + i)));
    }
    for (; i < n; ++i) {
        float u = x[i] * inv_rms;
        y_unit[i] = u;
        y_norm[i] = u * w[i];
    }
}

static inline void nr_silu_stats_chunk(
    const float *gate, float *silu_out, uint32_t n, float *sum_sq_out, float *max_abs_out
) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 sq = _mm256_setzero_ps(), mx = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 e = avx2_fast_exp_ps(_mm256_xor_ps(g, sign_mask));
        __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(silu_out + i, s);
        sq = _mm256_fmadd_ps(s, s, sq);
        mx = _mm256_max_ps(mx, _mm256_and_ps(s, absmask));
    }
    float sum_sq = hsum256_ps(sq);
    float max_abs = hmax256_ps(mx);
    for (; i < n; ++i) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        silu_out[i] = s;
        sum_sq += s * s;
        float as = fabsf(s);
        if (as > max_abs) max_abs = as;
    }
    *sum_sq_out = sum_sq;
    *max_abs_out = max_abs;
}

static inline void nr_swiglu_stats_chunk(
    const float *gate, const float *up, float *out, uint32_t n, float *sum_sq_out, float *max_abs_out
) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 sq = _mm256_setzero_ps(), mx = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = avx2_fast_exp_ps(_mm256_xor_ps(g, sign_mask));
        __m256 a = _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(one, e)), u);
        _mm256_storeu_ps(out + i, a);
        sq = _mm256_fmadd_ps(a, a, sq);
        mx = _mm256_max_ps(mx, _mm256_and_ps(a, absmask));
    }
    float sum_sq = hsum256_ps(sq);
    float max_abs = hmax256_ps(mx);
    for (; i < n; ++i) {
        float g = gate[i];
        float a = (g / (1.0f + expf(-g))) * up[i];
        out[i] = a;
        sum_sq += a * a;
        float aa = fabsf(a);
        if (aa > max_abs) max_abs = aa;
    }
    *sum_sq_out = sum_sq;
    *max_abs_out = max_abs;
}

static inline int nr_p4b_prep(const float *x, const float *mu, float *dx_out, uint32_t n) {
    if (!mu) return 0;
    __m256 nx0 = _mm256_setzero_ps(), nx1 = _mm256_setzero_ps();
    __m256 nd0 = _mm256_setzero_ps(), nd1 = _mm256_setzero_ps();
    uint32_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        __m256 x0 = _mm256_loadu_ps(x + i);
        __m256 x1 = _mm256_loadu_ps(x + i + 8u);
        __m256 d0 = _mm256_sub_ps(x0, _mm256_loadu_ps(mu + i));
        __m256 d1 = _mm256_sub_ps(x1, _mm256_loadu_ps(mu + i + 8u));
        _mm256_storeu_ps(dx_out + i, d0);
        _mm256_storeu_ps(dx_out + i + 8u, d1);
        nx0 = _mm256_fmadd_ps(x0, x0, nx0);
        nx1 = _mm256_fmadd_ps(x1, x1, nx1);
        nd0 = _mm256_fmadd_ps(d0, d0, nd0);
        nd1 = _mm256_fmadd_ps(d1, d1, nd1);
    }
    float norm2_x = hsum256_ps(_mm256_add_ps(nx0, nx1));
    float norm2_d = hsum256_ps(_mm256_add_ps(nd0, nd1));
    for (; i < n; ++i) {
        float xi = x[i], di = xi - mu[i];
        dx_out[i] = di;
        norm2_x += xi * xi;
        norm2_d += di * di;
    }
    return (norm2_d < 0.9801f * norm2_x) ? 1 : 0;
}

static inline void avx2_scale_vec_f32(float *dst, const float *src, float w, uint32_t n) {
    __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(vw, _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] = w * src[i];
}

static inline void avx2_fmadd_scaled_f32(float *dst, const float *src, float w, uint32_t n) {
    __m256 vw = _mm256_set1_ps(w);
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += w * src[i];
}

static inline uint32_t avx2_filter_abs_wbf16_u32(
    const float *vals, const uint16_t *w_bf16, uint32_t base_idx, uint32_t n, float thr, uint32_t *out_idx
) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 vthr = _mm256_set1_ps(thr);
    uint32_t cnt = 0u, k = 0u;
    for (; k + 8u <= n; k += 8u) {
        __m256 va = _mm256_and_ps(_mm256_loadu_ps(vals + k), absmask);
        __m128i wb = _mm_loadu_si128((const __m128i *)(w_bf16 + k));
        __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wb), 16));
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_mul_ps(va, w), vthr, _CMP_GE_OQ));
        while (mask) {
            int bit = __builtin_ctz(mask);
            out_idx[cnt++] = base_idx + k + (uint32_t)bit;
            mask &= (mask - 1);
        }
    }
    for (; k < n; ++k) {
        if (fabsf(vals[k]) * nr_bf16_to_f32(w_bf16[k]) >= thr) {
            out_idx[cnt++] = base_idx + k;
        }
    }
    return cnt;
}

static void nr_bf16_gemv_rows(
    const uint16_t *w_bf16, const float *x, float *out, uint32_t r0, uint32_t nr, uint32_t N
) {
    for (uint32_t r = 0u; r < nr; ++r) {
        const uint16_t *wr = w_bf16 + (size_t)(r0 + r) * (size_t)N;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t j = 0u;
        for (; j + 32u <= N; j += 32u) {
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wr + j + 0u))),  16));
            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wr + j + 8u))),  16));
            __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wr + j + 16u))), 16));
            __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(wr + j + 24u))), 16));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + j + 0u),  a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + j + 8u),  a1);
            a2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + j + 16u), a2);
            a3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + j + 24u), a3);
        }
        float acc = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; j < N; ++j) acc += nr_bf16_to_f32(wr[j]) * x[j];
        out[r0 + r] = acc;
    }
}

static void nr_k_rope_and_kv_store(
    float *k, const float *v, const float *k_norm_l, float rms_eps,
    const float *cos_d, const float *sin_d,
    float *k_layer_cache, float *v_layer_cache,
    uint32_t n_kvh, uint32_t head_dim, int max_seq, int pos
) {
    const uint32_t half_d = head_dim / 2u;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const size_t head_stride = (size_t)max_seq * (size_t)head_dim;

    if (k_norm_l) {
        for (uint32_t h = 0u; h < n_kvh; ++h) {
            float *kh = k + (size_t)h * (size_t)head_dim;
            nr_rms_norm(kh, k_norm_l, kh, head_dim, rms_eps);
        }
    }
    for (uint32_t h = 0u; h < n_kvh; ++h) {
        float *kh = k + (size_t)h * (size_t)head_dim;
        uint32_t i = 0u;
        for (; i + 8u <= half_d; i += 8u) {
            __m256 x1 = _mm256_loadu_ps(kh + i);
            __m256 x2 = _mm256_loadu_ps(kh + i + half_d);
            __m256 c1 = _mm256_loadu_ps(cos_d + i);
            __m256 s1 = _mm256_loadu_ps(sin_d + i);
            __m256 c2 = _mm256_loadu_ps(cos_d + i + half_d);
            __m256 s2 = _mm256_loadu_ps(sin_d + i + half_d);
            __m256 neg_x2 = _mm256_xor_ps(x2, sign_mask);
            _mm256_storeu_ps(kh + i,          _mm256_fmadd_ps(x1, c1, _mm256_mul_ps(neg_x2, s1)));
            _mm256_storeu_ps(kh + i + half_d, _mm256_fmadd_ps(x2, c2, _mm256_mul_ps(x1, s2)));
        }
        for (; i < half_d; ++i) {
            float x1 = kh[i], x2 = kh[i + half_d];
            kh[i]          = x1 * cos_d[i] - x2 * sin_d[i];
            kh[i + half_d] = x2 * cos_d[i + half_d] + x1 * sin_d[i + half_d];
        }
        memcpy(k_layer_cache + (size_t)h * head_stride + (size_t)pos * (size_t)head_dim,
               kh, (size_t)head_dim * sizeof(float));
        memcpy(v_layer_cache + (size_t)h * head_stride + (size_t)pos * (size_t)head_dim,
               v + (size_t)h * (size_t)head_dim, (size_t)head_dim * sizeof(float));
    }
}

static void nr_q_rope_and_gqa_heads(
    float *q, const float *q_norm_l, float rms_eps,
    const float *cos_d, const float *sin_d,
    const float *k_layer_cache, const float *v_layer_cache,
    uint32_t n_heads, uint32_t n_kvh, uint32_t head_dim,
    uint32_t hq_start, uint32_t n_hq,
    int max_seq, int pos, float *scores, float *o_in_out
) {
    const int seq = pos + 1;
    const uint32_t half_d = head_dim / 2u;
    const uint32_t gqa_group = n_heads / n_kvh;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const size_t head_stride = (size_t)max_seq * (size_t)head_dim;
    const uint32_t hq_end = hq_start + n_hq;
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    for (uint32_t h = hq_start; h < hq_end; ++h) {
        float *qh = q + (size_t)h * (size_t)head_dim;
        if (q_norm_l) nr_rms_norm(qh, q_norm_l, qh, head_dim, rms_eps);
        uint32_t i = 0u;
        for (; i + 8u <= half_d; i += 8u) {
            __m256 x1 = _mm256_loadu_ps(qh + i);
            __m256 x2 = _mm256_loadu_ps(qh + i + half_d);
            __m256 c1 = _mm256_loadu_ps(cos_d + i);
            __m256 s1 = _mm256_loadu_ps(sin_d + i);
            __m256 c2 = _mm256_loadu_ps(cos_d + i + half_d);
            __m256 s2 = _mm256_loadu_ps(sin_d + i + half_d);
            __m256 neg_x2 = _mm256_xor_ps(x2, sign_mask);
            _mm256_storeu_ps(qh + i,          _mm256_fmadd_ps(x1, c1, _mm256_mul_ps(neg_x2, s1)));
            _mm256_storeu_ps(qh + i + half_d, _mm256_fmadd_ps(x2, c2, _mm256_mul_ps(x1, s2)));
        }
        for (; i < half_d; ++i) {
            float x1 = qh[i], x2 = qh[i + half_d];
            qh[i]          = x1 * cos_d[i] - x2 * sin_d[i];
            qh[i + half_d] = x2 * cos_d[i + half_d] + x1 * sin_d[i + half_d];
        }

        uint32_t hkv = h / gqa_group;
        const float *kh_base = k_layer_cache + (size_t)hkv * head_stride;
        const float *vh_base = v_layer_cache + (size_t)hkv * head_stride;
        float max_sc = -1e30f;
        for (int t = 0; t < seq; ++t) {
            const float *kt = kh_base + (size_t)t * (size_t)head_dim;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            uint32_t d = 0u;
            for (; d + 16u <= head_dim; d += 16u) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d),      _mm256_loadu_ps(kt + d),      acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8u), _mm256_loadu_ps(kt + d + 8u), acc1);
            }
            for (; d + 8u <= head_dim; d += 8u) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kt + d), acc0);
            }
            float dot = hsum256_ps(_mm256_add_ps(acc0, acc1));
            for (; d < head_dim; ++d) dot += qh[d] * kt[d];
            float sc = dot * inv_sqrt_d;
            scores[t] = sc;
            if (sc > max_sc) max_sc = sc;
        }
        float sum_e = 0.0f;
        for (int t = 0; t < seq; ++t) {
            float e = expf(scores[t] - max_sc);
            scores[t] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        float *oh = o_in_out + (size_t)h * (size_t)head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        for (int t = 0; t < seq; ++t) {
            float w = scores[t] * inv_e;
            __m256 vw = _mm256_set1_ps(w);
            const float *vt = vh_base + (size_t)t * (size_t)head_dim;
            uint32_t d = 0u;
            for (; d + 8u <= head_dim; d += 8u) {
                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt + d), _mm256_loadu_ps(oh + d)));
            }
            for (; d < head_dim; ++d) oh[d] += w * vt[d];
        }
    }
}

/* ============================================================================
 * 8. Unified Dense + MoE Model Structures & Loader (NRM1 / NRP1 / NRB1 / NRL1)
 * ============================================================================ */
typedef enum {
    NR_ENG_BF16 = 0,
    NR_ENG_Q4_0 = 1,
    NR_ENG_PC   = 2
} NrEngineKind;

typedef enum {
    NR_LMH_NONE = 0,
    NR_LMH_BF16 = 1,
    NR_LMH_Q4_0 = 2,
    NR_LMH_INT8 = 3,
    NR_LMH_NF4  = 4,
    NR_LMH_SKIP = 5
} NrLmHeadKind;

typedef struct {
    const void     *m1_wgate_up_fused;
    const void     *m1_wgate;
    const void     *m1_wup;
    const void     *m1_wdown;
    const uint32_t *wdown_sink_idx;
    const uint16_t *m1_wdown_sink_bf16;
    const float    *mu_h1;
    const float    *bmf_gate;
    const float    *bmf_up;
    const uint16_t *m1_w1_bf16;
    const uint16_t *m1_cn_bf16;
    const void     *nf3_wgate;
    const void     *nf3_wup;
    const void     *p7_wgate_z0;
    const void     *p7_wgate_z1;
    const void     *p7_wup_z0;
    const void     *p7_wup_z1;
    const void     *p7_wdown_z0;
    const void     *p7_wdown_z1;
    const uint16_t *p7_wdown_z0_sink_bf16;
    const uint16_t *p7_wdown_z1_sink_bf16;
    const uint16_t *p7_w1_bf16;
    const uint16_t *p7_cn_bf16;
    uint64_t m1_wgate_up_fused_bytes;
    uint64_t m1_wgate_bytes;
    uint64_t m1_wup_bytes;
    uint64_t m1_wdown_main_bytes;
    uint64_t nf3_wgate_bytes;
    uint64_t nf3_wup_bytes;
    uint64_t p7_wgate_bytes;
    uint64_t p7_wup_z0_bytes;
    uint64_t p7_wup_z1_bytes;
    uint64_t p7_wdown_z0_bytes;
    uint64_t p7_wdown_z1_bytes;
    uint64_t wdown_sink_bytes;
    uint32_t inter_dim;
    uint32_t p7_inter_z0;
    uint32_t p7_inter_z1;
    uint32_t n_wdown_sinks;
    uint32_t has_p7;
    uint32_t has_nf3_gu;
    uint32_t has_fused;
    float    wdown_med_col_norm;
    float    tau2_a0;
    float    tau1_a1;
    float    tau2_a1;
    float    tau1_p7;
    float    tau2_p7;
} NrPcFfnPtrs;

typedef struct {
    const void     *wk;
    const float    *bk;
    const void     *wv;
    const float    *bv;
    const void     *wq;
    const float    *bq;
    const void     *wo;
    const uint32_t *wq_sink_idx;
    const uint16_t *wq_sink_bf16;
    const uint32_t *wo_sink_idx;
    const uint16_t *wo_sink_bf16;
    const float    *mu_x1;
    const float    *mu_o;
    const float    *bmf_q;
    const float    *bmf_k;
    const float    *bmf_v;
    const float    *bmf_o;
    const uint16_t *router_bf16;
    uint64_t attn_payload_bytes;
    uint64_t router_payload_bytes;
    uint32_t layer_type;
    uint32_t ffn_desc_start;
    uint32_t n_ffn_experts;
    uint32_t shared_ffn_desc_idx;
    uint32_t n_wq_sinks;
    uint32_t n_wo_sinks;
    uint32_t default_lmode;
} NrPcLayerPtrs;

typedef struct {
    const void *wgate;
    const void *wup;
    const void *wdown;
    uint64_t ffn_payload_bytes;
    uint32_t inter_dim;
} NrBaseFfnPtrs;

typedef struct {
    const void     *wq;
    const float    *bq;
    const void     *wk;
    const float    *bk;
    const void     *wv;
    const float    *bv;
    const void     *wo;
    const uint16_t *router_bf16;
    uint64_t attn_payload_bytes;
    uint64_t router_payload_bytes;
    uint32_t layer_type;
    uint32_t ffn_desc_start;
    uint32_t n_ffn_experts;
    uint32_t shared_ffn_desc_idx;
} NrBaseLayerPtrs;

typedef struct {
    NrHugePageState hp;
    NrSlab common_slab;
    NrSlab body_slab;
    NrSlab lmhead_slab;

    NrEngineKind engine_kind;
    NrLmHeadKind lmhead_kind;
    uint32_t lmhead_skip_k;

    uint32_t n_layers;
    uint32_t hidden;
    uint32_t b_hid;
    uint32_t inter;
    uint32_t n_heads;
    uint32_t n_kvh;
    uint32_t head_dim;
    uint32_t q_dim;
    uint32_t b_q;
    uint32_t kv_dim;
    uint32_t vocab;
    uint32_t vocab_pad;
    uint32_t bos_token_id;
    uint32_t tie_word_embeddings;
    uint32_t has_qkv_bias;
    uint32_t has_qk_norm;
    uint32_t rot_mode;
    uint32_t rot_wdown;
    uint32_t n_experts;
    uint32_t n_experts_per_tok;
    uint32_t moe_inter;
    uint32_t moe_norm_topk_prob;
    uint32_t has_shared_expert;
    uint32_t shared_inter;
    uint32_t n_moe_layers;
    uint32_t max_inter;
    float    rms_norm_eps;
    float    rope_theta;
    float    rope_scaling_factor;

    const uint16_t *embed_bf16;
    const uint16_t *lm_head_bf16;
    const float    *final_norm_f32;
    const float    *in_norm_f32;
    const float    *post_norm_f32;
    const float    *q_norm_f32;
    const float    *k_norm_f32;
    const uint32_t *s1_hid_xor;
    const uint32_t *s1_q_xor;
    uint32_t       *s1_hid_alloc;
    uint32_t       *s1_q_alloc;

    uint32_t       *pc_lmode;
    NrPcLayerPtrs  *pc_layers;
    NrPcFfnPtrs    *pc_ffns;
    NrBaseLayerPtrs *base_layers;
    NrBaseFfnPtrs   *base_ffns;
    uint32_t        n_ffn_descs;

    const void *lmhead_w_data;
    uint64_t    body_stored_bytes;
    uint64_t    lmhead_bytes;

    int    max_seq;
    float *cos_table;
    float *sin_table;
    float *k_cache;
    float *v_cache;
} NrModel;

static void nr_join_path(char *dst, size_t cap, const char *dir, const char *file) {
    size_t n = strlen(dir);
    if (n > 0u && (dir[n - 1u] == '/' || dir[n - 1u] == '\\')) {
        snprintf(dst, cap, "%s%s", dir, file);
    } else {
        snprintf(dst, cap, "%s/%s", dir, file);
    }
}

static NrSlab nr_read_file_slab(const char *path, NrHugePageState *hp, uint64_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: Cannot open %s\n", path);
        exit(2);
    }
    if (nr_fseek64(f, 0, SEEK_END) != 0) {
        fclose(f);
        fprintf(stderr, "ERROR: Seek failed on %s\n", path);
        exit(2);
    }
    int64_t sz64 = nr_ftell64(f);
    nr_fseek64(f, 0, SEEK_SET);
    if (sz64 < 0) {
        fclose(f);
        fprintf(stderr, "ERROR: Tell failed on %s\n", path);
        exit(2);
    }
    uint64_t sz = (uint64_t)sz64;
    NrSlab slab = nr_alloc_slab((size_t)sz, hp);
    if (slab.alloc_bytes > (size_t)sz) {
        memset(slab.ptr + (size_t)sz, 0, slab.alloc_bytes - (size_t)sz);
    }
    uint64_t done = 0ULL;
    const size_t chunk = 64u * 1024u * 1024u;
    while (done < sz) {
        size_t want = (sz - done > chunk) ? chunk : (size_t)(sz - done);
        size_t got = fread(slab.ptr + done, 1, want, f);
        if (got != want) {
            fclose(f);
            nr_free_slab(&slab);
            fprintf(stderr, "ERROR: Short read on %s\n", path);
            exit(3);
        }
        done += got;
    }
    fclose(f);
    if (out_sz) *out_sz = sz;
    return slab;
}

static uint32_t *nr_load_tokens_u32(const char *path, int n_tokens, uint32_t vocab) {
    if (n_tokens <= 0) {
        fprintf(stderr, "ERROR: n_tokens must be > 0 (got %d)\n", n_tokens);
        exit(4);
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: Cannot open tokens file %s\n", path);
        exit(2);
    }
    nr_fseek64(f, 0, SEEK_END);
    int64_t sz64 = nr_ftell64(f);
    nr_fseek64(f, 0, SEEK_SET);
    uint64_t need = (uint64_t)n_tokens * sizeof(uint32_t);
    if (sz64 < 0 || (uint64_t)sz64 < need) {
        fclose(f);
        fprintf(stderr, "ERROR: Token file %s too small\n", path);
        exit(4);
    }
    uint32_t *toks = (uint32_t *)nr_aligned_alloc((size_t)need, 64u);
    if (fread(toks, 1, (size_t)need, f) != (size_t)need) {
        fclose(f);
        nr_aligned_free(toks);
        fprintf(stderr, "ERROR: Short read on tokens file %s\n", path);
        exit(3);
    }
    fclose(f);
    for (int i = 0; i < n_tokens; ++i) {
        if (toks[i] >= vocab) {
            fprintf(stderr, "ERROR: Token %u at pos %d out of vocab [0, %u)\n", toks[i], i, vocab);
            nr_aligned_free(toks);
            exit(4);
        }
    }
    return toks;
}

static void nr_write_exact(FILE *f, const void *buf, size_t n, const char *path) {
    if (n == 0u) return;
    if (fwrite(buf, 1, n, f) != n) {
        fprintf(stderr, "ERROR: Write failed on %s\n", path);
        exit(3);
    }
}

static int nr_is_none_arg(const char *s) {
    return (!s || s[0] == '\0' || strcmp(s, "none") == 0 || strcmp(s, "-") == 0);
}

static void nr_parse_engine_mode(
    const char *mode_str, uint32_t n_layers, const uint32_t *embedded_lmodes,
    NrEngineKind *eng_out, uint32_t *lmodes_out
) {
    if (strcmp(mode_str, "bf16") == 0) {
        *eng_out = NR_ENG_BF16;
        return;
    }
    if (strcmp(mode_str, "q4_0") == 0) {
        *eng_out = NR_ENG_Q4_0;
        return;
    }
    *eng_out = NR_ENG_PC;
    if (strcmp(mode_str, "auto") == 0) {
        for (uint32_t l = 0u; l < n_layers; ++l) {
            lmodes_out[l] = embedded_lmodes ? embedded_lmodes[l] : NR_LMODE_A0_FUSED;
        }
        return;
    }
    uint32_t uniform = NR_LMODE_A0_FUSED;
    if (strcmp(mode_str, "pc_dense0") == 0)          uniform = NR_LMODE_DENSE0;
    else if (strcmp(mode_str, "pc_a0_fused") == 0)   uniform = NR_LMODE_A0_FUSED;
    else if (strcmp(mode_str, "pc_a0") == 0)         uniform = NR_LMODE_A0;
    else if (strcmp(mode_str, "pc_a1") == 0)         uniform = NR_LMODE_A1;
    else if (strcmp(mode_str, "pc_nf3_gu_a0") == 0)  uniform = NR_LMODE_NF3_GU_A0;
    else if (strcmp(mode_str, "pc_p7") == 0)         uniform = NR_LMODE_P7;
    else if (strncmp(mode_str, "pc_mask:", 8) == 0) {
        const char *ms = mode_str + 8;
        if (strlen(ms) != (size_t)n_layers) {
            fprintf(stderr, "ERROR: pc_mask length %zu != n_layers %u\n", strlen(ms), n_layers);
            exit(4);
        }
        for (uint32_t l = 0u; l < n_layers; ++l) {
            char ch = ms[l];
            if (ch == 'D')      lmodes_out[l] = NR_LMODE_DENSE0;
            else if (ch == 'F') lmodes_out[l] = NR_LMODE_A0_FUSED;
            else if (ch == '0') lmodes_out[l] = NR_LMODE_A0;
            else if (ch == '1') lmodes_out[l] = NR_LMODE_A1;
            else if (ch == '3') lmodes_out[l] = NR_LMODE_NF3_GU_A0;
            else if (ch == '7') lmodes_out[l] = NR_LMODE_P7;
            else {
                fprintf(stderr, "ERROR: Unknown pc_mask char '%c' at layer %u\n", ch, l);
                exit(4);
            }
        }
        return;
    } else {
        fprintf(stderr, "ERROR: Unknown mode '%s'\n", mode_str);
        exit(4);
    }
    for (uint32_t l = 0u; l < n_layers; ++l) lmodes_out[l] = uniform;
}

static void nr_parse_lmhead_mode(const char *s, NrLmHeadKind *kind_out, uint32_t *skip_k_out) {
    *skip_k_out = 0u;
    if (!s || strcmp(s, "none") == 0)      { *kind_out = NR_LMH_NONE; return; }
    if (strcmp(s, "bf16") == 0)            { *kind_out = NR_LMH_BF16; return; }
    if (strcmp(s, "q4_0") == 0)            { *kind_out = NR_LMH_Q4_0; return; }
    if (strcmp(s, "int8") == 0)            { *kind_out = NR_LMH_INT8; return; }
    if (strcmp(s, "nf4") == 0)             { *kind_out = NR_LMH_NF4;  return; }
    if (strncmp(s, "skip", 4) == 0) {
        int k = atoi(s + 4);
        if (k <= 0 || k > 4096) {
            fprintf(stderr, "ERROR: Invalid skip K in '%s' (must be 1..4096)\n", s);
            exit(4);
        }
        *kind_out = NR_LMH_SKIP;
        *skip_k_out = (uint32_t)k;
        return;
    }
    fprintf(stderr, "ERROR: Unknown lmhead_mode '%s'\n", s);
    exit(4);
}

static uint64_t nr_pc_ffn_stored_bytes(const NrPcFfnPtrs *F, uint32_t lmode) {
    if (lmode == NR_LMODE_P7) {
        return F->p7_wgate_bytes + F->p7_wup_z0_bytes + F->p7_wup_z1_bytes
             + F->p7_wdown_z0_bytes + F->p7_wdown_z1_bytes + F->wdown_sink_bytes;
    }
    if (lmode == NR_LMODE_NF3_GU_A0) {
        return F->nf3_wgate_bytes + F->nf3_wup_bytes + F->m1_wdown_main_bytes + F->wdown_sink_bytes;
    }
    uint64_t gu_b = (F->m1_wgate_up_fused_bytes > 0ULL && (lmode == NR_LMODE_A0_FUSED || lmode == NR_LMODE_DENSE0 || F->m1_wgate_bytes == 0ULL))
        ? F->m1_wgate_up_fused_bytes
        : (F->m1_wgate_bytes + F->m1_wup_bytes);
    return gu_b + F->m1_wdown_main_bytes + F->wdown_sink_bytes;
}

static void nr_init_rope_tables(NrModel *m) {
    uint32_t hd = m->head_dim, half_d = hd / 2u;
    size_t sz = (size_t)m->max_seq * (size_t)hd * sizeof(float);
    m->cos_table = (float *)nr_aligned_alloc(sz, 64u);
    m->sin_table = (float *)nr_aligned_alloc(sz, 64u);
    double inv_scale = (m->rope_scaling_factor > 0.0f) ? (1.0 / (double)m->rope_scaling_factor) : 1.0;
    for (int p = 0; p < m->max_seq; ++p) {
        double eff_p = (double)p * inv_scale;
        for (uint32_t i = 0u; i < half_d; ++i) {
            double ang = eff_p / pow((double)m->rope_theta, (2.0 * (double)i) / (double)hd);
            float cs = (float)cos(ang), sn = (float)sin(ang);
            m->cos_table[(size_t)p * hd + i]          = cs;
            m->cos_table[(size_t)p * hd + half_d + i] = cs;
            m->sin_table[(size_t)p * hd + i]          = sn;
            m->sin_table[(size_t)p * hd + half_d + i] = sn;
        }
    }
}

static void nr_load_model(
    NrModel *m, const char *data_dir, const char *mode_str, const char *lmh_str,
    int needed_seq, int cli_max_seq, int allow_hugepages, int alloc_kv
) {
    memset(m, 0, sizeof(*m));
    nr_hp_init(&m->hp, allow_hugepages);

    uint32_t req_skip_k = 0u;
    nr_parse_lmhead_mode(lmh_str, &m->lmhead_kind, &req_skip_k);

    /* 1. model_common.bin ("NRM1") */
    char path[1024];
    nr_join_path(path, sizeof(path), data_dir, "model_common.bin");
    uint64_t fsz = 0ULL;
    m->common_slab = nr_read_file_slab(path, &m->hp, &fsz);
    if (fsz < sizeof(NrCommonHeader)) {
        fprintf(stderr, "ERROR: Truncated model_common.bin\n");
        exit(5);
    }
    const uint8_t *cbuf = m->common_slab.ptr;
    const NrCommonHeader *ch = (const NrCommonHeader *)cbuf;
    if (ch->magic != NR_MAGIC_COMMON || ch->version != NR_FORMAT_VERSION || ch->total_file_bytes > fsz) {
        fprintf(stderr, "ERROR: Invalid model_common.bin header (magic=0x%08x ver=%u)\n", ch->magic, ch->version);
        exit(5);
    }
    m->n_layers            = ch->n_layers;
    m->hidden              = ch->hidden;
    m->b_hid               = ch->hidden / 128u;
    m->inter               = ch->inter;
    m->n_heads             = ch->n_heads;
    m->n_kvh               = ch->n_kvh;
    m->head_dim            = ch->head_dim;
    m->q_dim               = (ch->q_dim > 0u) ? ch->q_dim : (ch->n_heads * ch->head_dim);
    m->b_q                 = m->q_dim / 128u;
    m->kv_dim              = ch->n_kvh * ch->head_dim;
    m->vocab               = ch->vocab;
    m->vocab_pad           = ch->vocab_pad;
    m->bos_token_id        = ch->bos_token_id;
    m->tie_word_embeddings = ch->tie_word_embeddings;
    m->has_qkv_bias        = ch->has_qkv_bias;
    m->has_qk_norm         = ch->has_qk_norm;
    m->rot_mode            = ch->rot_mode;
    m->rot_wdown           = ch->rot_wdown;
    m->n_experts           = ch->n_experts;
    m->n_experts_per_tok   = ch->n_experts_per_tok;
    m->moe_inter           = ch->moe_inter;
    m->moe_norm_topk_prob  = ch->moe_norm_topk_prob;
    m->has_shared_expert   = ch->has_shared_expert;
    m->shared_inter        = ch->shared_inter;
    m->rms_norm_eps        = ch->rms_norm_eps;
    m->rope_theta          = ch->rope_theta;
    m->rope_scaling_factor = (ch->rope_scaling_factor > 0.0f) ? ch->rope_scaling_factor : 1.0f;

    m->embed_bf16     = (const uint16_t *)(cbuf + ch->off_embed_bf16);
    m->lm_head_bf16   = (const uint16_t *)(cbuf + ch->off_lm_head_bf16);
    m->final_norm_f32 = (const float *)(cbuf + ch->off_final_norm_f32);
    m->in_norm_f32    = (const float *)(cbuf + ch->off_in_norm_f32);
    m->post_norm_f32  = (const float *)(cbuf + ch->off_post_norm_f32);
    m->q_norm_f32     = (ch->has_qk_norm && ch->off_q_norm_f32) ? (const float *)(cbuf + ch->off_q_norm_f32) : NULL;
    m->k_norm_f32     = (ch->has_qk_norm && ch->off_k_norm_f32) ? (const float *)(cbuf + ch->off_k_norm_f32) : NULL;

    if (ch->off_s1_hid_xor != 0ULL) {
        m->s1_hid_xor = (const uint32_t *)(cbuf + ch->off_s1_hid_xor);
    } else if (m->rot_mode == NR_ROT_HH1_WD1) {
        m->s1_hid_alloc = (uint32_t *)nr_aligned_alloc((size_t)m->hidden * sizeof(uint32_t), 32u);
        nr_init_s1_sign_xor(m->hidden, 0u, m->s1_hid_alloc);
        m->s1_hid_xor = m->s1_hid_alloc;
    }
    if (ch->off_s1_q_xor != 0ULL) {
        m->s1_q_xor = (const uint32_t *)(cbuf + ch->off_s1_q_xor);
    } else if (m->rot_mode == NR_ROT_HH1_WD1) {
        m->s1_q_alloc = (uint32_t *)nr_aligned_alloc((size_t)m->q_dim * sizeof(uint32_t), 32u);
        nr_init_s1_sign_xor(m->q_dim, 1u, m->s1_q_alloc);
        m->s1_q_xor = m->s1_q_alloc;
    }

    m->pc_lmode = (uint32_t *)calloc((size_t)m->n_layers, sizeof(uint32_t));
    m->max_inter = (m->inter > 0u) ? m->inter : 4u;
    if (m->moe_inter > m->max_inter) m->max_inter = m->moe_inter;
    if (m->shared_inter > m->max_inter) m->max_inter = m->shared_inter;

    /* 2. Body pack ("NRP1" or "NRB1") */
    if (strcmp(mode_str, "bf16") == 0 || strcmp(mode_str, "q4_0") == 0) {
        m->engine_kind = (strcmp(mode_str, "bf16") == 0) ? NR_ENG_BF16 : NR_ENG_Q4_0;
        const char *bfname = (m->engine_kind == NR_ENG_BF16) ? "model_base_bf16.bin" : "model_base_q4_0.bin";
        uint32_t want_dt = (m->engine_kind == NR_ENG_BF16) ? NR_DTYPE_BF16 : NR_DTYPE_Q4_0;
        nr_join_path(path, sizeof(path), data_dir, bfname);
        m->body_slab = nr_read_file_slab(path, &m->hp, &fsz);
        const uint8_t *bbuf = m->body_slab.ptr;
        const NrBasePackHeader *bh = (const NrBasePackHeader *)bbuf;
        if (fsz < sizeof(NrBasePackHeader) || bh->magic != NR_MAGIC_BASE ||
            bh->version != NR_FORMAT_VERSION || bh->dtype_id != want_dt ||
            bh->n_layers != m->n_layers || bh->total_file_bytes > fsz) {
            fprintf(stderr, "ERROR: Invalid %s header\n", bfname);
            exit(5);
        }
        m->n_ffn_descs = bh->n_ffn_descs;
        m->base_layers = (NrBaseLayerPtrs *)calloc(m->n_layers, sizeof(NrBaseLayerPtrs));
        m->base_ffns   = (NrBaseFfnPtrs *)calloc(m->n_ffn_descs, sizeof(NrBaseFfnPtrs));
        const NrBaseLayerDesc *lds = (const NrBaseLayerDesc *)(bbuf + bh->off_layer_descs);
        const NrBaseFfnDesc   *fds = (const NrBaseFfnDesc *)(bbuf + bh->off_ffn_descs);
        for (uint32_t fi = 0u; fi < m->n_ffn_descs; ++fi) {
            m->base_ffns[fi].wgate = bbuf + fds[fi].off_wgate;
            m->base_ffns[fi].wup   = bbuf + fds[fi].off_wup;
            m->base_ffns[fi].wdown = bbuf + fds[fi].off_wdown;
            m->base_ffns[fi].ffn_payload_bytes = fds[fi].ffn_payload_bytes;
            m->base_ffns[fi].inter_dim = fds[fi].inter_dim;
            if (fds[fi].inter_dim > m->max_inter) m->max_inter = fds[fi].inter_dim;
        }
        for (uint32_t l = 0u; l < m->n_layers; ++l) {
            NrBaseLayerPtrs *dst = &m->base_layers[l];
            const NrBaseLayerDesc *d = &lds[l];
            dst->wq = bbuf + d->off_wq;
            dst->bq = d->off_bq ? (const float *)(bbuf + d->off_bq) : NULL;
            dst->wk = bbuf + d->off_wk;
            dst->bk = d->off_bk ? (const float *)(bbuf + d->off_bk) : NULL;
            dst->wv = bbuf + d->off_wv;
            dst->bv = d->off_bv ? (const float *)(bbuf + d->off_bv) : NULL;
            dst->wo = bbuf + d->off_wo;
            dst->router_bf16 = d->off_router_bf16 ? (const uint16_t *)(bbuf + d->off_router_bf16) : NULL;
            dst->attn_payload_bytes   = d->attn_payload_bytes;
            dst->router_payload_bytes = d->router_payload_bytes;
            dst->layer_type           = d->layer_type;
            dst->ffn_desc_start       = d->ffn_desc_start;
            dst->n_ffn_experts        = d->n_ffn_experts;
            dst->shared_ffn_desc_idx  = d->shared_ffn_desc_idx;
            if (d->layer_type == NR_LAYER_MOE) m->n_moe_layers++;
            m->body_stored_bytes += d->attn_payload_bytes + d->router_payload_bytes;
            for (uint32_t e = 0u; e < d->n_ffn_experts; ++e) {
                m->body_stored_bytes += m->base_ffns[d->ffn_desc_start + e].ffn_payload_bytes;
            }
            if (d->shared_ffn_desc_idx != NR_NO_FFN_DESC) {
                m->body_stored_bytes += m->base_ffns[d->shared_ffn_desc_idx].ffn_payload_bytes;
            }
        }
    } else {
        nr_join_path(path, sizeof(path), data_dir, "model_pc_pack.bin");
        m->body_slab = nr_read_file_slab(path, &m->hp, &fsz);
        const uint8_t *pbuf = m->body_slab.ptr;
        const NrPcPackHeader *ph = (const NrPcPackHeader *)pbuf;
        if (fsz < sizeof(NrPcPackHeader) || ph->magic != NR_MAGIC_PC ||
            ph->version != NR_FORMAT_VERSION || ph->n_layers != m->n_layers || ph->total_file_bytes > fsz) {
            fprintf(stderr, "ERROR: Invalid model_pc_pack.bin header\n");
            exit(5);
        }
        m->rot_mode  = ph->rot_mode;
        m->rot_wdown = ph->rot_wdown;
        const uint32_t *emb_lmodes = ph->off_layer_modes ? (const uint32_t *)(pbuf + ph->off_layer_modes) : NULL;
        nr_parse_engine_mode(mode_str, m->n_layers, emb_lmodes, &m->engine_kind, m->pc_lmode);

        m->n_ffn_descs = ph->n_ffn_descs;
        m->pc_layers = (NrPcLayerPtrs *)calloc(m->n_layers, sizeof(NrPcLayerPtrs));
        m->pc_ffns   = (NrPcFfnPtrs *)calloc(m->n_ffn_descs, sizeof(NrPcFfnPtrs));
        const NrPcLayerDesc *lds = (const NrPcLayerDesc *)(pbuf + ph->off_layer_descs);
        const NrPcFfnDesc   *fds = (const NrPcFfnDesc *)(pbuf + ph->off_ffn_descs);

        for (uint32_t fi = 0u; fi < m->n_ffn_descs; ++fi) {
            NrPcFfnPtrs *dst = &m->pc_ffns[fi];
            const NrPcFfnDesc *fd = &fds[fi];
            dst->m1_wgate_up_fused = fd->off_m1_wgate_up_fused ? (pbuf + fd->off_m1_wgate_up_fused) : NULL;
            dst->m1_wgate          = fd->off_m1_wgate ? (pbuf + fd->off_m1_wgate) : NULL;
            dst->m1_wup            = fd->off_m1_wup   ? (pbuf + fd->off_m1_wup)   : NULL;
            dst->m1_wdown          = pbuf + fd->off_m1_wdown;
            dst->wdown_sink_idx    = (fd->n_wdown_sinks && fd->off_wdown_sink_idx) ? (const uint32_t *)(pbuf + fd->off_wdown_sink_idx) : NULL;
            dst->m1_wdown_sink_bf16= (fd->n_wdown_sinks && fd->off_m1_wdown_sink_bf16) ? (const uint16_t *)(pbuf + fd->off_m1_wdown_sink_bf16) : NULL;
            dst->mu_h1             = fd->off_mu_h1    ? (const float *)(pbuf + fd->off_mu_h1)    : NULL;
            dst->bmf_gate          = fd->off_bmf_gate ? (const float *)(pbuf + fd->off_bmf_gate) : NULL;
            dst->bmf_up            = fd->off_bmf_up   ? (const float *)(pbuf + fd->off_bmf_up)   : NULL;
            dst->m1_w1_bf16        = (const uint16_t *)(pbuf + fd->off_m1_w1_bf16);
            dst->m1_cn_bf16        = (const uint16_t *)(pbuf + fd->off_m1_cn_bf16);
            dst->nf3_wgate         = fd->off_nf3_wgate ? (pbuf + fd->off_nf3_wgate) : NULL;
            dst->nf3_wup           = fd->off_nf3_wup   ? (pbuf + fd->off_nf3_wup)   : NULL;
            dst->p7_wgate_z0       = fd->off_p7_wgate_z0 ? (pbuf + fd->off_p7_wgate_z0) : NULL;
            dst->p7_wgate_z1       = fd->off_p7_wgate_z1 ? (pbuf + fd->off_p7_wgate_z1) : NULL;
            dst->p7_wup_z0         = fd->off_p7_wup_z0   ? (pbuf + fd->off_p7_wup_z0)   : NULL;
            dst->p7_wup_z1         = fd->off_p7_wup_z1   ? (pbuf + fd->off_p7_wup_z1)   : NULL;
            dst->p7_wdown_z0       = fd->off_p7_wdown_z0 ? (pbuf + fd->off_p7_wdown_z0) : NULL;
            dst->p7_wdown_z1       = fd->off_p7_wdown_z1 ? (pbuf + fd->off_p7_wdown_z1) : NULL;
            dst->p7_wdown_z0_sink_bf16 = (fd->n_wdown_sinks && fd->off_p7_wdown_z0_sink_bf16) ? (const uint16_t *)(pbuf + fd->off_p7_wdown_z0_sink_bf16) : NULL;
            dst->p7_wdown_z1_sink_bf16 = (fd->n_wdown_sinks && fd->off_p7_wdown_z1_sink_bf16) ? (const uint16_t *)(pbuf + fd->off_p7_wdown_z1_sink_bf16) : NULL;
            dst->p7_w1_bf16        = fd->off_p7_w1_bf16 ? (const uint16_t *)(pbuf + fd->off_p7_w1_bf16) : NULL;
            dst->p7_cn_bf16        = fd->off_p7_cn_bf16 ? (const uint16_t *)(pbuf + fd->off_p7_cn_bf16) : NULL;
            dst->m1_wgate_up_fused_bytes = fd->m1_wgate_up_fused_bytes;
            dst->m1_wgate_bytes      = fd->m1_wgate_bytes;
            dst->m1_wup_bytes        = fd->m1_wup_bytes;
            dst->m1_wdown_main_bytes = fd->m1_wdown_main_bytes;
            dst->nf3_wgate_bytes     = fd->nf3_wgate_bytes;
            dst->nf3_wup_bytes       = fd->nf3_wup_bytes;
            dst->p7_wgate_bytes      = fd->p7_wgate_bytes;
            dst->p7_wup_z0_bytes     = fd->p7_wup_z0_bytes;
            dst->p7_wup_z1_bytes     = fd->p7_wup_z1_bytes;
            dst->p7_wdown_z0_bytes   = fd->p7_wdown_z0_bytes;
            dst->p7_wdown_z1_bytes   = fd->p7_wdown_z1_bytes;
            dst->wdown_sink_bytes    = fd->wdown_sink_bytes;
            dst->inter_dim           = fd->inter_dim;
            dst->p7_inter_z0         = fd->p7_inter_z0;
            dst->p7_inter_z1         = fd->p7_inter_z1;
            dst->n_wdown_sinks       = fd->n_wdown_sinks;
            dst->has_p7              = fd->has_p7;
            dst->has_nf3_gu          = fd->has_nf3_gu;
            dst->has_fused           = fd->has_fused;
            dst->wdown_med_col_norm  = fd->wdown_med_col_norm;
            dst->tau2_a0             = fd->tau2_a0;
            dst->tau1_a1             = fd->tau1_a1;
            dst->tau2_a1             = fd->tau2_a1;
            dst->tau1_p7             = fd->tau1_p7;
            dst->tau2_p7             = fd->tau2_p7;
            if (fd->inter_dim > m->max_inter) m->max_inter = fd->inter_dim;
        }
        for (uint32_t l = 0u; l < m->n_layers; ++l) {
            NrPcLayerPtrs *dst = &m->pc_layers[l];
            const NrPcLayerDesc *d = &lds[l];
            dst->wk = pbuf + d->off_wk;
            dst->bk = d->off_bk ? (const float *)(pbuf + d->off_bk) : NULL;
            dst->wv = pbuf + d->off_wv;
            dst->bv = d->off_bv ? (const float *)(pbuf + d->off_bv) : NULL;
            dst->wq = pbuf + d->off_wq;
            dst->bq = d->off_bq ? (const float *)(pbuf + d->off_bq) : NULL;
            dst->wo = pbuf + d->off_wo;
            dst->wq_sink_idx  = (d->n_wq_sinks && d->off_wq_sink_idx)  ? (const uint32_t *)(pbuf + d->off_wq_sink_idx)  : NULL;
            dst->wq_sink_bf16 = (d->n_wq_sinks && d->off_wq_sink_bf16) ? (const uint16_t *)(pbuf + d->off_wq_sink_bf16) : NULL;
            dst->wo_sink_idx  = (d->n_wo_sinks && d->off_wo_sink_idx)  ? (const uint32_t *)(pbuf + d->off_wo_sink_idx)  : NULL;
            dst->wo_sink_bf16 = (d->n_wo_sinks && d->off_wo_sink_bf16) ? (const uint16_t *)(pbuf + d->off_wo_sink_bf16) : NULL;
            dst->mu_x1 = d->off_mu_x1 ? (const float *)(pbuf + d->off_mu_x1) : NULL;
            dst->mu_o  = d->off_mu_o  ? (const float *)(pbuf + d->off_mu_o)  : NULL;
            dst->bmf_q = d->off_bmf_q ? (const float *)(pbuf + d->off_bmf_q) : NULL;
            dst->bmf_k = d->off_bmf_k ? (const float *)(pbuf + d->off_bmf_k) : NULL;
            dst->bmf_v = d->off_bmf_v ? (const float *)(pbuf + d->off_bmf_v) : NULL;
            dst->bmf_o = d->off_bmf_o ? (const float *)(pbuf + d->off_bmf_o) : NULL;
            dst->router_bf16 = d->off_router_bf16 ? (const uint16_t *)(pbuf + d->off_router_bf16) : NULL;
            dst->attn_payload_bytes   = d->attn_payload_bytes;
            dst->router_payload_bytes = d->router_payload_bytes;
            dst->layer_type           = d->layer_type;
            dst->ffn_desc_start       = d->ffn_desc_start;
            dst->n_ffn_experts        = d->n_ffn_experts;
            dst->shared_ffn_desc_idx  = d->shared_ffn_desc_idx;
            dst->n_wq_sinks           = d->n_wq_sinks;
            dst->n_wo_sinks           = d->n_wo_sinks;
            dst->default_lmode        = d->default_lmode;
            if (d->layer_type == NR_LAYER_MOE) m->n_moe_layers++;
            m->body_stored_bytes += d->attn_payload_bytes + d->router_payload_bytes;
            for (uint32_t e = 0u; e < d->n_ffn_experts; ++e) {
                m->body_stored_bytes += nr_pc_ffn_stored_bytes(&m->pc_ffns[d->ffn_desc_start + e], m->pc_lmode[l]);
            }
            if (d->shared_ffn_desc_idx != NR_NO_FFN_DESC) {
                m->body_stored_bytes += nr_pc_ffn_stored_bytes(&m->pc_ffns[d->shared_ffn_desc_idx], m->pc_lmode[l]);
            }
        }
    }

    /* 3. Optional LM-Head ("NRL1") */
    if (m->lmhead_kind == NR_LMH_BF16) {
        m->lmhead_w_data = m->lm_head_bf16;
        m->lmhead_bytes  = (uint64_t)m->vocab_pad * (uint64_t)m->hidden * 2ULL;
    } else if (m->lmhead_kind != NR_LMH_NONE) {
        const char *fname = "lm_head_1bit_skip.bin";
        uint32_t want_dt = NR_DTYPE_LMH_1BIT_SKIP;
        if (m->lmhead_kind == NR_LMH_Q4_0)      { fname = "lm_head_q4_0.bin"; want_dt = NR_DTYPE_Q4_0; }
        else if (m->lmhead_kind == NR_LMH_INT8) { fname = "lm_head_int8.bin"; want_dt = NR_DTYPE_INT8_4ROW; }
        else if (m->lmhead_kind == NR_LMH_NF4)  { fname = "lm_head_nf4.bin";  want_dt = NR_DTYPE_NF4_4ROW; }
        nr_join_path(path, sizeof(path), data_dir, fname);
        m->lmhead_slab = nr_read_file_slab(path, &m->hp, &fsz);
        const NrLmHeadHeader *lh = (const NrLmHeadHeader *)m->lmhead_slab.ptr;
        if (fsz < sizeof(NrLmHeadHeader) || lh->magic != NR_MAGIC_LMHEAD ||
            lh->version != NR_FORMAT_VERSION || lh->dtype_id != want_dt ||
            lh->vocab != m->vocab || lh->vocab_pad != m->vocab_pad || lh->hidden != m->hidden) {
            fprintf(stderr, "ERROR: Invalid %s header\n", fname);
            exit(5);
        }
        m->lmhead_w_data = m->lmhead_slab.ptr + lh->off_w_data;
        if (m->lmhead_kind == NR_LMH_SKIP) {
            uint32_t eff_k = (req_skip_k > m->vocab) ? m->vocab : req_skip_k;
            m->lmhead_skip_k = eff_k;
            m->lmhead_bytes  = lh->payload_bytes + (uint64_t)eff_k * (uint64_t)m->hidden * 2ULL;
        } else {
            m->lmhead_bytes  = lh->payload_bytes;
        }
    }

    m->max_seq = (cli_max_seq > 0) ? cli_max_seq : 2048;
    if (needed_seq > m->max_seq) m->max_seq = needed_seq;
    nr_init_rope_tables(m);

    if (alloc_kv) {
        size_t kv_bytes = (size_t)m->n_layers * (size_t)m->n_kvh * (size_t)m->max_seq * (size_t)m->head_dim * sizeof(float);
        m->k_cache = (float *)nr_aligned_calloc(kv_bytes, 64u);
        m->v_cache = (float *)nr_aligned_calloc(kv_bytes, 64u);
    }
}

static void nr_free_model(NrModel *m) {
    nr_aligned_free(m->v_cache);
    nr_aligned_free(m->k_cache);
    nr_aligned_free(m->sin_table);
    nr_aligned_free(m->cos_table);
    free(m->base_ffns);
    free(m->base_layers);
    free(m->pc_ffns);
    free(m->pc_layers);
    free(m->pc_lmode);
    nr_aligned_free(m->s1_q_alloc);
    nr_aligned_free(m->s1_hid_alloc);
    nr_free_slab(&m->lmhead_slab);
    nr_free_slab(&m->body_slab);
    nr_free_slab(&m->common_slab);
    memset(m, 0, sizeof(*m));
}

/* ============================================================================
 * 9. Decode Engine (Dynamic Deterministic Chunks -> 1C == 2C == 4C == 8C == TC)
 * ============================================================================ */
typedef struct {
    uint32_t n_layers;
    uint64_t n_tokens;
    double  *layer_up_skip_sum;
    double  *layer_dn_skip_sum;
    double   body_eff_dram_bytes_sum;
    double   moe_active_exp_sum;
    uint64_t prep_q_blks, prep_q_2l;
    uint64_t prep_o_blks, prep_o_2l;
    uint64_t prep_h_blks, prep_h_2l;
} NrStatsAccum;

typedef struct {
    double qkv_us;
    double attn_us;
    double wo_us;
    double ffn_gu_us;
    double wdown_us;
    double other_body_us;
} NrStageTimer;

typedef struct {
    double   eff_dram_bytes;
    uint64_t act_up;
    uint64_t act_dn;
    uint64_t tot_inter;
} NrFfnExecStats;

typedef struct __attribute__((aligned(64))) {
    const NrModel     *m;
    uint32_t           cur_layer;
    int                cur_pos;
    const float       *cur_cos_d;
    const float       *cur_sin_d;
    const NrPcFfnPtrs *cur_pc_ffn;
    const NrBaseFfnPtrs *cur_base_ffn;
    const uint16_t    *cur_router_bf16;
    uint32_t           cur_n_experts;

    float cur_tau1, cur_tau2, eff_thr_s, eff_thr_a;
    int   mf_q, mf_o, mf_h;

    uint32_t cur_n_chunks;
    uint32_t cur_ch_start[NR_MAX_CHUNKS];
    uint32_t cur_ch_len[NR_MAX_CHUNKS];
    uint32_t cur_z0_chunks, cur_z1_chunks;
    uint32_t cur_z0_start[NR_MAX_CHUNKS], cur_z0_len[NR_MAX_CHUNKS];
    uint32_t cur_z1_start[NR_MAX_CHUNKS], cur_z1_len[NR_MAX_CHUNKS];
    uint32_t max_chunks_alloc;
    uint32_t chunk_stride;

    float *x_cur, *x_norm1, *x_dx, *x_rot;
    float *q_buf, *k_buf, *v_buf, *o_in, *o_dx, *o_rot, *y_attn;
    float *h1, *h1_norm, *h1_dx, *h1_rot;
    float *gate_buf, *silu_buf, *up_buf, *swiglu;
    float *y_ffn, *y_ffn_total, *y_rot_tmp, *rot_tmp;
    float *x_final_norm, *x_final_unit, *lmh_rot;

    float    *router_logits, *router_probs, *router_sel_weights;
    uint32_t *router_sel_ids;

    /* 2-Stage LM-Head buffers (dynamic lmh_n_chunks) */
    uint32_t  lmh_n_chunks;
    uint8_t  *lmh_lut_u8;
    int32_t  *lmh_xq_tmp;
    uint32_t *lmh_hist;          /* lmh_n_chunks * 1024 */
    uint32_t  lmh_cand_ids[4096];
    float     lmh_cand_scores[4096];
    int       lmh_chunk_has_rows[NR_MAX_CHUNKS];
    float     lmh_chunk_max[NR_MAX_CHUNKS];
    float     lmh_chunk_min[NR_MAX_CHUNKS];
    uint32_t  lmh_strict_off[NR_MAX_CHUNKS];
    uint32_t  lmh_bnd_off[NR_MAX_CHUNKS];
    float     lmh_hist_lo, lmh_hist_scale;
    int       lmh_b_cut;
    int       lmh_s2_has_cand[NR_MAX_CHUNKS];
    float     lmh_s2_best_val[NR_MAX_CHUNKS];
    uint32_t  lmh_s2_best_id[NR_MAX_CHUNKS];
    uint32_t  lmh_best_tok;

    NrPrep1 prep_q, prep_o, prep_h, prep_lmh;

    float     chunk_sum_sq_s[NR_MAX_CHUNKS], chunk_max_abs_s[NR_MAX_CHUNKS];
    float     chunk_sum_sq_a[NR_MAX_CHUNKS], chunk_max_abs_a[NR_MAX_CHUNKS];
    uint32_t  chunk_active_up[NR_MAX_CHUNKS], chunk_active_up_z0[NR_MAX_CHUNKS], chunk_active_up_z1[NR_MAX_CHUNKS];
    uint32_t  chunk_active_dn[NR_MAX_CHUNKS], chunk_active_dn_z0[NR_MAX_CHUNKS], chunk_active_dn_z1[NR_MAX_CHUNKS];
    uint32_t *act1_rows, *act1_z0_rows, *act1_z1_rows;
    uint32_t *act2_buf, *act2_z0_buf, *act2_z1_buf;
    float    *up_packed_buf, *up_z0_buf, *up_z1_buf;
    float    *y_chunks;       /* max_chunks_alloc * hidden */
    float    *y_sink_chunks;  /* max_chunks_alloc * NR_MAX_SINK_ROWS */

    uint32_t  scores_stride;
    float    *scores_buf;
    float    *logits_buf;
    float    *lmh_coarse_scores;
    uint32_t *lmh_bnd_ids;
} NrRuntimeCtx;

static NrRuntimeCtx *nr_ctx_create(const NrModel *m) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)nr_aligned_calloc(sizeof(NrRuntimeCtx), 64u);
    c->m = m;
    c->max_chunks_alloc = nr_det_chunks_for_units((m->max_inter >= 4u) ? (m->max_inter / 4u) : 1u);
    uint32_t tmp_s[NR_MAX_CHUNKS], tmp_l[NR_MAX_CHUNKS];
    nr_compute_chunks_mult4(m->max_inter, c->max_chunks_alloc, tmp_s, tmp_l);
    uint32_t max_ch = (tmp_l[0] > 16u) ? tmp_l[0] : 16u;
    c->chunk_stride = (max_ch + 15u) & ~15u;

    size_t hid_b = (size_t)m->hidden * sizeof(float);
    size_t q_b   = (size_t)m->q_dim * sizeof(float);
    size_t kv_b  = (size_t)m->kv_dim * sizeof(float);
    size_t int_b = (size_t)m->max_inter * sizeof(float);
    size_t chk_u = (size_t)c->max_chunks_alloc * (size_t)c->chunk_stride * sizeof(uint32_t);
    size_t chk_f = (size_t)c->max_chunks_alloc * (size_t)c->chunk_stride * sizeof(float);

    c->x_cur        = (float *)nr_aligned_calloc(hid_b, 64u);
    c->x_norm1      = (float *)nr_aligned_calloc(hid_b, 64u);
    c->x_dx         = (float *)nr_aligned_calloc(hid_b, 64u);
    c->x_rot        = (float *)nr_aligned_calloc(hid_b, 64u);
    c->q_buf        = (float *)nr_aligned_calloc(q_b, 64u);
    c->k_buf        = (float *)nr_aligned_calloc(kv_b, 64u);
    c->v_buf        = (float *)nr_aligned_calloc(kv_b, 64u);
    c->o_in         = (float *)nr_aligned_calloc(q_b, 64u);
    c->o_dx         = (float *)nr_aligned_calloc(q_b, 64u);
    c->o_rot        = (float *)nr_aligned_calloc(q_b, 64u);
    c->y_attn       = (float *)nr_aligned_calloc(hid_b, 64u);
    c->h1           = (float *)nr_aligned_calloc(hid_b, 64u);
    c->h1_norm      = (float *)nr_aligned_calloc(hid_b, 64u);
    c->h1_dx        = (float *)nr_aligned_calloc(hid_b, 64u);
    c->h1_rot       = (float *)nr_aligned_calloc(hid_b, 64u);
    c->gate_buf     = (float *)nr_aligned_calloc(int_b, 64u);
    c->silu_buf     = (float *)nr_aligned_calloc(int_b, 64u);
    c->up_buf       = (float *)nr_aligned_calloc(int_b, 64u);
    c->swiglu       = (float *)nr_aligned_calloc(int_b, 64u);
    c->y_ffn        = (float *)nr_aligned_calloc(hid_b, 64u);
    c->y_ffn_total  = (float *)nr_aligned_calloc(hid_b, 64u);
    c->y_rot_tmp    = (float *)nr_aligned_calloc(hid_b, 64u);
    c->rot_tmp      = (float *)nr_aligned_calloc(hid_b > q_b ? hid_b : q_b, 64u);
    c->x_final_norm = (float *)nr_aligned_calloc(hid_b, 64u);
    c->x_final_unit = (float *)nr_aligned_calloc(hid_b, 64u);
    c->lmh_rot      = (float *)nr_aligned_calloc(hid_b, 64u);

    uint32_t max_exp = (m->n_experts > 0u) ? m->n_experts : 1u;
    uint32_t max_tk  = (m->n_experts_per_tok > 0u) ? m->n_experts_per_tok : 1u;
    c->router_logits      = (float *)nr_aligned_calloc((size_t)max_exp * sizeof(float), 64u);
    c->router_probs       = (float *)nr_aligned_calloc((size_t)max_exp * sizeof(float), 64u);
    c->router_sel_ids     = (uint32_t *)nr_aligned_calloc((size_t)max_tk * sizeof(uint32_t), 64u);
    c->router_sel_weights = (float *)nr_aligned_calloc((size_t)max_tk * sizeof(float), 64u);

    c->act1_rows     = (uint32_t *)nr_aligned_calloc(chk_u, 64u);
    c->act1_z0_rows  = (uint32_t *)nr_aligned_calloc(chk_u, 64u);
    c->act1_z1_rows  = (uint32_t *)nr_aligned_calloc(chk_u, 64u);
    c->act2_buf      = (uint32_t *)nr_aligned_calloc(chk_u, 64u);
    c->act2_z0_buf   = (uint32_t *)nr_aligned_calloc(chk_u, 64u);
    c->act2_z1_buf   = (uint32_t *)nr_aligned_calloc(chk_u, 64u);
    c->up_packed_buf = (float *)nr_aligned_calloc(chk_f, 64u);
    c->up_z0_buf     = (float *)nr_aligned_calloc(chk_f, 64u);
    c->up_z1_buf     = (float *)nr_aligned_calloc(chk_f, 64u);
    c->y_chunks      = (float *)nr_aligned_calloc((size_t)c->max_chunks_alloc * hid_b, 64u);
    c->y_sink_chunks = (float *)nr_aligned_calloc((size_t)c->max_chunks_alloc * NR_MAX_SINK_ROWS * sizeof(float), 64u);

    if (m->engine_kind == NR_ENG_PC) {
        nr_prep1_alloc(&c->prep_q, m->b_hid);
        nr_prep1_alloc(&c->prep_o, m->b_q);
        nr_prep1_alloc(&c->prep_h, m->b_hid);
    }
    if (m->lmhead_kind == NR_LMH_INT8 || m->lmhead_kind == NR_LMH_NF4) {
        nr_prep1_alloc(&c->prep_lmh, m->b_hid);
    }
    if (m->lmhead_kind == NR_LMH_SKIP) {
        c->lmh_n_chunks      = nr_det_chunks_for_units(m->vocab_pad / 32u);
        c->lmh_lut_u8        = (uint8_t *)nr_aligned_calloc((size_t)m->b_hid * 512u, 64u);
        c->lmh_xq_tmp        = (int32_t *)nr_aligned_calloc((size_t)m->hidden * sizeof(int32_t), 64u);
        c->lmh_hist          = (uint32_t *)nr_aligned_calloc((size_t)c->lmh_n_chunks * 1024u * sizeof(uint32_t), 64u);
        c->lmh_coarse_scores = (float *)nr_aligned_calloc((size_t)m->vocab_pad * sizeof(float), 64u);
        c->lmh_bnd_ids       = (uint32_t *)nr_aligned_calloc((size_t)m->vocab_pad * sizeof(uint32_t), 64u);
    }
    c->scores_stride = (uint32_t)(((size_t)m->max_seq + 15u) & ~15u);
    uint32_t nt_alloc = nr_rt_get_num_threads();
    c->scores_buf = (float *)nr_aligned_calloc((size_t)nt_alloc * (size_t)c->scores_stride * sizeof(float), 64u);
    if (m->lmhead_kind != NR_LMH_NONE) {
        c->logits_buf = (float *)nr_aligned_calloc((size_t)m->vocab_pad * sizeof(float), 64u);
    }
    return c;
}

static void nr_ctx_destroy(NrRuntimeCtx *c) {
    if (!c) return;
    nr_aligned_free(c->lmh_bnd_ids);
    nr_aligned_free(c->lmh_coarse_scores);
    nr_aligned_free(c->lmh_hist);
    nr_aligned_free(c->lmh_xq_tmp);
    nr_aligned_free(c->lmh_lut_u8);
    nr_aligned_free(c->logits_buf);
    nr_aligned_free(c->scores_buf);
    nr_prep1_free(&c->prep_lmh);
    nr_prep1_free(&c->prep_h);
    nr_prep1_free(&c->prep_o);
    nr_prep1_free(&c->prep_q);
    nr_aligned_free(c->y_sink_chunks);
    nr_aligned_free(c->y_chunks);
    nr_aligned_free(c->up_z1_buf);
    nr_aligned_free(c->up_z0_buf);
    nr_aligned_free(c->up_packed_buf);
    nr_aligned_free(c->act2_z1_buf);
    nr_aligned_free(c->act2_z0_buf);
    nr_aligned_free(c->act2_buf);
    nr_aligned_free(c->act1_z1_rows);
    nr_aligned_free(c->act1_z0_rows);
    nr_aligned_free(c->act1_rows);
    nr_aligned_free(c->router_sel_weights);
    nr_aligned_free(c->router_sel_ids);
    nr_aligned_free(c->router_probs);
    nr_aligned_free(c->router_logits);
    nr_aligned_free(c->lmh_rot);
    nr_aligned_free(c->x_final_unit);
    nr_aligned_free(c->x_final_norm);
    nr_aligned_free(c->rot_tmp);
    nr_aligned_free(c->y_rot_tmp);
    nr_aligned_free(c->y_ffn_total);
    nr_aligned_free(c->y_ffn);
    nr_aligned_free(c->swiglu);
    nr_aligned_free(c->up_buf);
    nr_aligned_free(c->silu_buf);
    nr_aligned_free(c->gate_buf);
    nr_aligned_free(c->h1_rot);
    nr_aligned_free(c->h1_dx);
    nr_aligned_free(c->h1_norm);
    nr_aligned_free(c->h1);
    nr_aligned_free(c->y_attn);
    nr_aligned_free(c->o_rot);
    nr_aligned_free(c->o_dx);
    nr_aligned_free(c->o_in);
    nr_aligned_free(c->v_buf);
    nr_aligned_free(c->k_buf);
    nr_aligned_free(c->q_buf);
    nr_aligned_free(c->x_rot);
    nr_aligned_free(c->x_dx);
    nr_aligned_free(c->x_norm1);
    nr_aligned_free(c->x_cur);
    nr_aligned_free(c);
}

/* --- Decode Worker Tasks --- */
static void nr_task_gqa_heads(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    uint32_t hq0 = 0u, nhq = 0u;
    nr_partition_u32(tid, nt, m->n_heads, &hq0, &nhq);
    if (nhq == 0u) return;
    const size_t layer_kv_stride = (size_t)m->n_kvh * (size_t)m->max_seq * (size_t)m->head_dim;
    const float *qn_l = m->q_norm_f32 ? (m->q_norm_f32 + (size_t)c->cur_layer * (size_t)m->head_dim) : NULL;
    nr_q_rope_and_gqa_heads(
        c->q_buf, qn_l, m->rms_norm_eps, c->cur_cos_d, c->cur_sin_d,
        m->k_cache + (size_t)c->cur_layer * layer_kv_stride,
        m->v_cache + (size_t)c->cur_layer * layer_kv_stride,
        m->n_heads, m->n_kvh, m->head_dim, hq0, nhq,
        m->max_seq, c->cur_pos,
        c->scores_buf + (size_t)tid * (size_t)c->scores_stride, c->o_in
    );
}

static void nr_task_moe_router(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    uint32_t r0 = 0u, nr = 0u;
    nr_partition_u32(tid, nt, c->cur_n_experts, &r0, &nr);
    if (nr == 0u) return;
    nr_bf16_gemv_rows(c->cur_router_bf16, c->h1_norm, c->router_logits, r0, nr, c->m->hidden);
}

static void nr_task_base_qkv(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrBaseLayerPtrs *L = &m->base_layers[c->cur_layer];
    uint32_t q_rg0 = 0u, q_nrg = 0u, k_rg0 = 0u, k_nrg = 0u;
    nr_partition_u32(tid, nt, m->q_dim / 4u, &q_rg0, &q_nrg);
    nr_partition_u32(tid, nt, m->kv_dim / 4u, &k_rg0, &k_nrg);
    uint32_t hq = L->bq ? 1u : 0u, hk = L->bk ? 1u : 0u, hv = L->bv ? 1u : 0u;
    if (m->engine_kind == NR_ENG_BF16) {
        if (q_nrg) {
            NrGemvBaseBf16Args a = { (const uint16_t *)L->wq, L->bq, c->x_norm1, c->q_buf + q_rg0 * 4u, m->hidden, q_rg0, q_nrg, hq };
            nr_gemv_base_bf16_4row(&a);
        }
        if (k_nrg) {
            NrGemvBaseBf16Args ak = { (const uint16_t *)L->wk, L->bk, c->x_norm1, c->k_buf + k_rg0 * 4u, m->hidden, k_rg0, k_nrg, hk };
            NrGemvBaseBf16Args av = { (const uint16_t *)L->wv, L->bv, c->x_norm1, c->v_buf + k_rg0 * 4u, m->hidden, k_rg0, k_nrg, hv };
            nr_gemv_base_bf16_4row(&ak);
            nr_gemv_base_bf16_4row(&av);
        }
    } else {
        if (q_nrg) {
            NrGemvBaseQ4_0Args a = { (const uint8_t *)L->wq, L->bq, c->x_norm1, c->q_buf + q_rg0 * 4u, m->hidden, q_rg0, q_nrg, hq };
            nr_gemv_base_q4_0_4row(&a);
        }
        if (k_nrg) {
            NrGemvBaseQ4_0Args ak = { (const uint8_t *)L->wk, L->bk, c->x_norm1, c->k_buf + k_rg0 * 4u, m->hidden, k_rg0, k_nrg, hk };
            NrGemvBaseQ4_0Args av = { (const uint8_t *)L->wv, L->bv, c->x_norm1, c->v_buf + k_rg0 * 4u, m->hidden, k_rg0, k_nrg, hv };
            nr_gemv_base_q4_0_4row(&ak);
            nr_gemv_base_q4_0_4row(&av);
        }
    }
}

static void nr_task_base_wo(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrBaseLayerPtrs *L = &m->base_layers[c->cur_layer];
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, m->hidden / 4u, &rg0, &nrg);
    if (!nrg) return;
    if (m->engine_kind == NR_ENG_BF16) {
        NrGemvBaseBf16Args a = { (const uint16_t *)L->wo, NULL, c->o_in, c->y_attn + rg0 * 4u, m->q_dim, rg0, nrg, 0u };
        nr_gemv_base_bf16_4row(&a);
    } else {
        NrGemvBaseQ4_0Args a = { (const uint8_t *)L->wo, NULL, c->o_in, c->y_attn + rg0 * 4u, m->q_dim, rg0, nrg, 0u };
        nr_gemv_base_q4_0_4row(&a);
    }
}

static void nr_task_base_ffn_gu(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrBaseFfnPtrs *F = c->cur_base_ffn;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, F->inter_dim / 4u, &rg0, &nrg);
    if (!nrg) return;
    uint32_t r0 = rg0 * 4u, nr = nrg * 4u;
    if (m->engine_kind == NR_ENG_BF16) {
        NrGemvBaseBf16Args ag = { (const uint16_t *)F->wgate, NULL, c->h1_norm, c->gate_buf + r0, m->hidden, rg0, nrg, 0u };
        NrGemvBaseBf16Args au = { (const uint16_t *)F->wup,   NULL, c->h1_norm, c->up_buf + r0,   m->hidden, rg0, nrg, 0u };
        nr_gemv_base_bf16_4row(&ag);
        nr_gemv_base_bf16_4row(&au);
    } else {
        NrGemvBaseQ4_0Args ag = { (const uint8_t *)F->wgate, NULL, c->h1_norm, c->gate_buf + r0, m->hidden, rg0, nrg, 0u };
        NrGemvBaseQ4_0Args au = { (const uint8_t *)F->wup,   NULL, c->h1_norm, c->up_buf + r0,   m->hidden, rg0, nrg, 0u };
        nr_gemv_base_q4_0_4row(&ag);
        nr_gemv_base_q4_0_4row(&au);
    }
    avx2_swiglu_chunk(c->gate_buf + r0, c->up_buf + r0, c->swiglu + r0, nr);
}

static void nr_task_base_ffn_wdown(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrBaseFfnPtrs *F = c->cur_base_ffn;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, m->hidden / 4u, &rg0, &nrg);
    if (!nrg) return;
    if (m->engine_kind == NR_ENG_BF16) {
        NrGemvBaseBf16Args ad = { (const uint16_t *)F->wdown, NULL, c->swiglu, c->y_ffn + rg0 * 4u, F->inter_dim, rg0, nrg, 0u };
        nr_gemv_base_bf16_4row(&ad);
    } else {
        NrGemvBaseQ4_0Args ad = { (const uint8_t *)F->wdown, NULL, c->swiglu, c->y_ffn + rg0 * 4u, F->inter_dim, rg0, nrg, 0u };
        nr_gemv_base_q4_0_4row(&ad);
    }
}

static void nr_task_pc_qkv(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcLayerPtrs *L = &m->pc_layers[c->cur_layer];
    const float *x_eff = c->mf_q ? c->x_dx : c->x_norm1;
    uint32_t q_rg0 = 0u, q_nrg = 0u, k_rg0 = 0u, k_nrg = 0u;
    nr_partition_u32(tid, nt, m->q_dim / 4u, &q_rg0, &q_nrg);
    nr_partition_u32(tid, nt, m->kv_dim / 4u, &k_rg0, &k_nrg);

    if (q_nrg) {
        uint32_t q0 = q_rg0 * 4u, qr = q_nrg * 4u;
        NrGemv4RowArgs aq = {
            c->prep_q.x_hi, c->prep_q.x_lo, c->prep_q.scale_x, c->prep_q.corr,
            c->prep_q.idx_1l, c->prep_q.idx_2l, x_eff, c->q_buf + q0,
            q_rg0, q_nrg, c->prep_q.n_1l, c->prep_q.n_2l,
            L->bq ? 1u : 0u, L->n_wq_sinks, (const uint8_t *)L->wq, L->bq,
            L->wq_sink_idx, L->wq_sink_bf16, m->b_hid, 0u
        };
        nr_gemv_nf4_u8rel_4row_nta(&aq);
        if (c->mf_q && L->bmf_q) avx2_add_vec_f32(c->q_buf + q0, L->bmf_q + q0, qr);
    }
    if (k_nrg) {
        uint32_t k0 = k_rg0 * 4u, kr = k_nrg * 4u;
        NrGemv4RowArgs ak = {
            c->prep_q.x_hi, c->prep_q.x_lo, c->prep_q.scale_x, c->prep_q.corr,
            c->prep_q.idx_1l, c->prep_q.idx_2l, x_eff, c->k_buf + k0,
            k_rg0, k_nrg, c->prep_q.n_1l, c->prep_q.n_2l,
            L->bk ? 1u : 0u, 0u, (const uint8_t *)L->wk, L->bk, NULL, NULL, m->b_hid, 0u
        };
        NrGemv4RowArgs av = {
            c->prep_q.x_hi, c->prep_q.x_lo, c->prep_q.scale_x, c->prep_q.corr,
            c->prep_q.idx_1l, c->prep_q.idx_2l, x_eff, c->v_buf + k0,
            k_rg0, k_nrg, c->prep_q.n_1l, c->prep_q.n_2l,
            L->bv ? 1u : 0u, 0u, (const uint8_t *)L->wv, L->bv, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_int8_u8rel_4row_nta(&ak);
        nr_gemv_int8_u8rel_4row_nta(&av);
        if (c->mf_q) {
            if (L->bmf_k) avx2_add_vec_f32(c->k_buf + k0, L->bmf_k + k0, kr);
            if (L->bmf_v) avx2_add_vec_f32(c->v_buf + k0, L->bmf_v + k0, kr);
        }
    }
}

static void nr_task_pc_wo(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcLayerPtrs *L = &m->pc_layers[c->cur_layer];
    const float *o_eff = c->mf_o ? c->o_dx : c->o_in;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, m->hidden / 4u, &rg0, &nrg);
    if (!nrg) return;
    uint32_t r0 = rg0 * 4u, nr = nrg * 4u;
    NrGemv4RowArgs ao = {
        c->prep_o.x_hi, c->prep_o.x_lo, c->prep_o.scale_x, c->prep_o.corr,
        c->prep_o.idx_1l, c->prep_o.idx_2l, o_eff, c->y_attn + r0,
        rg0, nrg, c->prep_o.n_1l, c->prep_o.n_2l,
        0u, L->n_wo_sinks, (const uint8_t *)L->wo, NULL,
        L->wo_sink_idx, L->wo_sink_bf16, m->b_q, 0u
    };
    nr_gemv_nf4_u8rel_4row_nta(&ao);
    if (c->mf_o && L->bmf_o) avx2_add_vec_f32(c->y_attn + r0, L->bmf_o + r0, nr);
}

static void nr_task_pc_m1_gu_fused(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    const float *bg = (c->mf_h && F->bmf_gate) ? F->bmf_gate : NULL;
    const float *bu = (c->mf_h && F->bmf_up)   ? F->bmf_up   : NULL;
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t r0 = c->cur_ch_start[ch], len = c->cur_ch_len[ch];
        if (!len) {
            c->chunk_sum_sq_a[ch] = 0.0f; c->chunk_max_abs_a[ch] = 0.0f; c->chunk_active_up[ch] = 0u;
            continue;
        }
        NrGemvFusedGateUpArgs af = {
            c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
            c->prep_h.idx_1l, c->prep_h.idx_2l,
            (const uint8_t *)F->m1_wgate_up_fused, bg, bu,
            c->swiglu + r0, NULL,
            &c->chunk_sum_sq_a[ch], &c->chunk_max_abs_a[ch],
            r0 / 4u, len / 4u, c->prep_h.n_1l, c->prep_h.n_2l, m->b_hid, 1u
        };
        nr_gemv_fused_wgate_wup_nf4_u8rel_4row_nta(&af);
        c->chunk_active_up[ch] = len;
    }
}

static void nr_task_pc_m1_gu_dense(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const float *h_eff = c->mf_h ? c->h1_dx : c->h1_norm;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t r0 = c->cur_ch_start[ch], len = c->cur_ch_len[ch];
        if (!len) {
            c->chunk_sum_sq_a[ch] = 0.0f; c->chunk_max_abs_a[ch] = 0.0f; c->chunk_active_up[ch] = 0u;
            continue;
        }
        NrGemv4RowArgs ag = {
            c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
            c->prep_h.idx_1l, c->prep_h.idx_2l, h_eff, c->gate_buf + r0,
            r0 / 4u, len / 4u, c->prep_h.n_1l, c->prep_h.n_2l,
            0u, 0u, (const uint8_t *)F->m1_wgate, NULL, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_nf4_u8rel_4row_nta(&ag);
        if (c->mf_h && F->bmf_gate) avx2_add_vec_f32(c->gate_buf + r0, F->bmf_gate + r0, len);
        NrGemv1RowArgs au = {
            c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
            c->prep_h.idx_1l, c->prep_h.idx_2l, NULL, c->up_buf + r0,
            r0, len, c->prep_h.n_1l, c->prep_h.n_2l,
            (const uint8_t *)F->m1_wup, m->b_hid, 0u
        };
        nr_gemv_nf4_u8rel_1row_nta(&au);
        if (c->mf_h && F->bmf_up) avx2_add_vec_f32(c->up_buf + r0, F->bmf_up + r0, len);
        nr_swiglu_stats_chunk(c->gate_buf + r0, c->up_buf + r0, c->swiglu + r0, len,
                              &c->chunk_sum_sq_a[ch], &c->chunk_max_abs_a[ch]);
        c->chunk_active_up[ch] = len;
    }
}

static void nr_task_pc_nf3_gu_dense(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const float *h_eff = c->mf_h ? c->h1_dx : c->h1_norm;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t r0 = c->cur_ch_start[ch], len = c->cur_ch_len[ch];
        if (!len) {
            c->chunk_sum_sq_a[ch] = 0.0f; c->chunk_max_abs_a[ch] = 0.0f; c->chunk_active_up[ch] = 0u;
            continue;
        }
        NrGemv4RowArgs ag = {
            c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr255,
            c->prep_h.idx_1l, c->prep_h.idx_2l, h_eff, c->gate_buf + r0,
            r0 / 4u, len / 4u, c->prep_h.n_1l, c->prep_h.n_2l,
            0u, 0u, (const uint8_t *)F->nf3_wgate, NULL, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_nf3_u8rel_4row_nta(&ag);
        if (c->mf_h && F->bmf_gate) avx2_add_vec_f32(c->gate_buf + r0, F->bmf_gate + r0, len);
        NrGemv4RowArgs au = {
            c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr255,
            c->prep_h.idx_1l, c->prep_h.idx_2l, h_eff, c->up_buf + r0,
            r0 / 4u, len / 4u, c->prep_h.n_1l, c->prep_h.n_2l,
            0u, 0u, (const uint8_t *)F->nf3_wup, NULL, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_nf3_u8rel_4row_nta(&au);
        if (c->mf_h && F->bmf_up) avx2_add_vec_f32(c->up_buf + r0, F->bmf_up + r0, len);
        nr_swiglu_stats_chunk(c->gate_buf + r0, c->up_buf + r0, c->swiglu + r0, len,
                              &c->chunk_sum_sq_a[ch], &c->chunk_max_abs_a[ch]);
        c->chunk_active_up[ch] = len;
    }
}

static void nr_task_pc_m1_gate_silu(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const float *h_eff = c->mf_h ? c->h1_dx : c->h1_norm;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t r0 = c->cur_ch_start[ch], len = c->cur_ch_len[ch];
        if (!len) { c->chunk_sum_sq_s[ch] = 0.0f; c->chunk_max_abs_s[ch] = 0.0f; continue; }
        NrGemv4RowArgs ag = {
            c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
            c->prep_h.idx_1l, c->prep_h.idx_2l, h_eff, c->gate_buf + r0,
            r0 / 4u, len / 4u, c->prep_h.n_1l, c->prep_h.n_2l,
            0u, 0u, (const uint8_t *)F->m1_wgate, NULL, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_nf4_u8rel_4row_nta(&ag);
        if (c->mf_h && F->bmf_gate) avx2_add_vec_f32(c->gate_buf + r0, F->bmf_gate + r0, len);
        nr_silu_stats_chunk(c->gate_buf + r0, c->silu_buf + r0, len, &c->chunk_sum_sq_s[ch], &c->chunk_max_abs_s[ch]);
    }
}

static void nr_task_pc_m1_up_sparse_swiglu(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const float thr_s = c->eff_thr_s;
    const int use_bmf_up = (c->mf_h && F->bmf_up != NULL);
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t r0 = c->cur_ch_start[ch], len = c->cur_ch_len[ch];
        if (!len) { c->chunk_active_up[ch] = 0u; c->chunk_sum_sq_a[ch] = 0.0f; c->chunk_max_abs_a[ch] = 0.0f; continue; }
        uint32_t *act1 = c->act1_rows + (size_t)ch * (size_t)c->chunk_stride;
        float *up_pk = c->up_packed_buf + (size_t)ch * (size_t)c->chunk_stride;
        uint32_t n_act1;
        if (thr_s <= 0.0f) {
            for (uint32_t k = 0u; k < len; ++k) act1[k] = r0 + k;
            n_act1 = len;
        } else {
            n_act1 = avx2_filter_abs_wbf16_u32(c->silu_buf + r0, F->m1_w1_bf16 + r0, r0, len, thr_s, act1);
        }
        c->chunk_active_up[ch] = n_act1;
        if (n_act1 > 0u) {
            NrGemv1RowArgs au = {
                c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
                c->prep_h.idx_1l, c->prep_h.idx_2l, (n_act1 == len) ? NULL : act1, up_pk,
                r0, n_act1, c->prep_h.n_1l, c->prep_h.n_2l, (const uint8_t *)F->m1_wup, m->b_hid, 0u
            };
            nr_gemv_nf4_u8rel_1row_nta(&au);
        }
        float sq = 0.0f, mx = 0.0f;
        for (uint32_t k = 0u; k < n_act1; ++k) {
            uint32_t j = act1[k];
            float u = use_bmf_up ? (up_pk[k] + F->bmf_up[j]) : up_pk[k];
            float a = c->silu_buf[j] * u;
            c->swiglu[j] = a;
            sq += a * a;
            float aa = fabsf(a);
            if (aa > mx) mx = aa;
        }
        c->chunk_sum_sq_a[ch] = sq;
        c->chunk_max_abs_a[ch] = mx;
    }
}

static void nr_task_pc_m1_wdown(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const float thr_a = c->eff_thr_a;
    const int stage1_sparse = (c->cur_tau1 > 0.0f);
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t *act2 = c->act2_buf + (size_t)ch * (size_t)c->chunk_stride;
        uint32_t n_act2 = 0u;
        if (stage1_sparse) {
            const uint32_t *act1 = c->act1_rows + (size_t)ch * (size_t)c->chunk_stride;
            const uint32_t n_act1 = c->chunk_active_up[ch];
            if (thr_a <= 0.0f) {
                if (n_act1) memcpy(act2, act1, (size_t)n_act1 * sizeof(uint32_t));
                n_act2 = n_act1;
            } else {
                for (uint32_t k = 0u; k < n_act1; ++k) {
                    uint32_t j = act1[k];
                    if (fabsf(c->swiglu[j]) * nr_bf16_to_f32(F->m1_cn_bf16[j]) >= thr_a) act2[n_act2++] = j;
                }
            }
        } else {
            uint32_t j0 = c->cur_ch_start[ch], len = c->cur_ch_len[ch];
            if (thr_a <= 0.0f) {
                for (uint32_t k = 0u; k < len; ++k) act2[k] = j0 + k;
                n_act2 = len;
            } else if (len) {
                n_act2 = avx2_filter_abs_wbf16_u32(c->swiglu + j0, F->m1_cn_bf16 + j0, j0, len, thr_a, act2);
            }
        }
        c->chunk_active_dn[ch] = n_act2;
        NrGemvWDownColArgs ad = {
            c->swiglu, act2, c->y_chunks + (size_t)ch * (size_t)m->hidden,
            (const uint8_t *)F->m1_wdown,
            (F->n_wdown_sinks > 0u) ? F->m1_wdown_sink_bf16 : NULL,
            (F->n_wdown_sinks > 0u) ? (c->y_sink_chunks + (size_t)ch * NR_MAX_SINK_ROWS) : NULL,
            n_act2, 0u, F->n_wdown_sinks,
            (F->n_wdown_sinks > 0u) ? F->inter_dim : 0u,
            m->b_hid, F->inter_dim
        };
        nr_gemv_wdown_col_nf4_u8rel_nta(&ad);
    }
}

static void nr_task_pc_p7_gate_silu(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const uint32_t z0 = F->p7_inter_z0;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t loc0 = (ch < c->cur_z0_chunks) ? c->cur_z0_start[ch] : 0u;
        uint32_t len0 = (ch < c->cur_z0_chunks) ? c->cur_z0_len[ch]   : 0u;
        uint32_t loc1 = (ch < c->cur_z1_chunks) ? c->cur_z1_start[ch] : 0u;
        uint32_t len1 = (ch < c->cur_z1_chunks) ? c->cur_z1_len[ch]   : 0u;
        float sq0 = 0.0f, mx0 = 0.0f, sq1 = 0.0f, mx1 = 0.0f;
        if (len0) {
            NrGemv4RowArgs ag0 = {
                c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
                c->prep_h.idx_1l, c->prep_h.idx_2l, c->h1_norm, c->gate_buf + loc0,
                loc0 / 4u, len0 / 4u, c->prep_h.n_1l, c->prep_h.n_2l,
                0u, 0u, (const uint8_t *)F->p7_wgate_z0, NULL, NULL, NULL, m->b_hid, 0u
            };
            nr_gemv_nf4_u8rel_4row_nta(&ag0);
            nr_silu_stats_chunk(c->gate_buf + loc0, c->silu_buf + loc0, len0, &sq0, &mx0);
        }
        if (len1) {
            uint32_t g1 = z0 + loc1;
            NrGemv4RowArgs ag1 = {
                c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr255,
                c->prep_h.idx_1l, c->prep_h.idx_2l, c->h1_norm, c->gate_buf + g1,
                loc1 / 4u, len1 / 4u, c->prep_h.n_1l, c->prep_h.n_2l,
                0u, 0u, (const uint8_t *)F->p7_wgate_z1, NULL, NULL, NULL, m->b_hid, 0u
            };
            nr_gemv_nf3_u8rel_4row_nta(&ag1);
            nr_silu_stats_chunk(c->gate_buf + g1, c->silu_buf + g1, len1, &sq1, &mx1);
        }
        c->chunk_sum_sq_s[ch] = sq0 + sq1;
        c->chunk_max_abs_s[ch] = (mx0 > mx1) ? mx0 : mx1;
    }
}

static void nr_task_pc_p7_up_sparse_swiglu(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const uint32_t z0 = F->p7_inter_z0;
    const float thr_s = c->eff_thr_s;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t loc0 = (ch < c->cur_z0_chunks) ? c->cur_z0_start[ch] : 0u;
        uint32_t len0 = (ch < c->cur_z0_chunks) ? c->cur_z0_len[ch]   : 0u;
        uint32_t loc1 = (ch < c->cur_z1_chunks) ? c->cur_z1_start[ch] : 0u;
        uint32_t len1 = (ch < c->cur_z1_chunks) ? c->cur_z1_len[ch]   : 0u;
        uint32_t z1_g0 = z0 + loc1;
        uint32_t *act0 = c->act1_z0_rows + (size_t)ch * (size_t)c->chunk_stride;
        uint32_t *act1 = c->act1_z1_rows + (size_t)ch * (size_t)c->chunk_stride;
        float *up_z0   = c->up_z0_buf + (size_t)ch * (size_t)c->chunk_stride;
        float *up_z1   = c->up_z1_buf + (size_t)ch * (size_t)c->chunk_stride;
        uint32_t n0 = 0u, n1 = 0u;
        if (thr_s <= 0.0f) {
            for (uint32_t k = 0u; k < len0; ++k) act0[k] = loc0 + k;
            for (uint32_t k = 0u; k < len1; ++k) act1[k] = loc1 + k;
            n0 = len0; n1 = len1;
        } else {
            if (len0) n0 = avx2_filter_abs_wbf16_u32(c->silu_buf + loc0, F->p7_w1_bf16 + loc0, loc0, len0, thr_s, act0);
            if (len1) n1 = avx2_filter_abs_wbf16_u32(c->silu_buf + z1_g0, F->p7_w1_bf16 + z1_g0, loc1, len1, thr_s, act1);
        }
        c->chunk_active_up_z0[ch] = n0;
        c->chunk_active_up_z1[ch] = n1;
        c->chunk_active_up[ch] = n0 + n1;
        if (n0) {
            NrGemv1RowArgs au0 = {
                c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr,
                c->prep_h.idx_1l, c->prep_h.idx_2l, (n0 == len0) ? NULL : act0, up_z0,
                loc0, n0, c->prep_h.n_1l, c->prep_h.n_2l, (const uint8_t *)F->p7_wup_z0, m->b_hid, 0u
            };
            nr_gemv_nf4_u8rel_1row_nta(&au0);
        }
        if (n1) {
            NrGemv1RowArgs au1 = {
                c->prep_h.x_hi, c->prep_h.x_lo, c->prep_h.scale_x, c->prep_h.corr255,
                c->prep_h.idx_1l, c->prep_h.idx_2l, (n1 == len1) ? NULL : act1, up_z1,
                loc1, n1, c->prep_h.n_1l, c->prep_h.n_2l, (const uint8_t *)F->p7_wup_z1, m->b_hid, 0u
            };
            nr_gemv_nf3_u8rel_1row_nta(&au1);
        }
        float sq = 0.0f, mx = 0.0f;
        for (uint32_t k = 0u; k < n0; ++k) {
            uint32_t j = act0[k];
            float a = c->silu_buf[j] * up_z0[k];
            c->swiglu[j] = a; sq += a * a;
            float aa = fabsf(a); if (aa > mx) mx = aa;
        }
        for (uint32_t k = 0u; k < n1; ++k) {
            uint32_t j = z0 + act1[k];
            float a = c->silu_buf[j] * up_z1[k];
            c->swiglu[j] = a; sq += a * a;
            float aa = fabsf(a); if (aa > mx) mx = aa;
        }
        c->chunk_sum_sq_a[ch] = sq;
        c->chunk_max_abs_a[ch] = mx;
    }
}

static void nr_task_pc_p7_wdown(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const NrPcFfnPtrs *F = c->cur_pc_ffn;
    const uint32_t z0 = F->p7_inter_z0, z1 = F->p7_inter_z1;
    const float thr_a = c->eff_thr_a;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->cur_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        const uint32_t *a1_0 = c->act1_z0_rows + (size_t)ch * (size_t)c->chunk_stride;
        const uint32_t *a1_1 = c->act1_z1_rows + (size_t)ch * (size_t)c->chunk_stride;
        const uint32_t n1_0 = c->chunk_active_up_z0[ch], n1_1 = c->chunk_active_up_z1[ch];
        uint32_t *act2_z0 = c->act2_z0_buf + (size_t)ch * (size_t)c->chunk_stride;
        uint32_t *act2_z1 = c->act2_z1_buf + (size_t)ch * (size_t)c->chunk_stride;
        uint32_t n2_0 = 0u, n2_1 = 0u;
        if (thr_a <= 0.0f) {
            if (n1_0) memcpy(act2_z0, a1_0, (size_t)n1_0 * sizeof(uint32_t));
            if (n1_1) memcpy(act2_z1, a1_1, (size_t)n1_1 * sizeof(uint32_t));
            n2_0 = n1_0; n2_1 = n1_1;
        } else {
            for (uint32_t k = 0u; k < n1_0; ++k) {
                uint32_t j = a1_0[k];
                if (fabsf(c->swiglu[j]) * nr_bf16_to_f32(F->p7_cn_bf16[j]) >= thr_a) act2_z0[n2_0++] = j;
            }
            for (uint32_t k = 0u; k < n1_1; ++k) {
                uint32_t loc = a1_1[k], j = z0 + loc;
                if (fabsf(c->swiglu[j]) * nr_bf16_to_f32(F->p7_cn_bf16[j]) >= thr_a) act2_z1[n2_1++] = loc;
            }
        }
        c->chunk_active_dn_z0[ch] = n2_0;
        c->chunk_active_dn_z1[ch] = n2_1;
        c->chunk_active_dn[ch] = n2_0 + n2_1;
        float *y_ch = c->y_chunks + (size_t)ch * (size_t)m->hidden;
        float *ys_ch = (F->n_wdown_sinks > 0u) ? (c->y_sink_chunks + (size_t)ch * NR_MAX_SINK_ROWS) : NULL;
        NrGemvWDownColArgs a0 = {
            c->swiglu, act2_z0, y_ch, (const uint8_t *)F->p7_wdown_z0,
            (F->n_wdown_sinks > 0u) ? F->p7_wdown_z0_sink_bf16 : NULL, ys_ch,
            n2_0, 0u, F->n_wdown_sinks, (F->n_wdown_sinks > 0u) ? z0 : 0u, m->b_hid, z0
        };
        NrGemvWDownColArgs a1 = {
            c->swiglu + z0, act2_z1, y_ch, (const uint8_t *)F->p7_wdown_z1,
            (F->n_wdown_sinks > 0u) ? F->p7_wdown_z1_sink_bf16 : NULL, ys_ch,
            n2_1, 1u, F->n_wdown_sinks, (F->n_wdown_sinks > 0u) ? z1 : 0u, m->b_hid, z1
        };
        nr_gemv_wdown_col_nf4_u8rel_nta(&a0);
        nr_gemv_wdown_col_nf3_u8rel_nta(&a1);
    }
}

static void nr_reduce_wdown_chunks(
    const float *y_chunks, const float *y_sink_chunks, uint32_t n_chunks,
    uint32_t hidden, uint32_t b_hid, uint32_t n_sinks, const uint32_t *sink_idx,
    float *y_rot_tmp, float *rot_tmp, float *y_out,
    uint32_t wd_rot_mode, const uint32_t *s1_hid_xor
) {
    for (uint32_t i = 0u; i < hidden; i += 8u) {
        __m256 acc = _mm256_loadu_ps(y_chunks + i);
        for (uint32_t ch = 1u; ch < n_chunks; ++ch) {
            acc = _mm256_add_ps(acc, _mm256_loadu_ps(y_chunks + (size_t)ch * (size_t)hidden + i));
        }
        _mm256_storeu_ps(y_rot_tmp + i, acc);
    }
    const uint32_t *s1 = (wd_rot_mode == NR_ROT_HH1_WD1) ? s1_hid_xor : NULL;
    nr_wht_inverse(y_rot_tmp, y_out, rot_tmp, b_hid, wd_rot_mode, s1);
    for (uint32_t s = 0u; s < n_sinks; ++s) {
        float acc = y_sink_chunks[s];
        for (uint32_t ch = 1u; ch < n_chunks; ++ch) {
            acc += y_sink_chunks[(size_t)ch * NR_MAX_SINK_ROWS + s];
        }
        y_out[sink_idx[s]] = acc;
    }
}

/* --- 2-Stage Dynamic Candidate Skip LM-Head Tasks (Dynamic Chunks -> 1C == TC == 0.0) --- */
static inline void nr_lmh_chunk_bounds(
    uint32_t ch, uint32_t n_chunks, uint32_t total_grp, uint32_t *grp0_out, uint32_t *n_grp_out
) {
    nr_partition_u32((int)ch, (int)n_chunks, total_grp, grp0_out, n_grp_out);
}

static inline __m256i nr_lmh_bins_avx2(const float *ptr, __m256 vlo, __m256 vscale, __m256i vzero, __m256i vmaxb) {
    __m256i vb = _mm256_cvttps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr), vlo), vscale));
    return _mm256_min_epi32(_mm256_max_epi32(vb, vzero), vmaxb);
}

static inline int nr_lmh_bin_scalar(float v, float lo, float scale) {
    int b = (int)((v - lo) * scale);
    if (b < 0) b = 0;
    if (b > 1023) b = 1023;
    return b;
}

static inline int nr_lmh_id_better(uint32_t a, uint32_t b, const float *scores) {
    return (scores[a] > scores[b]) || (scores[a] == scores[b] && a < b);
}

static inline void nr_lmh_sift_down(uint32_t *arr, uint32_t n, uint32_t i, const float *scores) {
    uint32_t val = arr[i];
    for (;;) {
        uint32_t left = 2u * i + 1u;
        if (left >= n) break;
        uint32_t best = left, right = left + 1u;
        if (right < n && nr_lmh_id_better(arr[right], arr[left], scores)) best = right;
        if (!nr_lmh_id_better(arr[best], val, scores)) break;
        arr[i] = arr[best];
        i = best;
    }
    arr[i] = val;
}

static void nr_task_lmh_skip_stage1(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const uint32_t total_grp = m->vocab_pad / 32u;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->lmh_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t grp0 = 0u, n_grp = 0u;
        nr_lmh_chunk_bounds(ch, c->lmh_n_chunks, total_grp, &grp0, &n_grp);
        if (!n_grp) { c->lmh_chunk_has_rows[ch] = 0; continue; }
        uint32_t row0 = grp0 * 32u, n_rows = n_grp * 32u, row_end = row0 + n_rows;
        NrGemvLmHead1BitArgs a = {
            c->lmh_lut_u8, (const uint8_t *)m->lmhead_w_data,
            c->lmh_coarse_scores + row0, &c->lmh_chunk_max[ch],
            grp0, n_grp, m->b_hid, 0u
        };
        nr_gemv_lmhead_1bit_32row_nta(&a);
        if (row_end <= m->vocab) {
            c->lmh_chunk_has_rows[ch] = 1;
            const float *sc = c->lmh_coarse_scores + row0;
            __m256 mn0 = _mm256_loadu_ps(sc + 0u), mn1 = _mm256_loadu_ps(sc + 8u);
            __m256 mn2 = _mm256_loadu_ps(sc + 16u), mn3 = _mm256_loadu_ps(sc + 24u);
            for (uint32_t i = 32u; i < n_rows; i += 32u) {
                mn0 = _mm256_min_ps(mn0, _mm256_loadu_ps(sc + i + 0u));
                mn1 = _mm256_min_ps(mn1, _mm256_loadu_ps(sc + i + 8u));
                mn2 = _mm256_min_ps(mn2, _mm256_loadu_ps(sc + i + 16u));
                mn3 = _mm256_min_ps(mn3, _mm256_loadu_ps(sc + i + 24u));
            }
            c->lmh_chunk_min[ch] = hmin256_ps(_mm256_min_ps(_mm256_min_ps(mn0, mn1), _mm256_min_ps(mn2, mn3)));
        } else {
            uint32_t real_end = (row0 < m->vocab) ? m->vocab : row0;
            for (uint32_t r = real_end; r < row_end; ++r) c->lmh_coarse_scores[r] = -1e30f;
            if (real_end <= row0) {
                c->lmh_chunk_has_rows[ch] = 0;
            } else {
                c->lmh_chunk_has_rows[ch] = 1;
                float mn = c->lmh_coarse_scores[row0], mx = mn;
                for (uint32_t r = row0 + 1u; r < real_end; ++r) {
                    float v = c->lmh_coarse_scores[r];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                c->lmh_chunk_min[ch] = mn;
                c->lmh_chunk_max[ch] = mx;
            }
        }
    }
}

static void nr_task_lmh_skip_hist(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const uint32_t total_grp = m->vocab_pad / 32u;
    const float lo = c->lmh_hist_lo, sc_bin = c->lmh_hist_scale;
    const __m256 vlo = _mm256_set1_ps(lo), vscale = _mm256_set1_ps(sc_bin);
    const __m256i vzero = _mm256_setzero_si256(), vmaxb = _mm256_set1_epi32(1023);
    __attribute__((aligned(32))) int32_t b8[8];
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->lmh_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t *h = c->lmh_hist + (size_t)ch * 1024u;
        memset(h, 0, 1024u * sizeof(uint32_t));
        if (!c->lmh_chunk_has_rows[ch]) continue;
        uint32_t grp0 = 0u, n_grp = 0u;
        nr_lmh_chunk_bounds(ch, c->lmh_n_chunks, total_grp, &grp0, &n_grp);
        uint32_t row0 = grp0 * 32u, row_end = row0 + n_grp * 32u;
        uint32_t real_end = (row_end > m->vocab) ? m->vocab : row_end;
        uint32_t n_real = (real_end > row0) ? (real_end - row0) : 0u;
        const float *sc = c->lmh_coarse_scores + row0;
        uint32_t i = 0u;
        for (; i + 8u <= n_real; i += 8u) {
            _mm256_store_si256((__m256i *)b8, nr_lmh_bins_avx2(sc + i, vlo, vscale, vzero, vmaxb));
            for (int j = 0; j < 8; ++j) h[b8[j]]++;
        }
        for (; i < n_real; ++i) h[nr_lmh_bin_scalar(sc[i], lo, sc_bin)]++;
    }
}

static void nr_task_lmh_skip_gather(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const uint32_t total_grp = m->vocab_pad / 32u;
    const float lo = c->lmh_hist_lo, sc_bin = c->lmh_hist_scale;
    const int b_cut = c->lmh_b_cut;
    const __m256 vlo = _mm256_set1_ps(lo), vscale = _mm256_set1_ps(sc_bin);
    const __m256i vzero = _mm256_setzero_si256(), vmaxb = _mm256_set1_epi32(1023), vbcut = _mm256_set1_epi32(b_cut);
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->lmh_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        if (!c->lmh_chunk_has_rows[ch]) continue;
        uint32_t grp0 = 0u, n_grp = 0u;
        nr_lmh_chunk_bounds(ch, c->lmh_n_chunks, total_grp, &grp0, &n_grp);
        uint32_t row0 = grp0 * 32u, row_end = row0 + n_grp * 32u;
        uint32_t real_end = (row_end > m->vocab) ? m->vocab : row_end;
        uint32_t n_real = (real_end > row0) ? (real_end - row0) : 0u;
        const float *sc = c->lmh_coarse_scores + row0;
        uint32_t *strict_dst = c->lmh_cand_ids + c->lmh_strict_off[ch];
        uint32_t *bnd_dst    = c->lmh_bnd_ids  + c->lmh_bnd_off[ch];
        uint32_t sp = 0u, bp = 0u, i = 0u;
        for (; i + 8u <= n_real; i += 8u) {
            __m256i vb = nr_lmh_bins_avx2(sc + i, vlo, vscale, vzero, vmaxb);
            int ms = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vb, vbcut)));
            while (ms) { int lane = __builtin_ctz(ms); strict_dst[sp++] = row0 + i + (uint32_t)lane; ms &= (ms - 1); }
            int mb = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, vbcut)));
            while (mb) { int lane = __builtin_ctz(mb); bnd_dst[bp++] = row0 + i + (uint32_t)lane; mb &= (mb - 1); }
        }
        for (; i < n_real; ++i) {
            int b = nr_lmh_bin_scalar(sc[i], lo, sc_bin);
            if (b > b_cut) strict_dst[sp++] = row0 + i;
            else if (b == b_cut) bnd_dst[bp++] = row0 + i;
        }
    }
}

static void nr_task_lmh_skip_stage2(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    const uint32_t skip_k = m->lmhead_skip_k;
    uint32_t ch0 = 0u, nch = 0u;
    nr_partition_u32(tid, nt, c->lmh_n_chunks, &ch0, &nch);
    for (uint32_t ch = ch0; ch < ch0 + nch; ++ch) {
        uint32_t c0 = 0u, n_c = 0u;
        nr_partition_u32((int)ch, (int)c->lmh_n_chunks, skip_k, &c0, &n_c);
        if (!n_c) { c->lmh_s2_has_cand[ch] = 0; continue; }
        c->lmh_s2_has_cand[ch] = 1;
        NrGemvLmHeadBf16SparseArgs a = {
            m->lm_head_bf16, c->x_final_norm, c->lmh_cand_ids + c0, c->lmh_cand_scores + c0,
            n_c, m->hidden, 0ULL
        };
        nr_gemv_lmhead_bf16_sparse_1row(&a);
        float bv = c->lmh_cand_scores[c0];
        uint32_t bi = c->lmh_cand_ids[c0];
        for (uint32_t i = 1u; i < n_c; ++i) {
            float v = c->lmh_cand_scores[c0 + i];
            uint32_t id = c->lmh_cand_ids[c0 + i];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        c->lmh_s2_best_val[ch] = bv;
        c->lmh_s2_best_id[ch]  = bi;
    }
}

static void nr_task_lmhead_dense(int tid, int nt, void *vctx) {
    NrRuntimeCtx *c = (NrRuntimeCtx *)vctx;
    const NrModel *m = c->m;
    uint32_t rg0 = 0u, nrg = 0u;
    nr_partition_u32(tid, nt, m->vocab_pad / 4u, &rg0, &nrg);
    if (!nrg) return;
    uint32_t r0 = rg0 * 4u;
    if (m->lmhead_kind == NR_LMH_BF16) {
        NrGemvBaseBf16Args a = { (const uint16_t *)m->lmhead_w_data, NULL, c->x_final_norm, c->logits_buf + r0, m->hidden, rg0, nrg, 0u };
        nr_gemv_base_bf16_4row(&a);
    } else if (m->lmhead_kind == NR_LMH_Q4_0) {
        NrGemvBaseQ4_0Args a = { (const uint8_t *)m->lmhead_w_data, NULL, c->x_final_norm, c->logits_buf + r0, m->hidden, rg0, nrg, 0u };
        nr_gemv_base_q4_0_4row(&a);
    } else if (m->lmhead_kind == NR_LMH_INT8) {
        NrGemv4RowArgs a = {
            c->prep_lmh.x_hi, c->prep_lmh.x_lo, c->prep_lmh.scale_x, c->prep_lmh.corr,
            c->prep_lmh.idx_1l, c->prep_lmh.idx_2l, c->x_final_norm, c->logits_buf + r0,
            rg0, nrg, c->prep_lmh.n_1l, c->prep_lmh.n_2l,
            0u, 0u, (const uint8_t *)m->lmhead_w_data, NULL, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_int8_u8rel_4row_nta(&a);
    } else if (m->lmhead_kind == NR_LMH_NF4) {
        NrGemv4RowArgs a = {
            c->prep_lmh.x_hi, c->prep_lmh.x_lo, c->prep_lmh.scale_x, c->prep_lmh.corr,
            c->prep_lmh.idx_1l, c->prep_lmh.idx_2l, c->x_final_norm, c->logits_buf + r0,
            rg0, nrg, c->prep_lmh.n_1l, c->prep_lmh.n_2l,
            0u, 0u, (const uint8_t *)m->lmhead_w_data, NULL, NULL, NULL, m->b_hid, 0u
        };
        nr_gemv_nf4_u8rel_4row_nta(&a);
    }
}

static void nr_run_moe_router_vec(
    const float *router_logits, uint32_t n_experts, uint32_t top_k, uint32_t norm_topk_prob,
    float *probs_tmp, uint32_t *sel_ids_out, float *sel_weights_out
) {
    float mx = router_logits[0];
    for (uint32_t e = 1u; e < n_experts; ++e) if (router_logits[e] > mx) mx = router_logits[e];
    float sum_e = 0.0f;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        float p = expf(router_logits[e] - mx);
        probs_tmp[e] = p;
        sum_e += p;
    }
    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    for (uint32_t e = 0u; e < n_experts; ++e) probs_tmp[e] *= inv_s;

    float sel_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t best_e = UINT32_MAX;
        float best_p = -1.0f;
        for (uint32_t e = 0u; e < n_experts; ++e) {
            int seen = 0;
            for (uint32_t j = 0u; j < k; ++j) if (sel_ids_out[j] == e) { seen = 1; break; }
            if (seen) continue;
            float p = probs_tmp[e];
            if (best_e == UINT32_MAX || p > best_p || (p == best_p && e < best_e)) {
                best_p = p; best_e = e;
            }
        }
        sel_ids_out[k] = best_e;
        sel_weights_out[k] = best_p;
        sel_sum += best_p;
    }
    if (norm_topk_prob && sel_sum > 0.0f) {
        float inv_sel = 1.0f / sel_sum;
        for (uint32_t k = 0u; k < top_k; ++k) sel_weights_out[k] *= inv_sel;
    }
}

static void nr_run_moe_router_decode(
    NrRuntimeCtx *c, const uint16_t *router_bf16, uint32_t n_experts, uint32_t top_k, uint32_t norm_topk_prob
) {
    if (n_experts >= 32u && nr_rt_get_num_threads() > 1u) {
        c->cur_router_bf16 = router_bf16;
        c->cur_n_experts   = n_experts;
        nr_pool_run(nr_task_moe_router, c);
    } else {
        nr_bf16_gemv_rows(router_bf16, c->h1_norm, c->router_logits, 0u, n_experts, c->m->hidden);
    }
    nr_run_moe_router_vec(c->router_logits, n_experts, top_k, norm_topk_prob,
                          c->router_probs, c->router_sel_ids, c->router_sel_weights);
}

static void nr_run_single_pc_ffn(
    NrRuntimeCtx *c, const NrPcFfnPtrs *F, uint32_t lmode,
    const float **prepared_mu_h1_io, int want_stats, NrFfnExecStats *fstats, NrStageTimer *st_tm
) {
    const NrModel *m = c->m;
    const uint32_t wd_rmode = m->rot_wdown ? m->rot_mode : NR_ROT_BLK128;
    const uint32_t *h_s1 = (m->rot_mode == NR_ROT_HH1_WD1) ? m->s1_hid_xor : NULL;
    c->cur_pc_ffn = F;
    double t0 = st_tm ? nr_now_us() : 0.0;

    if (lmode == NR_LMODE_P7 && F->has_p7) {
        c->cur_tau1 = F->tau1_p7;
        c->cur_tau2 = F->tau2_p7;
        if (*prepared_mu_h1_io != NULL) {
            c->mf_h = 0;
            nr_wht_forward(c->h1_norm, c->h1_rot, m->b_hid, m->rot_mode, h_s1);
            nr_prep1_compute(c->h1_rot, &c->prep_h, m->b_hid);
            *prepared_mu_h1_io = NULL;
        }
        c->cur_z0_chunks = nr_det_chunks_for_units(F->p7_inter_z0 / 4u);
        c->cur_z1_chunks = nr_det_chunks_for_units(F->p7_inter_z1 / 4u);
        c->cur_n_chunks  = (c->cur_z0_chunks > c->cur_z1_chunks) ? c->cur_z0_chunks : c->cur_z1_chunks;
        nr_compute_chunks_mult4(F->p7_inter_z0, c->cur_z0_chunks, c->cur_z0_start, c->cur_z0_len);
        nr_compute_chunks_mult4(F->p7_inter_z1, c->cur_z1_chunks, c->cur_z1_start, c->cur_z1_len);

        nr_pool_run(nr_task_pc_p7_gate_silu, c);
        c->eff_thr_s = 0.0f;
        if (F->tau1_p7 > 0.0f) {
            float sq_s = 0.0f, mx_s = 0.0f;
            for (uint32_t ch = 0u; ch < c->cur_n_chunks; ++ch) {
                sq_s += c->chunk_sum_sq_s[ch];
                if (c->chunk_max_abs_s[ch] > mx_s) mx_s = c->chunk_max_abs_s[ch];
            }
            float rms_s = sqrtf(sq_s / (float)F->inter_dim);
            if (rms_s > 1e-30f && (mx_s / rms_s) >= 4.0f) c->eff_thr_s = F->tau1_p7 * rms_s;
        }
        nr_pool_run(nr_task_pc_p7_up_sparse_swiglu, c);
        double t1 = st_tm ? nr_now_us() : 0.0;
        if (st_tm) st_tm->ffn_gu_us += (t1 - t0);

        c->eff_thr_a = 0.0f;
        if (F->tau2_p7 > 0.0f) {
            float sq_a = 0.0f, mx_a = 0.0f;
            for (uint32_t ch = 0u; ch < c->cur_n_chunks; ++ch) {
                sq_a += c->chunk_sum_sq_a[ch];
                if (c->chunk_max_abs_a[ch] > mx_a) mx_a = c->chunk_max_abs_a[ch];
            }
            float rms_a = sqrtf(sq_a / (float)F->inter_dim);
            if (rms_a > 1e-30f && (mx_a / rms_a) >= 5.5f) c->eff_thr_a = F->tau2_p7 * rms_a * F->wdown_med_col_norm;
        }
        nr_pool_run(nr_task_pc_p7_wdown, c);
        nr_reduce_wdown_chunks(c->y_chunks, c->y_sink_chunks, c->cur_n_chunks,
                               m->hidden, m->b_hid, F->n_wdown_sinks, F->wdown_sink_idx,
                               c->y_rot_tmp, c->rot_tmp, c->y_ffn, wd_rmode, m->s1_hid_xor);
        if (st_tm) st_tm->wdown_us += (nr_now_us() - t1);

        if (want_stats && fstats) {
            uint32_t u0 = 0u, u1 = 0u, d0 = 0u, d1 = 0u;
            for (uint32_t ch = 0u; ch < c->cur_n_chunks; ++ch) {
                u0 += c->chunk_active_up_z0[ch]; u1 += c->chunk_active_up_z1[ch];
                d0 += c->chunk_active_dn_z0[ch]; d1 += c->chunk_active_dn_z1[ch];
            }
            double fu0 = F->p7_inter_z0 ? ((double)u0 / (double)F->p7_inter_z0) : 0.0;
            double fu1 = F->p7_inter_z1 ? ((double)u1 / (double)F->p7_inter_z1) : 0.0;
            double fd0 = F->p7_inter_z0 ? ((double)d0 / (double)F->p7_inter_z0) : 0.0;
            double fd1 = F->p7_inter_z1 ? ((double)d1 / (double)F->p7_inter_z1) : 0.0;
            fstats->act_up += (uint64_t)(u0 + u1);
            fstats->act_dn += (uint64_t)(d0 + d1);
            fstats->tot_inter += (uint64_t)F->inter_dim;
            fstats->eff_dram_bytes += (double)F->p7_wgate_bytes
                + fu0 * (double)F->p7_wup_z0_bytes + fu1 * (double)F->p7_wup_z1_bytes
                + fd0 * (double)F->p7_wdown_z0_bytes + fd1 * (double)F->p7_wdown_z1_bytes
                + (double)F->wdown_sink_bytes;
        }
        return;
    }

    /* NF3_GU_A0 OR Mode 1 NF4 (DENSE0 / A0_FUSED / A0 / A1) */
    const int is_nf3_gu = (lmode == NR_LMODE_NF3_GU_A0 && F->has_nf3_gu && F->nf3_wgate && F->nf3_wup);
    float tau1 = 0.0f, tau2 = 0.0f;
    if (is_nf3_gu || lmode == NR_LMODE_A0_FUSED || lmode == NR_LMODE_A0) {
        tau2 = F->tau2_a0;
    } else if (lmode == NR_LMODE_A1 && F->m1_wgate && F->m1_wup) {
        tau1 = F->tau1_a1;
        tau2 = F->tau2_a1;
    }
    c->cur_tau1 = tau1;
    c->cur_tau2 = tau2;

    const float *want_mu = (F->mu_h1 && F->bmf_gate && F->bmf_up) ? F->mu_h1 : NULL;
    if (*prepared_mu_h1_io != want_mu) {
        c->mf_h = nr_p4b_prep(c->h1_norm, want_mu, c->h1_dx, m->hidden);
        nr_wht_forward(c->mf_h ? c->h1_dx : c->h1_norm, c->h1_rot, m->b_hid, m->rot_mode, h_s1);
        nr_prep1_compute(c->h1_rot, &c->prep_h, m->b_hid);
        *prepared_mu_h1_io = want_mu;
    }
    c->cur_n_chunks = nr_det_chunks_for_units(F->inter_dim / 4u);
    nr_compute_chunks_mult4(F->inter_dim, c->cur_n_chunks, c->cur_ch_start, c->cur_ch_len);

    int ran_fused = 0;
    if (is_nf3_gu) {
        c->eff_thr_s = 0.0f;
        nr_pool_run(nr_task_pc_nf3_gu_dense, c);
    } else if (tau1 > 0.0f) {
        nr_pool_run(nr_task_pc_m1_gate_silu, c);
        float sq_s = 0.0f, mx_s = 0.0f;
        for (uint32_t ch = 0u; ch < c->cur_n_chunks; ++ch) {
            sq_s += c->chunk_sum_sq_s[ch];
            if (c->chunk_max_abs_s[ch] > mx_s) mx_s = c->chunk_max_abs_s[ch];
        }
        float rms_s = sqrtf(sq_s / (float)F->inter_dim);
        c->eff_thr_s = (rms_s > 1e-30f && (mx_s / rms_s) >= 4.0f) ? (tau1 * rms_s) : 0.0f;
        nr_pool_run(nr_task_pc_m1_up_sparse_swiglu, c);
    } else {
        c->eff_thr_s = 0.0f;
        int want_fused = (lmode == NR_LMODE_A0_FUSED || lmode == NR_LMODE_DENSE0 || !F->m1_wgate || !F->m1_wup);
        if (want_fused && F->m1_wgate_up_fused) {
            nr_pool_run(nr_task_pc_m1_gu_fused, c);
            ran_fused = 1;
        } else {
            nr_pool_run(nr_task_pc_m1_gu_dense, c);
        }
    }
    double t1 = st_tm ? nr_now_us() : 0.0;
    if (st_tm) st_tm->ffn_gu_us += (t1 - t0);

    c->eff_thr_a = 0.0f;
    if (tau2 > 0.0f) {
        float sq_a = 0.0f, mx_a = 0.0f;
        for (uint32_t ch = 0u; ch < c->cur_n_chunks; ++ch) {
            sq_a += c->chunk_sum_sq_a[ch];
            if (c->chunk_max_abs_a[ch] > mx_a) mx_a = c->chunk_max_abs_a[ch];
        }
        float rms_a = sqrtf(sq_a / (float)F->inter_dim);
        if (rms_a > 1e-30f && (mx_a / rms_a) >= 5.5f) {
            c->eff_thr_a = tau2 * rms_a * F->wdown_med_col_norm;
        }
    }
    nr_pool_run(nr_task_pc_m1_wdown, c);
    nr_reduce_wdown_chunks(c->y_chunks, c->y_sink_chunks, c->cur_n_chunks,
                           m->hidden, m->b_hid, F->n_wdown_sinks, F->wdown_sink_idx,
                           c->y_rot_tmp, c->rot_tmp, c->y_ffn, wd_rmode, m->s1_hid_xor);
    if (st_tm) st_tm->wdown_us += (nr_now_us() - t1);

    if (want_stats && fstats) {
        uint32_t act_up = 0u, act_dn = 0u;
        for (uint32_t ch = 0u; ch < c->cur_n_chunks; ++ch) {
            act_up += c->chunk_active_up[ch];
            act_dn += c->chunk_active_dn[ch];
        }
        double f_up = (double)act_up / (double)F->inter_dim;
        double f_dn = (double)act_dn / (double)F->inter_dim;
        fstats->act_up += (uint64_t)act_up;
        fstats->act_dn += (uint64_t)act_dn;
        fstats->tot_inter += (uint64_t)F->inter_dim;
        if (is_nf3_gu) {
            fstats->eff_dram_bytes += (double)F->nf3_wgate_bytes + (double)F->nf3_wup_bytes
                                    + f_dn * (double)F->m1_wdown_main_bytes + (double)F->wdown_sink_bytes;
        } else if (ran_fused) {
            fstats->eff_dram_bytes += (double)F->m1_wgate_up_fused_bytes
                                    + f_dn * (double)F->m1_wdown_main_bytes + (double)F->wdown_sink_bytes;
        } else {
            fstats->eff_dram_bytes += (double)F->m1_wgate_bytes + f_up * (double)F->m1_wup_bytes
                                    + f_dn * (double)F->m1_wdown_main_bytes + (double)F->wdown_sink_bytes;
        }
    }
}

static void nr_run_token_body(
    NrRuntimeCtx *c, uint32_t token_id, int pos, NrStatsAccum *stats, NrStageTimer *st_tm
) {
    const NrModel *m = c->m;
    double bt0 = st_tm ? nr_now_us() : 0.0;
    nr_embed_lookup_bf16(m->embed_bf16, token_id, c->x_cur, m->hidden);

    c->cur_pos   = pos;
    c->cur_cos_d = m->cos_table + (size_t)pos * (size_t)m->head_dim;
    c->cur_sin_d = m->sin_table + (size_t)pos * (size_t)m->head_dim;
    const size_t layer_kv_stride = (size_t)m->n_kvh * (size_t)m->max_seq * (size_t)m->head_dim;
    const uint32_t *q_s1 = (m->rot_mode == NR_ROT_HH1_WD1) ? m->s1_hid_xor : NULL;
    const uint32_t *o_s1 = m->s1_q_xor;
    double tok_eff_dram_bytes = 0.0, tok_moe_active_exp = 0.0;

    for (uint32_t l = 0u; l < m->n_layers; ++l) {
        c->cur_layer = l;
        nr_rms_norm(c->x_cur, m->in_norm_f32 + (size_t)l * (size_t)m->hidden, c->x_norm1, m->hidden, m->rms_norm_eps);
        double bt1 = st_tm ? nr_now_us() : 0.0;
        if (st_tm) st_tm->other_body_us += (bt1 - bt0);

        if (m->engine_kind != NR_ENG_PC) {
            nr_pool_run(nr_task_base_qkv, c);
        } else {
            const NrPcLayerPtrs *L = &m->pc_layers[l];
            c->mf_q = nr_p4b_prep(c->x_norm1, L->mu_x1, c->x_dx, m->hidden);
            nr_wht_forward(c->mf_q ? c->x_dx : c->x_norm1, c->x_rot, m->b_hid, m->rot_mode, q_s1);
            nr_prep1_compute(c->x_rot, &c->prep_q, m->b_hid);
            if (stats) { stats->prep_q_blks += m->b_hid; stats->prep_q_2l += c->prep_q.n_2l; }
            nr_pool_run(nr_task_pc_qkv, c);
        }
        double bt2 = st_tm ? nr_now_us() : 0.0;
        if (st_tm) st_tm->qkv_us += (bt2 - bt1);

        const float *kn_l = m->k_norm_f32 ? (m->k_norm_f32 + (size_t)l * (size_t)m->head_dim) : NULL;
        nr_k_rope_and_kv_store(
            c->k_buf, c->v_buf, kn_l, m->rms_norm_eps, c->cur_cos_d, c->cur_sin_d,
            m->k_cache + (size_t)l * layer_kv_stride, m->v_cache + (size_t)l * layer_kv_stride,
            m->n_kvh, m->head_dim, m->max_seq, pos
        );
        if (nr_rt_get_num_threads() > 1u && m->n_heads >= 2u && pos >= 7) {
            nr_pool_run(nr_task_gqa_heads, c);
        } else {
            nr_task_gqa_heads(0, 1, c);
        }
        double bt3 = st_tm ? nr_now_us() : 0.0;
        if (st_tm) st_tm->attn_us += (bt3 - bt2);

        if (m->engine_kind != NR_ENG_PC) {
            nr_pool_run(nr_task_base_wo, c);
        } else {
            const NrPcLayerPtrs *L = &m->pc_layers[l];
            c->mf_o = nr_p4b_prep(c->o_in, L->mu_o, c->o_dx, m->q_dim);
            nr_wht_forward(c->mf_o ? c->o_dx : c->o_in, c->o_rot, m->b_q, m->rot_mode, o_s1);
            nr_prep1_compute(c->o_rot, &c->prep_o, m->b_q);
            if (stats) { stats->prep_o_blks += m->b_q; stats->prep_o_2l += c->prep_o.n_2l; }
            nr_pool_run(nr_task_pc_wo, c);
        }
        double bt4 = st_tm ? nr_now_us() : 0.0;
        if (st_tm) st_tm->wo_us += (bt4 - bt3);

        for (uint32_t i = 0u; i < m->hidden; i += 8u) {
            _mm256_storeu_ps(c->h1 + i, _mm256_add_ps(_mm256_loadu_ps(c->x_cur + i), _mm256_loadu_ps(c->y_attn + i)));
        }
        nr_rms_norm(c->h1, m->post_norm_f32 + (size_t)l * (size_t)m->hidden, c->h1_norm, m->hidden, m->rms_norm_eps);
        double bt5 = st_tm ? nr_now_us() : 0.0;
        if (st_tm) st_tm->other_body_us += (bt5 - bt4);

        const float *ffn_out_ptr = c->y_ffn;
        if (m->engine_kind != NR_ENG_PC) {
            const NrBaseLayerPtrs *L = &m->base_layers[l];
            if (L->layer_type == NR_LAYER_MOE) {
                nr_run_moe_router_decode(c, L->router_bf16, L->n_ffn_experts, m->n_experts_per_tok, m->moe_norm_topk_prob);
                double leff = (double)L->attn_payload_bytes + (double)L->router_payload_bytes;
                for (uint32_t k = 0u; k < m->n_experts_per_tok; ++k) {
                    const NrBaseFfnPtrs *F = &m->base_ffns[L->ffn_desc_start + c->router_sel_ids[k]];
                    c->cur_base_ffn = F;
                    nr_pool_run(nr_task_base_ffn_gu, c);
                    nr_pool_run(nr_task_base_ffn_wdown, c);
                    if (k == 0u) avx2_scale_vec_f32(c->y_ffn_total, c->y_ffn, c->router_sel_weights[k], m->hidden);
                    else         avx2_fmadd_scaled_f32(c->y_ffn_total, c->y_ffn, c->router_sel_weights[k], m->hidden);
                    leff += (double)F->ffn_payload_bytes;
                }
                if (L->shared_ffn_desc_idx != NR_NO_FFN_DESC) {
                    const NrBaseFfnPtrs *Fs = &m->base_ffns[L->shared_ffn_desc_idx];
                    c->cur_base_ffn = Fs;
                    nr_pool_run(nr_task_base_ffn_gu, c);
                    nr_pool_run(nr_task_base_ffn_wdown, c);
                    avx2_add_vec_f32(c->y_ffn_total, c->y_ffn, m->hidden);
                    leff += (double)Fs->ffn_payload_bytes;
                }
                ffn_out_ptr = c->y_ffn_total;
                if (stats) { tok_eff_dram_bytes += leff; tok_moe_active_exp += (double)m->n_experts_per_tok; }
            } else {
                const NrBaseFfnPtrs *F = &m->base_ffns[L->ffn_desc_start];
                c->cur_base_ffn = F;
                nr_pool_run(nr_task_base_ffn_gu, c);
                nr_pool_run(nr_task_base_ffn_wdown, c);
                ffn_out_ptr = c->y_ffn;
                if (stats) tok_eff_dram_bytes += (double)L->attn_payload_bytes + (double)F->ffn_payload_bytes;
            }
        } else {
            const NrPcLayerPtrs *L = &m->pc_layers[l];
            uint32_t lmode = m->pc_lmode[l];
            const float *prep_mu = (const float *)(uintptr_t)1u;
            NrFfnExecStats fstats;
            memset(&fstats, 0, sizeof(fstats));
            if (L->layer_type == NR_LAYER_MOE) {
                nr_run_moe_router_decode(c, L->router_bf16, L->n_ffn_experts, m->n_experts_per_tok, m->moe_norm_topk_prob);
                for (uint32_t k = 0u; k < m->n_experts_per_tok; ++k) {
                    const NrPcFfnPtrs *F = &m->pc_ffns[L->ffn_desc_start + c->router_sel_ids[k]];
                    nr_run_single_pc_ffn(c, F, lmode, &prep_mu, stats != NULL, &fstats, st_tm);
                    if (k == 0u) avx2_scale_vec_f32(c->y_ffn_total, c->y_ffn, c->router_sel_weights[k], m->hidden);
                    else         avx2_fmadd_scaled_f32(c->y_ffn_total, c->y_ffn, c->router_sel_weights[k], m->hidden);
                }
                if (L->shared_ffn_desc_idx != NR_NO_FFN_DESC) {
                    const NrPcFfnPtrs *Fs = &m->pc_ffns[L->shared_ffn_desc_idx];
                    nr_run_single_pc_ffn(c, Fs, lmode, &prep_mu, stats != NULL, &fstats, st_tm);
                    avx2_add_vec_f32(c->y_ffn_total, c->y_ffn, m->hidden);
                }
                ffn_out_ptr = c->y_ffn_total;
                if (stats) {
                    stats->prep_h_blks += m->b_hid;
                    stats->prep_h_2l   += c->prep_h.n_2l;
                    double ti = fstats.tot_inter ? (double)fstats.tot_inter : 1.0;
                    stats->layer_up_skip_sum[l] += 100.0 * (1.0 - (double)fstats.act_up / ti);
                    stats->layer_dn_skip_sum[l] += 100.0 * (1.0 - (double)fstats.act_dn / ti);
                    tok_eff_dram_bytes += (double)L->attn_payload_bytes + (double)L->router_payload_bytes + fstats.eff_dram_bytes;
                    tok_moe_active_exp += (double)m->n_experts_per_tok;
                }
            } else {
                const NrPcFfnPtrs *F = &m->pc_ffns[L->ffn_desc_start];
                nr_run_single_pc_ffn(c, F, lmode, &prep_mu, stats != NULL, &fstats, st_tm);
                ffn_out_ptr = c->y_ffn;
                if (stats) {
                    stats->prep_h_blks += m->b_hid;
                    stats->prep_h_2l   += c->prep_h.n_2l;
                    double ti = fstats.tot_inter ? (double)fstats.tot_inter : 1.0;
                    stats->layer_up_skip_sum[l] += 100.0 * (1.0 - (double)fstats.act_up / ti);
                    stats->layer_dn_skip_sum[l] += 100.0 * (1.0 - (double)fstats.act_dn / ti);
                    tok_eff_dram_bytes += (double)L->attn_payload_bytes + fstats.eff_dram_bytes;
                }
            }
        }

        double bt6 = st_tm ? nr_now_us() : 0.0;
        for (uint32_t i = 0u; i < m->hidden; i += 8u) {
            _mm256_storeu_ps(c->x_cur + i, _mm256_add_ps(_mm256_loadu_ps(c->h1 + i), _mm256_loadu_ps(ffn_out_ptr + i)));
        }
        if (st_tm) bt0 = bt6;
    }

    if (m->lmhead_kind == NR_LMH_SKIP) {
        nr_rms_norm_unit(c->x_cur, m->final_norm_f32, c->x_final_norm, c->x_final_unit, m->hidden, m->rms_norm_eps);
    } else {
        nr_rms_norm(c->x_cur, m->final_norm_f32, c->x_final_norm, m->hidden, m->rms_norm_eps);
    }
    if (st_tm) st_tm->other_body_us += (nr_now_us() - bt0);
    if (stats) {
        stats->n_tokens += 1ULL;
        stats->body_eff_dram_bytes_sum += tok_eff_dram_bytes;
        stats->moe_active_exp_sum += tok_moe_active_exp;
    }
}

static void nr_run_token_lmhead(NrRuntimeCtx *c, int fill_full_logits) {
    const NrModel *m = c->m;
    if (m->lmhead_kind == NR_LMH_NONE) return;
    if (m->lmhead_kind == NR_LMH_SKIP) {
        const uint32_t skip_k = m->lmhead_skip_k;
        nr_wht_forward(c->x_final_unit, c->lmh_rot, m->b_hid, NR_ROT_BLK128, NULL);
        nr_build_lmhead_1bit_lut_u8(c->lmh_rot, c->lmh_lut_u8, c->lmh_xq_tmp, m->hidden);
        nr_pool_run(nr_task_lmh_skip_stage1, c);

        int found = 0;
        float hi = -1e30f, lo = 1e30f;
        for (uint32_t ch = 0u; ch < c->lmh_n_chunks; ++ch) {
            if (!c->lmh_chunk_has_rows[ch]) continue;
            if (!found) { hi = c->lmh_chunk_max[ch]; lo = c->lmh_chunk_min[ch]; found = 1; }
            else {
                if (c->lmh_chunk_max[ch] > hi) hi = c->lmh_chunk_max[ch];
                if (c->lmh_chunk_min[ch] < lo) lo = c->lmh_chunk_min[ch];
            }
        }
        float span = hi - lo;
        float scale_bin = (span > 1e-30f) ? (1023.0f / span) : 0.0f;
        if (!found || !(hi > lo) || !isfinite(span) || !isfinite(scale_bin) || !(scale_bin > 0.0f)) {
            for (uint32_t i = 0u; i < skip_k; ++i) c->lmh_cand_ids[i] = i;
        } else {
            c->lmh_hist_lo = lo;
            c->lmh_hist_scale = scale_bin;
            nr_pool_run(nr_task_lmh_skip_hist, c);
            uint32_t cum = 0u, b_cut_tot = 0u;
            int b_cut = 0;
            for (int b = 1023; b >= 0; --b) {
                uint32_t s = 0u;
                for (uint32_t ch = 0u; ch < c->lmh_n_chunks; ++ch) s += c->lmh_hist[(size_t)ch * 1024u + (size_t)b];
                cum += s;
                if (cum >= skip_k) { b_cut = b; b_cut_tot = s; break; }
            }
            uint32_t n_strict = cum - b_cut_tot;
            uint32_t n_bnd = b_cut_tot;
            uint32_t need_bnd = skip_k - n_strict;
            c->lmh_b_cut = b_cut;
            uint32_t s_off = 0u, b_off = 0u;
            for (uint32_t ch = 0u; ch < c->lmh_n_chunks; ++ch) {
                c->lmh_strict_off[ch] = s_off;
                c->lmh_bnd_off[ch]    = b_off;
                uint32_t cs = 0u;
                for (int b = b_cut + 1; b < 1024; ++b) cs += c->lmh_hist[(size_t)ch * 1024u + (size_t)b];
                s_off += cs;
                b_off += c->lmh_hist[(size_t)ch * 1024u + (size_t)b_cut];
            }
            nr_pool_run(nr_task_lmh_skip_gather, c);
            if (need_bnd > 0u) {
                if (need_bnd >= n_bnd) {
                    memcpy(c->lmh_cand_ids + n_strict, c->lmh_bnd_ids, (size_t)need_bnd * sizeof(uint32_t));
                } else {
                    uint32_t *bnd = c->lmh_bnd_ids, heap_n = n_bnd;
                    for (uint32_t i = heap_n / 2u; i > 0u; --i) nr_lmh_sift_down(bnd, heap_n, i - 1u, c->lmh_coarse_scores);
                    for (uint32_t k = 0u; k < need_bnd; ++k) {
                        c->lmh_cand_ids[n_strict + k] = bnd[0];
                        heap_n -= 1u;
                        if (heap_n > 0u) { bnd[0] = bnd[heap_n]; nr_lmh_sift_down(bnd, heap_n, 0u, c->lmh_coarse_scores); }
                    }
                }
            }
        }
        nr_pool_run(nr_task_lmh_skip_stage2, c);
        int has_best = 0;
        float best_v = -1e30f;
        uint32_t best_id = 0u;
        for (uint32_t ch = 0u; ch < c->lmh_n_chunks; ++ch) {
            if (!c->lmh_s2_has_cand[ch]) continue;
            float v = c->lmh_s2_best_val[ch];
            uint32_t id = c->lmh_s2_best_id[ch];
            if (!has_best || v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; has_best = 1; }
        }
        c->lmh_best_tok = best_id;
        if (fill_full_logits) {
            for (uint32_t i = 0u; i < m->vocab; ++i) c->logits_buf[i] = -1e9f;
            for (uint32_t k = 0u; k < skip_k; ++k) c->logits_buf[c->lmh_cand_ids[k]] = c->lmh_cand_scores[k];
        }
        return;
    }
    if (m->lmhead_kind == NR_LMH_INT8 || m->lmhead_kind == NR_LMH_NF4) {
        nr_wht_forward(c->x_final_norm, c->lmh_rot, m->b_hid, NR_ROT_BLK128, NULL);
        nr_prep1_compute(c->lmh_rot, &c->prep_lmh, m->b_hid);
    }
    nr_pool_run(nr_task_lmhead_dense, c);
}

/* ============================================================================
 * 10. Full-Model Multi-Token Prefill Engine (Hybrid K=8/K=4, Dense + MoE,
 *     Zero-Duplicate fused_nta GEMM, hh1_wd1 + blk128, 1C == 2C == 4C == 8C == 0.0)
 * ============================================================================ */
typedef struct {
    const float *x;
    const float *norm_w;
    const float *mu;
    const uint32_t *s1_xor;
    float *x_norm;
    float *x_eff;
    float *x_rot;
    uint8_t *mf_flags;
    NrGemmPanelK8 *panels;
    uint32_t B;
    uint32_t dim;
    uint32_t n_blks;
    uint32_t rot_mode;
    float eps;
    int do_norm;
} NrPrefillPrepCtx;

static void nr_task_prefill_prep(int tid, int nt, void *vctx) {
    const NrPrefillPrepCtx *c = (const NrPrefillPrepCtx *)vctx;
    uint32_t n_panels = (c->B + 7u) / 8u;
    uint32_t p0 = 0u, np = 0u;
    nr_partition_u32(tid, nt, n_panels, &p0, &np);
    for (uint32_t p = p0; p < p0 + np; ++p) {
        uint32_t t0 = p * 8u;
        uint32_t kc = (c->B - t0 < 8u) ? (c->B - t0) : 8u;
        for (uint32_t k = 0u; k < kc; ++k) {
            uint32_t t = t0 + k;
            const float *src = c->x + (size_t)t * (size_t)c->dim;
            float *xn = c->x_norm + (size_t)t * (size_t)c->dim;
            float *xe = c->x_eff  + (size_t)t * (size_t)c->dim;
            float *xr = c->x_rot  + (size_t)t * (size_t)c->dim;
            if (c->do_norm) nr_rms_norm(src, c->norm_w, xn, c->dim, c->eps);
            else            memcpy(xn, src, (size_t)c->dim * sizeof(float));
            int mf = nr_p4b_prep(xn, c->mu, xe, c->dim);
            c->mf_flags[t] = (uint8_t)mf;
            if (!mf) memcpy(xe, xn, (size_t)c->dim * sizeof(float));
            nr_wht_forward(xe, xr, c->n_blks, c->rot_mode, c->s1_xor);
        }
        nr_panel8_compute(c->x_rot + (size_t)t0 * (size_t)c->dim, c->dim, kc, c->n_blks, &c->panels[p]);
    }
}

typedef struct {
    float *q, *k, *v;
    const float *bmf_q, *bmf_k, *bmf_v;
    const uint8_t *mf_flags;
    const float *q_norm, *k_norm;
    const float *cos_tbl, *sin_tbl;
    uint32_t B, n_heads, n_kvh, head_dim;
    float eps;
} NrPrefillRopeCtx;

static void nr_task_prefill_bmf_qknorm_rope(int tid, int nt, void *vctx) {
    const NrPrefillRopeCtx *c = (const NrPrefillRopeCtx *)vctx;
    uint32_t t0 = 0u, nb = 0u;
    nr_partition_u32(tid, nt, c->B, &t0, &nb);
    uint32_t hd = c->head_dim, half = hd / 2u;
    uint32_t q_dim = c->n_heads * hd, kv_dim = c->n_kvh * hd;
    for (uint32_t t = t0; t < t0 + nb; ++t) {
        float *qt = c->q + (size_t)t * q_dim;
        float *kt = c->k + (size_t)t * kv_dim;
        float *vt = c->v + (size_t)t * kv_dim;
        if (c->mf_flags && c->mf_flags[t]) {
            if (c->bmf_q) avx2_add_vec_f32(qt, c->bmf_q, q_dim);
            if (c->bmf_k) avx2_add_vec_f32(kt, c->bmf_k, kv_dim);
            if (c->bmf_v) avx2_add_vec_f32(vt, c->bmf_v, kv_dim);
        }
        const float *cp = c->cos_tbl + (size_t)t * hd;
        const float *sp = c->sin_tbl + (size_t)t * hd;
        for (uint32_t h = 0u; h < c->n_heads; ++h) {
            float *vh = qt + (size_t)h * hd;
            if (c->q_norm) nr_rms_norm(vh, c->q_norm, vh, hd, c->eps);
            for (uint32_t i = 0u; i < half; ++i) {
                float a = vh[i], b = vh[half + i];
                vh[i]        = a * cp[i] - b * sp[i];
                vh[half + i] = b * cp[i] + a * sp[i];
            }
        }
        for (uint32_t h = 0u; h < c->n_kvh; ++h) {
            float *vh = kt + (size_t)h * hd;
            if (c->k_norm) nr_rms_norm(vh, c->k_norm, vh, hd, c->eps);
            for (uint32_t i = 0u; i < half; ++i) {
                float a = vh[i], b = vh[half + i];
                vh[i]        = a * cp[i] - b * sp[i];
                vh[half + i] = b * cp[i] + a * sp[i];
            }
        }
    }
}

typedef struct {
    const float *q, *k, *v;
    float *o;
    uint32_t B, n_heads, n_kvh, head_dim;
    float inv_sqrt_d;
    float *scores_tls; /* [NR_MAX_THREADS][B] */
} NrPrefillGqaCtx;

static void nr_task_prefill_gqa_causal(int tid, int nt, void *vctx) {
    const NrPrefillGqaCtx *c = (const NrPrefillGqaCtx *)vctx;
    const uint32_t total = c->B * c->n_heads;
    const uint32_t hd = c->head_dim, q_dim = c->n_heads * hd, kv_dim = c->n_kvh * hd;
    const uint32_t gqa_g = c->n_heads / c->n_kvh;
    float *scores = c->scores_tls + (size_t)tid * (size_t)c->B;

    /* Strided (cyclic) distribution balances causal triangle work 1.0x across all threads
       while remaining 100% bit-exact invariant to thread count (1C == 2C == 8C == 12C == 0.0). */
    for (uint32_t idx = (uint32_t)tid; idx < total; idx += (uint32_t)nt) {
        const uint32_t t = idx / c->n_heads;
        const uint32_t h = idx % c->n_heads;
        const uint32_t kvh = h / gqa_g;
        const uint32_t seq = t + 1u;
        const float *qv = c->q + (size_t)t * q_dim + (size_t)h * hd;
        const float *k_base = c->k + (size_t)kvh * hd;
        const float *v_base = c->v + (size_t)kvh * hd;

        /* 1. 4-key unrolled Q . K^T scores (reuses qv loads across 4 keys) */
        float mx = -1e30f;
        uint32_t si = 0u;
        for (; si + 4u <= seq; si += 4u) {
            const float *k0 = k_base + (size_t)(si + 0u) * kv_dim;
            const float *k1 = k_base + (size_t)(si + 1u) * kv_dim;
            const float *k2 = k_base + (size_t)(si + 2u) * kv_dim;
            const float *k3 = k_base + (size_t)(si + 3u) * kv_dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            uint32_t d = 0u;
            for (; d + 8u <= hd; d += 8u) {
                __m256 q = _mm256_loadu_ps(qv + d);
                a0 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k0 + d), a0);
                a1 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k1 + d), a1);
                a2 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k2 + d), a2);
                a3 = _mm256_fmadd_ps(q, _mm256_loadu_ps(k3 + d), a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; d < hd; ++d) {
                float qd = qv[d];
                s0 += qd * k0[d]; s1 += qd * k1[d]; s2 += qd * k2[d]; s3 += qd * k3[d];
            }
            s0 *= c->inv_sqrt_d; s1 *= c->inv_sqrt_d; s2 *= c->inv_sqrt_d; s3 *= c->inv_sqrt_d;
            scores[si + 0u] = s0; scores[si + 1u] = s1; scores[si + 2u] = s2; scores[si + 3u] = s3;
            if (s0 > mx) mx = s0;
            if (s1 > mx) mx = s1;
            if (s2 > mx) mx = s2;
            if (s3 > mx) mx = s3;
        }
        for (; si < seq; ++si) {
            const float *kv = k_base + (size_t)si * kv_dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            uint32_t d = 0u;
            for (; d + 16u <= hd; d += 16u) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d),      _mm256_loadu_ps(kv + d),      a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8u), _mm256_loadu_ps(kv + d + 8u), a1);
            }
            for (; d + 8u <= hd; d += 8u) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_loadu_ps(kv + d), a0);
            }
            float dot = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; d < hd; ++d) dot += qv[d] * kv[d];
            float sc = dot * c->inv_sqrt_d;
            scores[si] = sc;
            if (sc > mx) mx = sc;
        }

        /* 2. 8-wide AVX2 polynomial softmax (exact same avx2_fast_exp_ps as decode) */
        const __m256 vmx = _mm256_set1_ps(mx);
        __m256 vsum = _mm256_setzero_ps();
        uint32_t i = 0u;
        for (; i + 8u <= seq; i += 8u) {
            __m256 e = avx2_fast_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(scores + i), vmx));
            _mm256_storeu_ps(scores + i, e);
            vsum = _mm256_add_ps(vsum, e);
        }
        float sum_e = hsum256_ps(vsum);
        for (; i < seq; ++i) {
            float e = expf(scores[i] - mx);
            scores[i] = e;
            sum_e += e;
        }
        const float inv_s = 1.0f / sum_e;
        const __m256 vinv = _mm256_set1_ps(inv_s);
        i = 0u;
        for (; i + 8u <= seq; i += 8u) {
            _mm256_storeu_ps(scores + i, _mm256_mul_ps(_mm256_loadu_ps(scores + i), vinv));
        }
        for (; i < seq; ++i) scores[i] *= inv_s;

        /* 3. Register-tiled weighted V sum (64 floats = 8 YMM held in registers across all keys) */
        float *ov = c->o + (size_t)t * q_dim + (size_t)h * hd;
        uint32_t d0 = 0u;
        for (; d0 + 64u <= hd; d0 += 64u) {
            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
            __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
            __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
            __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
            for (uint32_t s = 0u; s < seq; ++s) {
                __m256 w = _mm256_set1_ps(scores[s]);
                const float *vv = v_base + (size_t)s * kv_dim + d0;
                o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv +  0u), o0);
                o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv +  8u), o1);
                o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + 16u), o2);
                o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + 24u), o3);
                o4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + 32u), o4);
                o5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + 40u), o5);
                o6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + 48u), o6);
                o7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + 56u), o7);
            }
            _mm256_storeu_ps(ov + d0 +  0u, o0); _mm256_storeu_ps(ov + d0 +  8u, o1);
            _mm256_storeu_ps(ov + d0 + 16u, o2); _mm256_storeu_ps(ov + d0 + 24u, o3);
            _mm256_storeu_ps(ov + d0 + 32u, o4); _mm256_storeu_ps(ov + d0 + 40u, o5);
            _mm256_storeu_ps(ov + d0 + 48u, o6); _mm256_storeu_ps(ov + d0 + 56u, o7);
        }
        if (d0 < hd) {
            memset(ov + d0, 0, (size_t)(hd - d0) * sizeof(float));
            for (uint32_t s = 0u; s < seq; ++s) {
                float ws = scores[s];
                __m256 w = _mm256_set1_ps(ws);
                const float *vv = v_base + (size_t)s * kv_dim;
                uint32_t d = d0;
                for (; d + 8u <= hd; d += 8u) {
                    _mm256_storeu_ps(ov + d, _mm256_fmadd_ps(w, _mm256_loadu_ps(vv + d), _mm256_loadu_ps(ov + d)));
                }
                for (; d < hd; ++d) ov[d] += ws * vv[d];
            }
        }
    }
}

typedef struct {
    float *gate;
    float *up;
    float *swiglu;
    float *a_panels;
    const float *bmf_gate;
    const float *bmf_up;
    const uint8_t *mf_flags;
    uint32_t B, inter;
} NrPrefillSwigluCtx;

static void nr_task_prefill_swiglu_pack4(int tid, int nt, void *vctx) {
    const NrPrefillSwigluCtx *c = (const NrPrefillSwigluCtx *)vctx;
    uint32_t n_panels = (c->B + 3u) / 4u;
    uint32_t p0 = 0u, np = 0u;
    nr_partition_u32(tid, nt, n_panels, &p0, &np);
    for (uint32_t p = p0; p < p0 + np; ++p) {
        uint32_t t0 = p * 4u;
        uint32_t kc = (c->B - t0 < 4u) ? (c->B - t0) : 4u;
        for (uint32_t k = 0u; k < kc; ++k) {
            uint32_t t = t0 + k;
            float *g = c->gate + (size_t)t * c->inter;
            float *u = c->up   + (size_t)t * c->inter;
            float *o = c->swiglu + (size_t)t * c->inter;
            if (c->mf_flags && c->mf_flags[t]) {
                if (c->bmf_gate) avx2_add_vec_f32(g, c->bmf_gate, c->inter);
                if (c->bmf_up)   avx2_add_vec_f32(u, c->bmf_up, c->inter);
            }
            avx2_swiglu_chunk(g, u, o, c->inter);
        }
        nr_pack_a_panel_k4(c->swiglu + (size_t)t0 * c->inter, c->inter, kc,
                           c->a_panels + (size_t)p * (size_t)c->inter * 4u);
    }
}

typedef struct {
    float *y;
    const float *y_sink;
    const uint32_t *sink_idx;
    const uint32_t *s1_xor;
    float *tmp_tls; /* [NR_MAX_THREADS][hidden] */
    uint32_t B, hidden, b_hid, n_sinks, wd_rot_mode;
} NrPrefillWdownPostCtx;

static void nr_task_prefill_wdown_post(int tid, int nt, void *vctx) {
    const NrPrefillWdownPostCtx *c = (const NrPrefillWdownPostCtx *)vctx;
    uint32_t t0 = 0u, nb = 0u;
    nr_partition_u32(tid, nt, c->B, &t0, &nb);
    float *tmp = c->tmp_tls + (size_t)tid * (size_t)c->hidden;
    for (uint32_t t = t0; t < t0 + nb; ++t) {
        float *yt = c->y + (size_t)t * (size_t)c->hidden;
        nr_wht_inverse(yt, yt, tmp, c->b_hid, c->wd_rot_mode, c->s1_xor);
        for (uint32_t s = 0u; s < c->n_sinks; ++s) {
            yt[c->sink_idx[s]] = c->y_sink[(size_t)t * (size_t)c->n_sinks + s];
        }
    }
}

typedef struct {
    float *x_cur;
    float *x_norm;
    float *x_eff;
    float *x_rot;
    float *q_buf;
    float *k_buf;
    float *v_buf;
    float *o_in;
    float *y_tmp;
    float *h1_buf;
    float *h1_norm;
    float *gate_b;
    float *up_b;
    float *swig_b;
    float *a_pan;
    float *wd_ych;     /* max_chunks * PB * H */
    float *wd_sch;     /* max_chunks * PB * NR_MAX_SINK_ROWS */
    float *y_sink;     /* B * NR_MAX_SINK_ROWS */
    float *scores_tls; /* NR_MAX_THREADS * B */
    float *rot_tls;    /* NR_MAX_THREADS * H */
    uint8_t *mf_flags;
    NrGemmPanelK8 *panels_h;
    NrGemmPanelK8 *panels_q;
    uint32_t n_panels8;
    uint32_t max_chunks;
    /* MoE prefill buffers */
    float    *moe_in;
    float    *moe_out;
    float    *moe_slot_y; /* [top_k][B][H] */
    uint32_t *moe_sel_ids;
    float    *moe_sel_w;
    uint32_t *moe_tok_list;
    uint32_t *moe_slot_list;
} NrPrefillBufs;

static void nr_prefill_bufs_alloc(NrPrefillBufs *b, const NrModel *m, uint32_t B) {
    memset(b, 0, sizeof(*b));
    uint32_t H = m->hidden, q_dim = m->q_dim, kv_dim = m->kv_dim, inter = m->max_inter;
    uint32_t np8 = (B + 7u) / 8u;
    uint32_t np4 = (B + 3u) / 4u;
    uint32_t pb = (B < 64u) ? B : 64u;
    b->n_panels8 = np8;
    b->max_chunks = nr_det_chunks_for_units((inter >= 4u) ? (inter / 4u) : 1u);

    b->x_cur   = (float *)nr_aligned_calloc((size_t)B * H * sizeof(float), 64u);
    b->x_norm  = (float *)nr_aligned_calloc((size_t)B * (H > q_dim ? H : q_dim) * sizeof(float), 64u);
    b->x_eff   = (float *)nr_aligned_calloc((size_t)B * (H > q_dim ? H : q_dim) * sizeof(float), 64u);
    b->x_rot   = (float *)nr_aligned_calloc((size_t)B * (H > q_dim ? H : q_dim) * sizeof(float), 64u);
    b->q_buf   = (float *)nr_aligned_calloc((size_t)B * q_dim * sizeof(float), 64u);
    b->k_buf   = (float *)nr_aligned_calloc((size_t)B * kv_dim * sizeof(float), 64u);
    b->v_buf   = (float *)nr_aligned_calloc((size_t)B * kv_dim * sizeof(float), 64u);
    b->o_in    = (float *)nr_aligned_calloc((size_t)B * q_dim * sizeof(float), 64u);
    b->y_tmp   = (float *)nr_aligned_calloc((size_t)B * H * sizeof(float), 64u);
    b->h1_buf  = (float *)nr_aligned_calloc((size_t)B * H * sizeof(float), 64u);
    b->h1_norm = (float *)nr_aligned_calloc((size_t)B * H * sizeof(float), 64u);
    b->gate_b  = (float *)nr_aligned_calloc((size_t)B * inter * sizeof(float), 64u);
    b->up_b    = (float *)nr_aligned_calloc((size_t)B * inter * sizeof(float), 64u);
    b->swig_b  = (float *)nr_aligned_calloc((size_t)B * inter * sizeof(float), 64u);
    b->a_pan   = (float *)nr_aligned_calloc((size_t)np4 * inter * 4u * sizeof(float), 64u);
    b->wd_ych  = (float *)nr_aligned_calloc((size_t)b->max_chunks * (size_t)pb * H * sizeof(float), 64u);
    b->wd_sch  = (float *)nr_aligned_calloc((size_t)b->max_chunks * (size_t)pb * NR_MAX_SINK_ROWS * sizeof(float), 64u);
    b->y_sink  = (float *)nr_aligned_calloc((size_t)B * NR_MAX_SINK_ROWS * sizeof(float), 64u);
    b->scores_tls = (float *)nr_aligned_calloc((size_t)NR_MAX_THREADS * (size_t)B * sizeof(float), 64u);
    b->rot_tls    = (float *)nr_aligned_calloc((size_t)NR_MAX_THREADS * (size_t)H * sizeof(float), 64u);
    b->mf_flags   = (uint8_t *)nr_aligned_calloc((size_t)B + 64u, 64u);

    b->panels_h = (NrGemmPanelK8 *)calloc(np8, sizeof(NrGemmPanelK8));
    b->panels_q = (NrGemmPanelK8 *)calloc(np8, sizeof(NrGemmPanelK8));
    for (uint32_t p = 0u; p < np8; ++p) {
        nr_panel8_alloc(&b->panels_h[p], m->b_hid);
        nr_panel8_alloc(&b->panels_q[p], m->b_q);
    }
    if (m->n_experts > 0u) {
        uint32_t tk = m->n_experts_per_tok ? m->n_experts_per_tok : 1u;
        b->moe_in        = (float *)nr_aligned_calloc((size_t)B * H * sizeof(float), 64u);
        b->moe_out       = (float *)nr_aligned_calloc((size_t)B * H * sizeof(float), 64u);
        b->moe_slot_y    = (float *)nr_aligned_calloc((size_t)tk * (size_t)B * H * sizeof(float), 64u);
        b->moe_sel_ids   = (uint32_t *)nr_aligned_calloc((size_t)B * tk * sizeof(uint32_t), 64u);
        b->moe_sel_w     = (float *)nr_aligned_calloc((size_t)B * tk * sizeof(float), 64u);
        b->moe_tok_list  = (uint32_t *)nr_aligned_calloc((size_t)B * sizeof(uint32_t), 64u);
        b->moe_slot_list = (uint32_t *)nr_aligned_calloc((size_t)B * sizeof(uint32_t), 64u);
    }
}

static void nr_prefill_bufs_free(NrPrefillBufs *b) {
    for (uint32_t p = 0u; p < b->n_panels8; ++p) {
        nr_panel8_free(&b->panels_h[p]);
        nr_panel8_free(&b->panels_q[p]);
    }
    free(b->panels_q); free(b->panels_h);
    nr_aligned_free(b->moe_slot_list); nr_aligned_free(b->moe_tok_list);
    nr_aligned_free(b->moe_sel_w); nr_aligned_free(b->moe_sel_ids);
    nr_aligned_free(b->moe_slot_y); nr_aligned_free(b->moe_out); nr_aligned_free(b->moe_in);
    nr_aligned_free(b->mf_flags); nr_aligned_free(b->rot_tls); nr_aligned_free(b->scores_tls);
    nr_aligned_free(b->y_sink); nr_aligned_free(b->wd_sch); nr_aligned_free(b->wd_ych);
    nr_aligned_free(b->a_pan); nr_aligned_free(b->swig_b); nr_aligned_free(b->up_b); nr_aligned_free(b->gate_b);
    nr_aligned_free(b->h1_norm); nr_aligned_free(b->h1_buf); nr_aligned_free(b->y_tmp);
    nr_aligned_free(b->o_in); nr_aligned_free(b->v_buf); nr_aligned_free(b->k_buf); nr_aligned_free(b->q_buf);
    nr_aligned_free(b->x_rot); nr_aligned_free(b->x_eff); nr_aligned_free(b->x_norm); nr_aligned_free(b->x_cur);
    memset(b, 0, sizeof(*b));
}

static void nr_prefill_run_pc_ffn_batch(
    const NrModel *m, NrPrefillBufs *b, const NrPcFfnPtrs *F, uint32_t lmode,
    const float *h1_norm_in, float *y_ffn_out, uint32_t B_sub,
    double *t_prep_us, double *t_lin_us
) {
    if (B_sub == 0u) return;
    const uint32_t H = m->hidden, b_hid = m->b_hid, inter = F->inter_dim;
    const uint32_t np8 = (B_sub + 7u) / 8u;
    const uint32_t *h_s1 = (m->rot_mode == NR_ROT_HH1_WD1) ? m->s1_hid_xor : NULL;
    const uint32_t wd_rmode = m->rot_wdown ? m->rot_mode : NR_ROT_BLK128;
    const uint32_t *wd_s1 = (wd_rmode == NR_ROT_HH1_WD1) ? m->s1_hid_xor : NULL;

    double ts = nr_now_us();
    const float *want_mu = (F->mu_h1 && F->bmf_gate && F->bmf_up) ? F->mu_h1 : NULL;
    NrPrefillPrepCtx pp = {
        h1_norm_in, NULL, want_mu, h_s1, b->x_norm, b->x_eff, b->x_rot,
        b->mf_flags, b->panels_h, B_sub, H, b_hid, m->rot_mode, 0.0f, 0
    };
    nr_pool_run(nr_task_prefill_prep, &pp);
    *t_prep_us += (nr_now_us() - ts);

    /* Gate + Up GEMM (ZERO duplicate storage on fused_nta!) */
    ts = nr_now_us();
    if (lmode == NR_LMODE_NF3_GU_A0 && F->has_nf3_gu && F->nf3_wgate && F->nf3_wup) {
        NrExec4RowGemmCtx gg = { NR_DTYPE_NF3_4ROW, inter, H, b_hid, B_sub, np8, b->panels_h, b->x_eff, b->gate_b, (const uint8_t *)F->nf3_wgate, NULL, 0u, 0u, NULL, NULL };
        NrExec4RowGemmCtx gu = { NR_DTYPE_NF3_4ROW, inter, H, b_hid, B_sub, np8, b->panels_h, b->x_eff, b->up_b,   (const uint8_t *)F->nf3_wup,   NULL, 0u, 0u, NULL, NULL };
        nr_pool_run(nr_task_exec_4row_gemm, &gg);
        nr_pool_run(nr_task_exec_4row_gemm, &gu);
    } else if (F->m1_wgate_up_fused && (lmode == NR_LMODE_A0_FUSED || lmode == NR_LMODE_DENSE0 || !F->m1_wgate || !F->m1_wup)) {
        NrExecFusedGemmCtx gf = { inter, b_hid, np8, b->panels_h, (const uint8_t *)F->m1_wgate_up_fused, NULL, NULL, b->gate_b, b->up_b };
        nr_pool_run(nr_task_exec_fused_gemm, &gf);
    } else {
        NrExec4RowGemmCtx gg = { NR_DTYPE_NF4_4ROW, inter, H, b_hid, B_sub, np8, b->panels_h, b->x_eff, b->gate_b, (const uint8_t *)F->m1_wgate, NULL, 0u, 0u, NULL, NULL };
        NrExec1RowGemmCtx gu = { inter, b_hid, np8, b->panels_h, b->up_b, (const uint8_t *)F->m1_wup };
        nr_pool_run(nr_task_exec_4row_gemm, &gg);
        nr_pool_run(nr_task_exec_1row_gemm, &gu);
    }
    *t_lin_us += (nr_now_us() - ts);

    /* BMF + SwiGLU + a_panel K=4 pack */
    ts = nr_now_us();
    NrPrefillSwigluCtx sc = { b->gate_b, b->up_b, b->swig_b, b->a_pan, F->bmf_gate, F->bmf_up, b->mf_flags, B_sub, inter };
    nr_pool_run(nr_task_prefill_swiglu_pack4, &sc);
    *t_prep_us += (nr_now_us() - ts);

    /* W_down K=4 GEMM in super-batches of <= 64 tokens (L3-resident y_chunks, dynamic deterministic chunks!) */
    ts = nr_now_us();
    uint32_t n_chunks = nr_det_chunks_for_units(inter / 4u);
    uint32_t ch_s[NR_MAX_CHUNKS], ch_l[NR_MAX_CHUNKS];
    nr_compute_chunks_mult4(inter, n_chunks, ch_s, ch_l);

    for (uint32_t t0 = 0u; t0 < B_sub; t0 += 64u) {
        uint32_t sb = (B_sub - t0 < 64u) ? (B_sub - t0) : 64u;
        uint32_t p0 = t0 / 4u;
        uint32_t sp = (sb + 3u) / 4u;
        NrExecWDownGemmCtx gwd;
        memset(&gwd, 0, sizeof(gwd));
        gwd.pad_m = H; gwd.pad_n = inter; gwd.b_out = b_hid;
        gwd.batch = sb; gwd.n_panels = sp; gwd.n_chunks = n_chunks;
        memcpy(gwd.ch_start, ch_s, sizeof(uint32_t) * n_chunks);
        memcpy(gwd.ch_len,   ch_l, sizeof(uint32_t) * n_chunks);
        gwd.a_panels      = b->a_pan + (size_t)p0 * (size_t)inter * 4u;
        gwd.y_chunks      = b->wd_ych;
        gwd.y_sink_chunks = b->wd_sch;
        gwd.y_out         = y_ffn_out + (size_t)t0 * H;
        gwd.y_sink_out    = F->n_wdown_sinks ? (b->y_sink + (size_t)t0 * F->n_wdown_sinks) : NULL;
        gwd.w_data        = (const uint8_t *)F->m1_wdown;
        gwd.sink_rows_bf16= F->m1_wdown_sink_bf16;
        gwd.n_sink_rows   = F->n_wdown_sinks;
        nr_pool_run(nr_task_exec_wdown_gemm_chunks, &gwd);
        nr_pool_run(nr_task_exec_wdown_gemm_reduce, &gwd);
    }
    *t_lin_us += (nr_now_us() - ts);

    /* Inverse WHT + sink overwrite */
    ts = nr_now_us();
    NrPrefillWdownPostCtx pw = {
        y_ffn_out, b->y_sink, F->wdown_sink_idx, wd_s1, b->rot_tls,
        B_sub, H, b_hid, F->n_wdown_sinks, wd_rmode
    };
    nr_pool_run(nr_task_prefill_wdown_post, &pw);
    *t_prep_us += (nr_now_us() - ts);
}

static void nr_run_prefill_batch(
    const NrModel *m, NrPrefillBufs *b, const uint32_t *tokens, uint32_t B,
    double *t_lin_us, double *t_prep_us, double *t_attn_us
) {
    const uint32_t H = m->hidden, b_hid = m->b_hid, q_dim = m->q_dim, b_q = m->b_q, kv_dim = m->kv_dim;
    const uint32_t np8 = (B + 7u) / 8u;
    const uint32_t *q_s1 = (m->rot_mode == NR_ROT_HH1_WD1) ? m->s1_hid_xor : NULL;
    const uint32_t *o_s1 = m->s1_q_xor;

    *t_lin_us = 0.0; *t_prep_us = 0.0; *t_attn_us = 0.0;
    for (uint32_t t = 0u; t < B; ++t) {
        nr_embed_lookup_bf16(m->embed_bf16, tokens[t], b->x_cur + (size_t)t * H, H);
    }

    for (uint32_t l = 0u; l < m->n_layers; ++l) {
        const float *qn_l = m->q_norm_f32 ? (m->q_norm_f32 + (size_t)l * m->head_dim) : NULL;
        const float *kn_l = m->k_norm_f32 ? (m->k_norm_f32 + (size_t)l * m->head_dim) : NULL;

        if (m->engine_kind != NR_ENG_PC) {
            /* Baseline BF16 / Q4_0 prefill path */
            const NrBaseLayerPtrs *L = &m->base_layers[l];
            double ts = nr_now_us();
            for (uint32_t t = 0u; t < B; ++t) {
                nr_rms_norm(b->x_cur + (size_t)t * H, m->in_norm_f32 + (size_t)l * H, b->x_norm + (size_t)t * H, H, m->rms_norm_eps);
            }
            *t_prep_us += (nr_now_us() - ts);

            ts = nr_now_us();
            NrRuntimeCtx tmp_c;
            memset(&tmp_c, 0, sizeof(tmp_c));
            tmp_c.m = m; tmp_c.cur_layer = l;
            for (uint32_t t = 0u; t < B; ++t) {
                tmp_c.x_norm1 = b->x_norm + (size_t)t * H;
                tmp_c.q_buf   = b->q_buf + (size_t)t * q_dim;
                tmp_c.k_buf   = b->k_buf + (size_t)t * kv_dim;
                tmp_c.v_buf   = b->v_buf + (size_t)t * kv_dim;
                nr_pool_run(nr_task_base_qkv, &tmp_c);
            }
            *t_lin_us += (nr_now_us() - ts);

            ts = nr_now_us();
            NrPrefillRopeCtx rc = { b->q_buf, b->k_buf, b->v_buf, NULL, NULL, NULL, NULL, qn_l, kn_l, m->cos_table, m->sin_table, B, m->n_heads, m->n_kvh, m->head_dim, m->rms_norm_eps };
            nr_pool_run(nr_task_prefill_bmf_qknorm_rope, &rc);
            *t_prep_us += (nr_now_us() - ts);

            ts = nr_now_us();
            NrPrefillGqaCtx ac = { b->q_buf, b->k_buf, b->v_buf, b->o_in, B, m->n_heads, m->n_kvh, m->head_dim, 1.0f / sqrtf((float)m->head_dim), b->scores_tls };
            nr_pool_run(nr_task_prefill_gqa_causal, &ac);
            *t_attn_us += (nr_now_us() - ts);

            ts = nr_now_us();
            for (uint32_t t = 0u; t < B; ++t) {
                tmp_c.o_in = b->o_in + (size_t)t * q_dim;
                tmp_c.y_attn = b->y_tmp + (size_t)t * H;
                nr_pool_run(nr_task_base_wo, &tmp_c);
            }
            *t_lin_us += (nr_now_us() - ts);

            ts = nr_now_us();
            for (uint32_t t = 0u; t < B; ++t) {
                float *xt = b->x_cur + (size_t)t * H;
                float *yt = b->y_tmp + (size_t)t * H;
                float *ht = b->h1_buf + (size_t)t * H;
                memcpy(ht, xt, (size_t)H * sizeof(float));
                avx2_add_vec_f32(ht, yt, H);
                nr_rms_norm(ht, m->post_norm_f32 + (size_t)l * H, b->h1_norm + (size_t)t * H, H, m->rms_norm_eps);
            }
            *t_prep_us += (nr_now_us() - ts);

            ts = nr_now_us();
            for (uint32_t t = 0u; t < B; ++t) {
                tmp_c.h1_norm = b->h1_norm + (size_t)t * H;
                tmp_c.gate_buf = b->gate_b;
                tmp_c.up_buf   = b->up_b;
                tmp_c.swiglu   = b->swig_b;
                tmp_c.y_ffn    = b->y_tmp;
                float *out_t   = b->x_cur + (size_t)t * H;
                memcpy(out_t, b->h1_buf + (size_t)t * H, (size_t)H * sizeof(float));
                if (L->layer_type == NR_LAYER_MOE) {
                    uint32_t ne = L->n_ffn_experts;
                    uint32_t tk = m->n_experts_per_tok;
                    float *r_log = (float *)malloc((size_t)ne * sizeof(float));
                    float *r_pr  = (float *)malloc((size_t)ne * sizeof(float));
                    float *sel_w = (float *)malloc((size_t)tk * sizeof(float));
                    uint32_t *sel_id = (uint32_t *)malloc((size_t)tk * sizeof(uint32_t));
                    nr_bf16_gemv_rows(L->router_bf16, tmp_c.h1_norm, r_log, 0u, ne, H);
                    nr_run_moe_router_vec(r_log, ne, tk, m->moe_norm_topk_prob, r_pr, sel_id, sel_w);
                    float *acc = b->moe_out;
                    for (uint32_t k = 0u; k < tk; ++k) {
                        tmp_c.cur_base_ffn = &m->base_ffns[L->ffn_desc_start + sel_id[k]];
                        nr_pool_run(nr_task_base_ffn_gu, &tmp_c);
                        nr_pool_run(nr_task_base_ffn_wdown, &tmp_c);
                        if (k == 0u) avx2_scale_vec_f32(acc, b->y_tmp, sel_w[k], H);
                        else         avx2_fmadd_scaled_f32(acc, b->y_tmp, sel_w[k], H);
                    }
                    free(sel_id); free(sel_w); free(r_pr); free(r_log);
                    if (L->shared_ffn_desc_idx != NR_NO_FFN_DESC) {
                        tmp_c.cur_base_ffn = &m->base_ffns[L->shared_ffn_desc_idx];
                        nr_pool_run(nr_task_base_ffn_gu, &tmp_c);
                        nr_pool_run(nr_task_base_ffn_wdown, &tmp_c);
                        avx2_add_vec_f32(acc, b->y_tmp, H);
                    }
                    avx2_add_vec_f32(out_t, acc, H);
                } else {
                    tmp_c.cur_base_ffn = &m->base_ffns[L->ffn_desc_start];
                    nr_pool_run(nr_task_base_ffn_gu, &tmp_c);
                    nr_pool_run(nr_task_base_ffn_wdown, &tmp_c);
                    avx2_add_vec_f32(out_t, b->y_tmp, H);
                }
            }
            *t_lin_us += (nr_now_us() - ts);
            continue;
        }

        /* PC Hybrid K=8/K=4 Prefill Path (Dense + MoE) */
        const NrPcLayerPtrs *L = &m->pc_layers[l];
        uint32_t lmode = m->pc_lmode[l];

        /* 1. In-Norm + P4B + WHT + Panel K=8 */
        double ts = nr_now_us();
        NrPrefillPrepCtx p1 = {
            b->x_cur, m->in_norm_f32 + (size_t)l * H, L->mu_x1, q_s1,
            b->x_norm, b->x_eff, b->x_rot, b->mf_flags, b->panels_h,
            B, H, b_hid, m->rot_mode, m->rms_norm_eps, 1
        };
        nr_pool_run(nr_task_prefill_prep, &p1);
        *t_prep_us += (nr_now_us() - ts);

        /* 2. Q, K, V GEMM K=8 */
        ts = nr_now_us();
        NrExec4RowGemmCtx gq = { NR_DTYPE_NF4_4ROW, q_dim, H, b_hid, B, np8, b->panels_h, b->x_eff, b->q_buf, (const uint8_t *)L->wq, L->bq, L->bq ? 1u : 0u, L->n_wq_sinks, L->wq_sink_idx, L->wq_sink_bf16 };
        NrExec4RowGemmCtx gk = { NR_DTYPE_INT8_4ROW, kv_dim, H, b_hid, B, np8, b->panels_h, b->x_eff, b->k_buf, (const uint8_t *)L->wk, L->bk, L->bk ? 1u : 0u, 0u, NULL, NULL };
        NrExec4RowGemmCtx gv = { NR_DTYPE_INT8_4ROW, kv_dim, H, b_hid, B, np8, b->panels_h, b->x_eff, b->v_buf, (const uint8_t *)L->wv, L->bv, L->bv ? 1u : 0u, 0u, NULL, NULL };
        nr_pool_run(nr_task_exec_4row_gemm, &gq);
        nr_pool_run(nr_task_exec_4row_gemm, &gk);
        nr_pool_run(nr_task_exec_4row_gemm, &gv);
        *t_lin_us += (nr_now_us() - ts);

        /* 3. BMF QKV + Optional QK-Norm + RoPE */
        ts = nr_now_us();
        NrPrefillRopeCtx rc = {
            b->q_buf, b->k_buf, b->v_buf, L->bmf_q, L->bmf_k, L->bmf_v, b->mf_flags,
            qn_l, kn_l, m->cos_table, m->sin_table, B, m->n_heads, m->n_kvh, m->head_dim, m->rms_norm_eps
        };
        nr_pool_run(nr_task_prefill_bmf_qknorm_rope, &rc);
        *t_prep_us += (nr_now_us() - ts);

        /* 4. Real Causal Multi-Head GQA Attention */
        ts = nr_now_us();
        NrPrefillGqaCtx ac = {
            b->q_buf, b->k_buf, b->v_buf, b->o_in, B, m->n_heads, m->n_kvh, m->head_dim,
            1.0f / sqrtf((float)m->head_dim), b->scores_tls
        };
        nr_pool_run(nr_task_prefill_gqa_causal, &ac);
        *t_attn_us += (nr_now_us() - ts);

        /* 5. W_o Prep + GEMM K=8 + Residual + Post-Norm */
        ts = nr_now_us();
        NrPrefillPrepCtx po = {
            b->o_in, NULL, L->mu_o, o_s1, b->x_norm, b->x_eff, b->x_rot,
            b->mf_flags, b->panels_q, B, q_dim, b_q, m->rot_mode, 0.0f, 0
        };
        nr_pool_run(nr_task_prefill_prep, &po);
        *t_prep_us += (nr_now_us() - ts);

        ts = nr_now_us();
        NrExec4RowGemmCtx go = { NR_DTYPE_NF4_4ROW, H, q_dim, b_q, B, np8, b->panels_q, b->x_eff, b->y_tmp, (const uint8_t *)L->wo, NULL, 0u, L->n_wo_sinks, L->wo_sink_idx, L->wo_sink_bf16 };
        nr_pool_run(nr_task_exec_4row_gemm, &go);
        *t_lin_us += (nr_now_us() - ts);

        ts = nr_now_us();
        for (uint32_t t = 0u; t < B; ++t) {
            float *yt = b->y_tmp + (size_t)t * H;
            if (b->mf_flags[t] && L->bmf_o) avx2_add_vec_f32(yt, L->bmf_o, H);
            float *ht = b->h1_buf + (size_t)t * H;
            memcpy(ht, b->x_cur + (size_t)t * H, (size_t)H * sizeof(float));
            avx2_add_vec_f32(ht, yt, H);
            nr_rms_norm(ht, m->post_norm_f32 + (size_t)l * H, b->h1_norm + (size_t)t * H, H, m->rms_norm_eps);
        }
        *t_prep_us += (nr_now_us() - ts);

        /* 6. FFN (Dense OR MoE with 0 B inactive expert reads) */
        if (L->layer_type == NR_LAYER_MOE) {
            const uint32_t tk = m->n_experts_per_tok;
            ts = nr_now_us();
            float *r_log = (float *)malloc((size_t)L->n_ffn_experts * sizeof(float));
            float *r_pr  = (float *)malloc((size_t)L->n_ffn_experts * sizeof(float));
            for (uint32_t t = 0u; t < B; ++t) {
                nr_bf16_gemv_rows(L->router_bf16, b->h1_norm + (size_t)t * H, r_log, 0u, L->n_ffn_experts, H);
                nr_run_moe_router_vec(r_log, L->n_ffn_experts, tk, m->moe_norm_topk_prob, r_pr,
                                      b->moe_sel_ids + (size_t)t * tk, b->moe_sel_w + (size_t)t * tk);
            }
            free(r_pr); free(r_log);
            *t_prep_us += (nr_now_us() - ts);

            for (uint32_t e = 0u; e < L->n_ffn_experts; ++e) {
                uint32_t cnt = 0u;
                for (uint32_t t = 0u; t < B; ++t) {
                    for (uint32_t k = 0u; k < tk; ++k) {
                        if (b->moe_sel_ids[(size_t)t * tk + k] == e) {
                            b->moe_tok_list[cnt]  = t;
                            b->moe_slot_list[cnt] = k;
                            memcpy(b->moe_in + (size_t)cnt * H, b->h1_norm + (size_t)t * H, (size_t)H * sizeof(float));
                            cnt++;
                        }
                    }
                }
                if (cnt == 0u) continue; /* ZERO DRAM bytes read for inactive expert! */
                const NrPcFfnPtrs *F = &m->pc_ffns[L->ffn_desc_start + e];
                nr_prefill_run_pc_ffn_batch(m, b, F, lmode, b->moe_in, b->moe_out, cnt, t_prep_us, t_lin_us);
                for (uint32_t idx = 0u; idx < cnt; ++idx) {
                    uint32_t t = b->moe_tok_list[idx], k = b->moe_slot_list[idx];
                    memcpy(b->moe_slot_y + ((size_t)k * (size_t)B + (size_t)t) * H,
                           b->moe_out + (size_t)idx * H, (size_t)H * sizeof(float));
                }
            }
            /* Deterministic fixed-order rank reduction k=0..tk-1 */
            ts = nr_now_us();
            for (uint32_t t = 0u; t < B; ++t) {
                float *yt = b->y_tmp + (size_t)t * H;
                avx2_scale_vec_f32(yt, b->moe_slot_y + (size_t)t * H, b->moe_sel_w[(size_t)t * tk], H);
                for (uint32_t k = 1u; k < tk; ++k) {
                    avx2_fmadd_scaled_f32(yt, b->moe_slot_y + ((size_t)k * (size_t)B + (size_t)t) * H,
                                          b->moe_sel_w[(size_t)t * tk + k], H);
                }
            }
            *t_prep_us += (nr_now_us() - ts);

            if (L->shared_ffn_desc_idx != NR_NO_FFN_DESC) {
                const NrPcFfnPtrs *Fs = &m->pc_ffns[L->shared_ffn_desc_idx];
                nr_prefill_run_pc_ffn_batch(m, b, Fs, lmode, b->h1_norm, b->moe_out, B, t_prep_us, t_lin_us);
                ts = nr_now_us();
                for (uint32_t t = 0u; t < B; ++t) {
                    avx2_add_vec_f32(b->y_tmp + (size_t)t * H, b->moe_out + (size_t)t * H, H);
                }
                *t_prep_us += (nr_now_us() - ts);
            }
        } else {
            const NrPcFfnPtrs *F = &m->pc_ffns[L->ffn_desc_start];
            nr_prefill_run_pc_ffn_batch(m, b, F, lmode, b->h1_norm, b->y_tmp, B, t_prep_us, t_lin_us);
        }

        /* 7. FFN residual */
        ts = nr_now_us();
        for (uint32_t t = 0u; t < B; ++t) {
            float *dst = b->x_cur + (size_t)t * H;
            memcpy(dst, b->h1_buf + (size_t)t * H, (size_t)H * sizeof(float));
            avx2_add_vec_f32(dst, b->y_tmp + (size_t)t * H, H);
        }
        *t_prep_us += (nr_now_us() - ts);
    }

    /* Final RMSNorm across all B tokens */
    double ts = nr_now_us();
    for (uint32_t t = 0u; t < B; ++t) {
        float *xt = b->x_cur + (size_t)t * H;
        nr_rms_norm(xt, m->final_norm_f32, xt, H, m->rms_norm_eps);
    }
    *t_prep_us += (nr_now_us() - ts);
}

/* ============================================================================
 * 11. Statistics, Helpers & CLI Subcommands
 * ============================================================================ */
static uint32_t nr_greedy_argmax(const float *logits, uint32_t vocab) {
    uint32_t bi = 0u;
    float bv = logits[0];
    for (uint32_t i = 1u; i < vocab; ++i) {
        if (logits[i] > bv) { bv = logits[i]; bi = i; }
    }
    return bi;
}

static double nr_token_nll_f64(const float *logits, uint32_t vocab, uint32_t target) {
    double mx = (double)logits[0];
    for (uint32_t i = 1u; i < vocab; ++i) if ((double)logits[i] > mx) mx = (double)logits[i];
    double se = 0.0;
    for (uint32_t i = 0u; i < vocab; ++i) se += exp((double)logits[i] - mx);
    return (mx + log(se)) - (double)logits[target];
}

static int nr_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct { double median, mean, p10, p90, min_val; } NrDistStats;

static NrDistStats nr_summarize(double *arr, int n) {
    NrDistStats s = {0, 0, 0, 0, 0};
    if (n <= 0) return s;
    qsort(arr, (size_t)n, sizeof(double), nr_cmp_double);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += arr[i];
    s.median  = (n & 1) ? arr[n / 2] : 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
    s.mean    = sum / (double)n;
    s.p10     = arr[(int)((double)(n - 1) * 0.10)];
    s.p90     = arr[(int)((double)(n - 1) * 0.90)];
    s.min_val = arr[0];
    return s;
}

static const char *nr_rot_mode_str(uint32_t rm) {
    if (rm == NR_ROT_HH1_WD1) return "hh1_wd1";
    if (rm == NR_ROT_NONE)    return "none";
    return "blk128";
}

static void nr_print_timing_block(const char *name, const NrDistStats *us_st, double eff_mb) {
    double med = us_st->median * 1e-3, mn = us_st->mean * 1e-3;
    double p10 = us_st->p10 * 1e-3, p90 = us_st->p90 * 1e-3, mv = us_st->min_val * 1e-3;
    printf("\"%s\": {\"median_ms\": %.4f, \"mean_ms\": %.4f, \"p10_ms\": %.4f, \"p90_ms\": %.4f, \"min_ms\": %.4f, "
           "\"median_tok_s\": %.3f, \"mean_tok_s\": %.3f, \"eff_dram_mb\": %.4f, \"median_eff_dram_gbps\": %.3f}",
           name, med, mn, p10, p90, mv,
           (med > 1e-12) ? (1000.0 / med) : 0.0,
           (mn  > 1e-12) ? (1000.0 / mn)  : 0.0,
           eff_mb,
           (med > 1e-12) ? (eff_mb / med) : 0.0);
}

static void nr_print_common_stats(const NrModel *m, const NrStatsAccum *st) {
    double dtok = (st && st->n_tokens > 0ULL) ? (double)st->n_tokens : 1.0;
    double up_sum = 0.0, dn_sum = 0.0;
    printf("\"per_layer_up_skip_pct\": [");
    for (uint32_t l = 0u; l < m->n_layers; ++l) {
        double v = st ? (st->layer_up_skip_sum[l] / dtok) : 0.0;
        up_sum += v;
        printf("%s%.3f", l ? "," : "", v);
    }
    printf("], \"per_layer_dn_skip_pct\": [");
    for (uint32_t l = 0u; l < m->n_layers; ++l) {
        double v = st ? (st->layer_dn_skip_sum[l] / dtok) : 0.0;
        dn_sum += v;
        printf("%s%.3f", l ? "," : "", v);
    }
    double nl = m->n_layers ? (double)m->n_layers : 1.0;
    double tl_q = (st && st->prep_q_blks) ? (100.0 * (double)st->prep_q_2l / (double)st->prep_q_blks) : 0.0;
    double tl_o = (st && st->prep_o_blks) ? (100.0 * (double)st->prep_o_2l / (double)st->prep_o_blks) : 0.0;
    double tl_h = (st && st->prep_h_blks) ? (100.0 * (double)st->prep_h_2l / (double)st->prep_h_blks) : 0.0;
    uint64_t tb = st ? (st->prep_q_blks + st->prep_o_blks + st->prep_h_blks) : 0ULL;
    uint64_t t2 = st ? (st->prep_q_2l   + st->prep_o_2l   + st->prep_h_2l)   : 0ULL;
    double tl_a = tb ? (100.0 * (double)t2 / (double)tb) : 0.0;
    printf("], \"up_skip_pct\": %.3f, \"dn_skip_pct\": %.3f, \"rot_mode\": \"%s\", \"rot_wdown\": %s, "
           "\"two_limb_pct\": {\"qkv\": %.4f, \"wo\": %.4f, \"ffn\": %.4f, \"total\": %.4f}",
           up_sum / nl, dn_sum / nl, nr_rot_mode_str(m->rot_mode), m->rot_wdown ? "true" : "false",
           tl_q, tl_o, tl_h, tl_a);
    if (m->n_experts > 0u && m->n_moe_layers > 0u) {
        double avg_act = (st && st->n_tokens > 0ULL)
            ? (st->moe_active_exp_sum / ((double)st->n_tokens * (double)m->n_moe_layers))
            : (double)m->n_experts_per_tok;
        double moe_sp = 100.0 * (1.0 - avg_act / (double)m->n_experts);
        printf(", \"n_experts\": %u, \"n_experts_per_tok\": %u, \"moe_active_experts_per_layer\": %.3f, \"moe_sparsity_pct\": %.3f",
               m->n_experts, m->n_experts_per_tok, avg_act, moe_sp);
    }
}

typedef struct {
    int allow_hugepages;
    int stage_breakdown;
    int max_seq;
    int nthreads_override;
    const char *pc_mode_override;
} NrCliFlags;

static int nr_parse_cli_flags(int argc, char **argv, char **pos_argv, int max_pos, NrCliFlags *fl) {
    fl->allow_hugepages = 1;
    fl->stage_breakdown = 0;
    fl->max_seq = 0;
    fl->nthreads_override = -1;
    fl->pc_mode_override = NULL;
    int pos_argc = 0;
    for (int i = 0; i < argc; ++i) {
        if (i >= 2 && strcmp(argv[i], "--no-hugepages") == 0)   { fl->allow_hugepages = 0; continue; }
        if (i >= 2 && strcmp(argv[i], "--stage-breakdown") == 0){ fl->stage_breakdown = 1; continue; }
        if (i >= 2 && strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) { fl->max_seq = atoi(argv[++i]); continue; }
        if (i >= 2 && strcmp(argv[i], "--nthreads") == 0 && i + 1 < argc){ fl->nthreads_override = atoi(argv[++i]); continue; }
        if (i >= 2 && strcmp(argv[i], "--pc-mode") == 0 && i + 1 < argc) { fl->pc_mode_override = argv[++i]; continue; }
        if (pos_argc < max_pos) pos_argv[pos_argc++] = argv[i];
    }
    return pos_argc;
}

static int nr_cmd_info(const NrCliFlags *fl) {
    int avx2_ok = nr_rt_check_avx2();
    uint32_t phys = nr_rt_get_physical_cores();
    NrHugePageState hp;
    nr_hp_init(&hp, fl->allow_hugepages);
    if (hp.requested && hp.large_page_min_bytes > 0ULL) {
        NrSlab probe = nr_alloc_slab((size_t)hp.large_page_min_bytes, &hp);
        int ok = probe.is_hugepage;
        nr_free_slab(&probe);
        hp.active = ok;
        hp.hugepages_bytes = 0ULL;
        hp.fallback_bytes  = 0ULL;
    }
    printf("{\"avx2_supported\": %s, \"num_phys_cores\": %u, \"default_wdown_chunks\": %u, ",
           avx2_ok ? "true" : "false", phys, nr_det_chunks_for_units(1024u));
    nr_print_hugepages_fields(&hp);
    printf("}\n");
    return 0;
}

static int nr_cmd_eval_seq(int argc, char **argv, const NrCliFlags *fl) {
    if (argc < 9) {
        fprintf(stderr, "Usage: nr_llm_runner eval_seq <data_dir> <mode> <lmhead_mode> <nthreads> <tokens_u32> <n_tokens> <logits_out> [hidden_out]\n");
        return 1;
    }
    const char *data_dir    = argv[2];
    const char *mode_str    = fl->pc_mode_override ? fl->pc_mode_override : argv[3];
    const char *lmh_str     = argv[4];
    int         nthreads    = (fl->nthreads_override >= 0) ? fl->nthreads_override : atoi(argv[5]);
    const char *tokens_path = argv[6];
    int         n_tokens    = atoi(argv[7]);
    const char *logits_out  = argv[8];
    const char *hidden_out  = (argc > 9) ? argv[9] : "none";

    if (nr_rt_init((uint32_t)(nthreads > 0 ? nthreads : 0)) != 0) return 6;
    NrModel model;
    nr_load_model(&model, data_dir, mode_str, lmh_str, n_tokens, fl->max_seq, fl->allow_hugepages, 1);
    uint32_t *tokens = nr_load_tokens_u32(tokens_path, n_tokens, model.vocab);

    FILE *f_logits = (!nr_is_none_arg(logits_out) && model.lmhead_kind != NR_LMH_NONE) ? fopen(logits_out, "wb") : NULL;
    FILE *f_hidden = !nr_is_none_arg(hidden_out) ? fopen(hidden_out, "wb") : NULL;

    NrRuntimeCtx *ctx = nr_ctx_create(&model);
    NrStatsAccum stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_layers = model.n_layers;
    stats.layer_up_skip_sum = (double *)calloc(model.n_layers, sizeof(double));
    stats.layer_dn_skip_sum = (double *)calloc(model.n_layers, sizeof(double));

    double sum_body_us = 0.0, sum_lmh_us = 0.0, sum_nll = 0.0;
    int n_nll = 0;
    for (int pos = 0; pos < n_tokens; ++pos) {
        double t0 = nr_now_us();
        nr_run_token_body(ctx, tokens[pos], pos, &stats, NULL);
        double t1 = nr_now_us();
        if (model.lmhead_kind != NR_LMH_NONE) nr_run_token_lmhead(ctx, 1);
        double t2 = nr_now_us();
        sum_body_us += (t1 - t0);
        sum_lmh_us  += (model.lmhead_kind != NR_LMH_NONE) ? (t2 - t1) : 0.0;
        if (f_hidden) nr_write_exact(f_hidden, ctx->x_final_norm, (size_t)model.hidden * sizeof(float), hidden_out);
        if (f_logits) nr_write_exact(f_logits, ctx->logits_buf,   (size_t)model.vocab * sizeof(float), logits_out);
        if (model.lmhead_kind != NR_LMH_NONE && pos + 1 < n_tokens) {
            sum_nll += nr_token_nll_f64(ctx->logits_buf, model.vocab, tokens[pos + 1]);
            n_nll++;
        }
    }
    if (f_logits) fclose(f_logits);
    if (f_hidden) fclose(f_hidden);

    double dtok = (n_tokens > 0) ? (double)n_tokens : 1.0;
    double body_ms = (sum_body_us / dtok) * 1e-3, lmh_ms = (sum_lmh_us / dtok) * 1e-3, tot_ms = body_ms + lmh_ms;
    double body_eff_mb = (stats.body_eff_dram_bytes_sum / dtok) * 1e-6;
    double body_stored_mb = (double)model.body_stored_bytes * 1e-6;
    double lmh_mb = (double)model.lmhead_bytes * 1e-6;

    printf("{\"cmd\": \"eval_seq\", \"mode\": \"%s\", \"lmhead_mode\": \"%s\", \"nthreads\": %u, "
           "\"n_layers\": %u, \"hidden\": %u, \"q_dim\": %u, \"head_dim\": %u, \"vocab\": %u, "
           "\"n_tokens\": %d, \"n_nll_tokens\": %d, ",
           mode_str, lmh_str, nr_rt_get_num_threads(),
           model.n_layers, model.hidden, model.q_dim, model.head_dim, model.vocab, n_tokens, n_nll);
    if (model.lmhead_kind != NR_LMH_NONE && n_nll > 0) {
        double mn = sum_nll / (double)n_nll, ppl = isfinite(mn) ? exp(mn) : NAN;
        if (isfinite(mn) && isfinite(ppl)) printf("\"mean_nll\": %.8f, \"ppl\": %.6f, ", mn, ppl);
        else if (isfinite(mn))             printf("\"mean_nll\": %.8f, \"ppl\": null, ", mn);
        else                               printf("\"mean_nll\": null, \"ppl\": null, ");
    } else {
        printf("\"mean_nll\": null, \"ppl\": null, ");
    }
    nr_print_hugepages_fields(&model.hp);
    printf(", ");
    nr_print_common_stats(&model, &stats);
    printf(", \"body_stored_mb\": %.4f, \"body_eff_dram_mb\": %.4f, \"lmhead_mb\": %.4f, \"total_eff_dram_mb\": %.4f, "
           "\"body_ms\": %.4f, \"lmhead_ms\": %.4f, \"total_ms\": %.4f, \"total_tok_s\": %.3f}\n",
           body_stored_mb, body_eff_mb, lmh_mb, body_eff_mb + lmh_mb,
           body_ms, lmh_ms, tot_ms, (tot_ms > 1e-12) ? (1000.0 / tot_ms) : 0.0);

    free(stats.layer_dn_skip_sum); free(stats.layer_up_skip_sum);
    nr_ctx_destroy(ctx);
    nr_aligned_free(tokens);
    nr_free_model(&model);
    nr_rt_shutdown();
    return 0;
}

static int nr_cmd_generate(int argc, char **argv, const NrCliFlags *fl) {
    if (argc < 10) {
        fprintf(stderr, "Usage: nr_llm_runner generate <data_dir> <mode> <lmhead_mode> <nthreads> <prompt_u32> <n_prompt> <n_gen> <out_tokens_u32>\n");
        return 1;
    }
    const char *data_dir    = argv[2];
    const char *mode_str    = fl->pc_mode_override ? fl->pc_mode_override : argv[3];
    const char *lmh_str     = argv[4];
    int         nthreads    = (fl->nthreads_override >= 0) ? fl->nthreads_override : atoi(argv[5]);
    const char *prompt_path = argv[6];
    int         n_prompt    = atoi(argv[7]);
    int         n_gen       = atoi(argv[8]);
    const char *out_path    = argv[9];

    if (nr_rt_init((uint32_t)(nthreads > 0 ? nthreads : 0)) != 0) return 6;
    NrModel model;
    nr_load_model(&model, data_dir, mode_str, lmh_str, n_prompt + n_gen, fl->max_seq, fl->allow_hugepages, 1);
    uint32_t *prompt = nr_load_tokens_u32(prompt_path, n_prompt, model.vocab);
    uint32_t *gen_toks = (n_gen > 0) ? (uint32_t *)malloc((size_t)n_gen * sizeof(uint32_t)) : NULL;
    double *body_us = (n_gen > 0) ? (double *)malloc((size_t)n_gen * sizeof(double)) : NULL;
    double *lmh_us  = (n_gen > 0) ? (double *)malloc((size_t)n_gen * sizeof(double)) : NULL;
    double *tot_us  = (n_gen > 0) ? (double *)malloc((size_t)n_gen * sizeof(double)) : NULL;

    NrRuntimeCtx *ctx = nr_ctx_create(&model);
    NrStatsAccum stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_layers = model.n_layers;
    stats.layer_up_skip_sum = (double *)calloc(model.n_layers, sizeof(double));
    stats.layer_dn_skip_sum = (double *)calloc(model.n_layers, sizeof(double));

    double pf0 = nr_now_us();
    for (int p = 0; p < n_prompt - 1; ++p) nr_run_token_body(ctx, prompt[p], p, NULL, NULL);
    double prefill_ms = (nr_now_us() - pf0) * 1e-3;

    uint32_t cur_tok = prompt[n_prompt - 1];
    int cur_pos = n_prompt - 1;
    for (int g = 0; g < n_gen; ++g) {
        double t0 = nr_now_us();
        nr_run_token_body(ctx, cur_tok, cur_pos, &stats, NULL);
        double t1 = nr_now_us();
        nr_run_token_lmhead(ctx, 0);
        double t2 = nr_now_us();
        body_us[g] = t1 - t0; lmh_us[g] = t2 - t1; tot_us[g] = t2 - t0;
        uint32_t nxt = (model.lmhead_kind == NR_LMH_SKIP)
            ? ctx->lmh_best_tok
            : nr_greedy_argmax(ctx->logits_buf, model.vocab);
        gen_toks[g] = nxt;
        cur_tok = nxt;
        cur_pos++;
    }
    if (!nr_is_none_arg(out_path)) {
        FILE *fo = fopen(out_path, "wb");
        if (fo) { if (n_gen > 0) nr_write_exact(fo, gen_toks, (size_t)n_gen * sizeof(uint32_t), out_path); fclose(fo); }
    }

    NrDistStats sb = nr_summarize(body_us, n_gen), sl = nr_summarize(lmh_us, n_gen), st = nr_summarize(tot_us, n_gen);
    double dtok = (stats.n_tokens > 0ULL) ? (double)stats.n_tokens : 1.0;
    double b_eff_mb = (stats.body_eff_dram_bytes_sum / dtok) * 1e-6, lmh_mb = (double)model.lmhead_bytes * 1e-6;
    printf("{\"cmd\": \"generate\", \"mode\": \"%s\", \"lmhead_mode\": \"%s\", \"nthreads\": %u, "
           "\"n_prompt\": %d, \"n_gen\": %d, \"prefill_ms\": %.4f, ",
           mode_str, lmh_str, nr_rt_get_num_threads(), n_prompt, n_gen, prefill_ms);
    nr_print_hugepages_fields(&model.hp); printf(", ");
    nr_print_timing_block("body", &sb, b_eff_mb); printf(", ");
    nr_print_timing_block("lmhead", &sl, lmh_mb); printf(", ");
    nr_print_timing_block("full_e2e", &st, b_eff_mb + lmh_mb); printf(", ");
    nr_print_common_stats(&model, &stats);
    printf(", \"gen_tokens\": [");
    for (int g = 0; g < n_gen; ++g) printf("%s%u", g ? "," : "", gen_toks[g]);
    printf("]}\n");

    free(stats.layer_dn_skip_sum); free(stats.layer_up_skip_sum);
    free(tot_us); free(lmh_us); free(body_us); free(gen_toks);
    nr_ctx_destroy(ctx);
    nr_aligned_free(prompt);
    nr_free_model(&model);
    nr_rt_shutdown();
    return 0;
}

static int nr_cmd_bench_decode(int argc, char **argv, const NrCliFlags *fl) {
    if (argc < 11) {
        fprintf(stderr, "Usage: nr_llm_runner bench_decode <data_dir> <mode> <lmhead_mode> <nthreads> <prompt_u32> <n_prompt> <n_gen> <n_warmup> <n_runs>\n");
        return 1;
    }
    const char *data_dir    = argv[2];
    const char *mode_str    = fl->pc_mode_override ? fl->pc_mode_override : argv[3];
    const char *lmh_str     = argv[4];
    int         nthreads    = (fl->nthreads_override >= 0) ? fl->nthreads_override : atoi(argv[5]);
    const char *prompt_path = argv[6];
    int         n_prompt    = atoi(argv[7]);
    int         n_gen       = atoi(argv[8]);
    int         n_warmup    = atoi(argv[9]);
    int         n_runs      = atoi(argv[10]);

    if (nr_rt_init((uint32_t)(nthreads > 0 ? nthreads : 0)) != 0) return 6;
    NrModel model;
    nr_load_model(&model, data_dir, mode_str, lmh_str, n_prompt + n_gen, fl->max_seq, fl->allow_hugepages, 1);
    uint32_t *prompt = nr_load_tokens_u32(prompt_path, n_prompt, model.vocab);

    int total_m = n_runs * n_gen;
    double *body_us  = (double *)malloc((size_t)total_m * sizeof(double));
    double *lmh_us   = (double *)malloc((size_t)total_m * sizeof(double));
    double *tot_us   = (double *)malloc((size_t)total_m * sizeof(double));
    double *st_qkv   = fl->stage_breakdown ? (double *)malloc((size_t)total_m * sizeof(double)) : NULL;
    double *st_attn  = fl->stage_breakdown ? (double *)malloc((size_t)total_m * sizeof(double)) : NULL;
    double *st_wo    = fl->stage_breakdown ? (double *)malloc((size_t)total_m * sizeof(double)) : NULL;
    double *st_gu    = fl->stage_breakdown ? (double *)malloc((size_t)total_m * sizeof(double)) : NULL;
    double *st_wd    = fl->stage_breakdown ? (double *)malloc((size_t)total_m * sizeof(double)) : NULL;
    double *st_oth   = fl->stage_breakdown ? (double *)malloc((size_t)total_m * sizeof(double)) : NULL;
    uint32_t *last_gen = (uint32_t *)malloc((size_t)n_gen * sizeof(uint32_t));

    NrRuntimeCtx *ctx = nr_ctx_create(&model);
    NrStatsAccum stats;
    memset(&stats, 0, sizeof(stats));
    stats.n_layers = model.n_layers;
    stats.layer_up_skip_sum = (double *)calloc(model.n_layers, sizeof(double));
    stats.layer_dn_skip_sum = (double *)calloc(model.n_layers, sizeof(double));

    int tidx = 0;
    for (int ep = 0; ep < n_warmup + n_runs; ++ep) {
        int measured = (ep >= n_warmup);
        for (int p = 0; p < n_prompt - 1; ++p) nr_run_token_body(ctx, prompt[p], p, NULL, NULL);
        uint32_t cur_tok = prompt[n_prompt - 1];
        int cur_pos = n_prompt - 1;
        for (int g = 0; g < n_gen; ++g) {
            NrStageTimer st_cur;
            memset(&st_cur, 0, sizeof(st_cur));
            NrStageTimer *st_ptr = (measured && fl->stage_breakdown) ? &st_cur : NULL;
            double t0 = nr_now_us();
            nr_run_token_body(ctx, cur_tok, cur_pos, measured ? &stats : NULL, st_ptr);
            double t1 = nr_now_us();
            if (model.lmhead_kind != NR_LMH_NONE) nr_run_token_lmhead(ctx, 0);
            double t2 = nr_now_us();
            uint32_t nxt = (model.lmhead_kind != NR_LMH_NONE)
                ? ((model.lmhead_kind == NR_LMH_SKIP) ? ctx->lmh_best_tok : nr_greedy_argmax(ctx->logits_buf, model.vocab))
                : prompt[(n_prompt > 1) ? (1 + (g % (n_prompt - 1))) : 0];
            if (measured) {
                body_us[tidx] = t1 - t0;
                lmh_us[tidx]  = (model.lmhead_kind != NR_LMH_NONE) ? (t2 - t1) : 0.0;
                tot_us[tidx]  = body_us[tidx] + lmh_us[tidx];
                if (fl->stage_breakdown) {
                    st_qkv[tidx] = st_cur.qkv_us; st_attn[tidx] = st_cur.attn_us;
                    st_wo[tidx]  = st_cur.wo_us;  st_gu[tidx]   = st_cur.ffn_gu_us;
                    st_wd[tidx]  = st_cur.wdown_us; st_oth[tidx]= st_cur.other_body_us;
                }
                tidx++;
                last_gen[g] = nxt;
            }
            cur_tok = nxt;
            cur_pos++;
        }
    }

    NrDistStats sb = nr_summarize(body_us, total_m), sl = nr_summarize(lmh_us, total_m), st = nr_summarize(tot_us, total_m);
    double dtok = (stats.n_tokens > 0ULL) ? (double)stats.n_tokens : 1.0;
    double b_eff_mb = (stats.body_eff_dram_bytes_sum / dtok) * 1e-6, lmh_mb = (double)model.lmhead_bytes * 1e-6;
    printf("{\"cmd\": \"bench_decode\", \"mode\": \"%s\", \"lmhead_mode\": \"%s\", \"nthreads\": %u, "
           "\"n_prompt\": %d, \"n_gen\": %d, \"n_warmup\": %d, \"n_runs\": %d, ",
           mode_str, lmh_str, nr_rt_get_num_threads(), n_prompt, n_gen, n_warmup, n_runs);
    nr_print_hugepages_fields(&model.hp); printf(", ");
    nr_print_timing_block("body", &sb, b_eff_mb); printf(", ");
    nr_print_timing_block("lmhead", &sl, lmh_mb); printf(", ");
    nr_print_timing_block("full_e2e", &st, b_eff_mb + lmh_mb);
    if (fl->stage_breakdown) {
        NrDistStats sq = nr_summarize(st_qkv, total_m), sa = nr_summarize(st_attn, total_m);
        NrDistStats so = nr_summarize(st_wo,  total_m), sg = nr_summarize(st_gu,   total_m);
        NrDistStats sw = nr_summarize(st_wd,  total_m), sx = nr_summarize(st_oth,  total_m);
        printf(", \"stage_breakdown\": {\"qkv_ms\": %.4f, \"attn_ms\": %.4f, \"wo_ms\": %.4f, "
               "\"ffn_gu_ms\": %.4f, \"wdown_ms\": %.4f, \"other_ms\": %.4f, \"lmhead_ms\": %.4f}",
               sq.median*1e-3, sa.median*1e-3, so.median*1e-3, sg.median*1e-3, sw.median*1e-3, sx.median*1e-3, sl.median*1e-3);
    }
    printf(", ");
    nr_print_common_stats(&model, &stats);
    printf(", \"body_stored_mb\": %.4f, \"body_eff_dram_mb\": %.4f, \"gen_tokens\": [",
           (double)model.body_stored_bytes * 1e-6, b_eff_mb);
    for (int g = 0; g < n_gen; ++g) printf("%s%u", g ? "," : "", last_gen[g]);
    printf("]}\n");

    free(stats.layer_dn_skip_sum); free(stats.layer_up_skip_sum);
    free(last_gen);
    if (fl->stage_breakdown) { free(st_oth); free(st_wd); free(st_gu); free(st_wo); free(st_attn); free(st_qkv); }
    free(tot_us); free(lmh_us); free(body_us);
    nr_ctx_destroy(ctx);
    nr_aligned_free(prompt);
    nr_free_model(&model);
    nr_rt_shutdown();
    return 0;
}

static int nr_cmd_bench_prefill(int argc, char **argv, const NrCliFlags *fl) {
    if (argc < 9) {
        fprintf(stderr, "Usage: nr_llm_runner bench_prefill <data_dir> <mode> <nthreads> <tokens_u32> <batch_len> <n_warmup> <n_runs> [hidden_out]\n");
        return 1;
    }
    const char *data_dir    = argv[2];
    const char *mode_str    = fl->pc_mode_override ? fl->pc_mode_override : argv[3];
    int         nthreads    = (fl->nthreads_override >= 0) ? fl->nthreads_override : atoi(argv[4]);
    const char *tokens_path = argv[5];
    uint32_t    batch_len   = (uint32_t)atoi(argv[6]);
    int         n_warmup    = atoi(argv[7]);
    int         n_runs      = atoi(argv[8]);
    const char *hidden_out  = (argc > 9) ? argv[9] : "none";

    if (batch_len == 0u || n_runs <= 0) {
        fprintf(stderr, "ERROR: Invalid batch_len=%u or n_runs=%d\n", batch_len, n_runs);
        return 4;
    }
    /* Auto-thread policy for compute-bound prefill (batch >= 64): use full symmetric SMT
       (all logical CPUs, 2 threads per physical core) to avoid asymmetric barrier stragglers. */
    uint32_t req_nt = (nthreads > 0) ? (uint32_t)nthreads : 0u;
    if (req_nt == 0u && batch_len >= 64u) {
        nr_detect_physical_cores();
        if (g_num_logical_cpus > g_num_phys_cores) req_nt = g_num_logical_cpus;
    }
    if (nr_rt_init(req_nt) != 0) return 6;

    NrModel model;
    nr_load_model(&model, data_dir, mode_str, "none", (int)batch_len, fl->max_seq, fl->allow_hugepages, 0);
    uint32_t *tokens = nr_load_tokens_u32(tokens_path, (int)batch_len, model.vocab);

    NrPrefillBufs bufs;
    nr_prefill_bufs_alloc(&bufs, &model, batch_len);

    double *tot_us  = (double *)malloc((size_t)n_runs * sizeof(double));
    double *lin_us  = (double *)malloc((size_t)n_runs * sizeof(double));
    double *prep_us = (double *)malloc((size_t)n_runs * sizeof(double));
    double *attn_us = (double *)malloc((size_t)n_runs * sizeof(double));

    for (int ep = 0; ep < n_warmup + n_runs; ++ep) {
        double tl = 0.0, tp = 0.0, ta = 0.0;
        double t0 = nr_now_us();
        nr_run_prefill_batch(&model, &bufs, tokens, batch_len, &tl, &tp, &ta);
        double dt = nr_now_us() - t0;
        if (ep >= n_warmup) {
            int r = ep - n_warmup;
            tot_us[r] = dt; lin_us[r] = tl; prep_us[r] = tp; attn_us[r] = ta;
        }
    }

    if (!nr_is_none_arg(hidden_out)) {
        FILE *fh = fopen(hidden_out, "wb");
        if (!fh) { fprintf(stderr, "ERROR: Cannot write %s\n", hidden_out); return 2; }
        nr_write_exact(fh, bufs.x_cur, (size_t)batch_len * (size_t)model.hidden * sizeof(float), hidden_out);
        fclose(fh);
    }

    NrDistStats st = nr_summarize(tot_us, n_runs);
    NrDistStats sl = nr_summarize(lin_us, n_runs);
    NrDistStats sp = nr_summarize(prep_us, n_runs);
    NrDistStats sa = nr_summarize(attn_us, n_runs);
    double med_ms = st.median * 1e-3;

    printf("{\"cmd\": \"bench_prefill\", \"mode\": \"%s\", \"nthreads\": %u, \"batch_len\": %u, "
           "\"n_layers\": %u, \"hidden\": %u, \"rot_mode\": \"%s\", \"rot_wdown\": %s, "
           "\"n_chunks\": %u, \"n_warmup\": %d, \"n_runs\": %d, ",
           mode_str, nr_rt_get_num_threads(), batch_len,
           model.n_layers, model.hidden, nr_rot_mode_str(model.rot_mode), model.rot_wdown ? "true" : "false",
           bufs.max_chunks, n_warmup, n_runs);
    nr_print_hugepages_fields(&model.hp);
    printf(", \"prefill_median_ms\": %.4f, \"prefill_p10_ms\": %.4f, \"prefill_mean_ms\": %.4f, "
           "\"prefill_tok_s\": %.3f, \"linear_ms\": %.4f, \"prep_ms\": %.4f, \"attn_ms\": %.4f, "
           "\"body_stored_mb\": %.4f}\n",
           med_ms, st.p10 * 1e-3, st.mean * 1e-3,
           (med_ms > 1e-12) ? ((double)batch_len * 1000.0 / med_ms) : 0.0,
           sl.median * 1e-3, sp.median * 1e-3, sa.median * 1e-3,
           (double)model.body_stored_bytes * 1e-6);

    free(attn_us); free(prep_us); free(lin_us); free(tot_us);
    nr_prefill_bufs_free(&bufs);
    nr_aligned_free(tokens);
    nr_free_model(&model);
    nr_rt_shutdown();
    return 0;
}

int main(int argc, char **argv) {
    if (!nr_rt_check_avx2()) {
        fprintf(stderr, "ERROR: Host CPU lacks required AVX2 + FMA + F16C ISA extensions.\n");
        return 6;
    }
    nr_detect_physical_cores();
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  nr_llm_runner info [--no-hugepages]\n"
                "  nr_llm_runner eval_seq <data_dir> <mode> <lmhead_mode> <nthreads> <tokens_u32> <n_tokens> <logits_out> [hidden_out] [--pc-mode M] [--no-hugepages] [--max-seq N]\n"
                "  nr_llm_runner bench_decode <data_dir> <mode> <lmhead_mode> <nthreads> <prompt_u32> <n_prompt> <n_gen> <n_warmup> <n_runs> [--pc-mode M] [--stage-breakdown] [--no-hugepages] [--nthreads N]\n"
                "  nr_llm_runner bench_prefill <data_dir> <mode> <nthreads> <tokens_u32> <batch_len> <n_warmup> <n_runs> [hidden_out] [--pc-mode M] [--no-hugepages] [--nthreads N]\n"
                "  nr_llm_runner generate <data_dir> <mode> <lmhead_mode> <nthreads> <prompt_u32> <n_prompt> <n_gen> <out_tokens_u32> [--pc-mode M] [--no-hugepages]\n");
        return 1;
    }
    char *pos_argv[32];
    NrCliFlags fl;
    int pos_argc = nr_parse_cli_flags(argc, argv, pos_argv, 32, &fl);
    const char *cmd = pos_argv[1];

    if (strcmp(cmd, "info") == 0)          return nr_cmd_info(&fl);
    if (strcmp(cmd, "eval_seq") == 0)      return nr_cmd_eval_seq(pos_argc, pos_argv, &fl);
    if (strcmp(cmd, "bench_decode") == 0)  return nr_cmd_bench_decode(pos_argc, pos_argv, &fl);
    if (strcmp(cmd, "bench_prefill") == 0) return nr_cmd_bench_prefill(pos_argc, pos_argv, &fl);
    if (strcmp(cmd, "generate") == 0)      return nr_cmd_generate(pos_argc, pos_argv, &fl);

    fprintf(stderr, "ERROR: Unknown command '%s'\n", cmd);
    return 1;
}
#endif /* NR_BUILD_CLI */
