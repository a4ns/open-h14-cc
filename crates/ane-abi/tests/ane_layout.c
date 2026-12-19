/*
 * Parity verifier for crates/ane-abi/src/lib.rs against live ARM64 Linux 7.3
 * DRM ANE headers (/lib/modules/$(uname -r)/build/include/uapi/drm/ane_accel.h)
 * or the portable sanitized UAPI fixture (fixture/drm/ane_accel.h), plus
 * udmabuf and dma-buf UAPI headers.
 *
 * Build & run against live kernel headers (when present):
 *   gcc -Wall -Wextra -Werror \
 *       -idirafter /lib/modules/$(uname -r)/build/include/uapi \
 *       crates/ane-abi/tests/ane_layout.c -o ane_layout && ./ane_layout
 * Build & run portably against the sanitized UAPI fixture:
 *   gcc -Wall -Wextra -Werror \
 *       crates/ane-abi/tests/ane_layout.c -o ane_layout && ./ane_layout
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/utsname.h>
#include <unistd.h>

/* Allow direct compilation against un-sanitized kernel uapi headers. */
#ifndef __user
#define __user
#endif

#if defined(__has_include)
#  if __has_include(<drm/ane_accel.h>)
#    include <drm/ane_accel.h>
#  elif __has_include("fixture/drm/ane_accel.h")
#    include "fixture/drm/ane_accel.h"
#  else
#    error "Cannot locate drm/ane_accel.h or fixture/drm/ane_accel.h; pass -idirafter /lib/modules/$(uname -r)/build/include/uapi"
#  endif
#else
#  include <drm/ane_accel.h>
#endif

#include <linux/dma-buf.h>
#include <linux/udmabuf.h>

static unsigned int g_checks = 0;
static unsigned int g_diffs = 0;

static void check_eq_u64(const char *label, uint64_t actual, uint64_t expected) {
    g_checks++;
    if (actual != expected) {
        fprintf(stderr, "DIFF: %s: C header = 0x%llx (%llu), ane-abi = 0x%llx (%llu)\n",
                label,
                (unsigned long long)actual, (unsigned long long)actual,
                (unsigned long long)expected, (unsigned long long)expected);
        g_diffs++;
    }
}

#define CHECK(expr, expected) \
    check_eq_u64(#expr, (uint64_t)(expr), (uint64_t)(expected))

#define CHECK_STRUCT(T, sz, al) do { \
    _Static_assert(sizeof(T) == (sz), "sizeof mismatch for " #T); \
    _Static_assert(_Alignof(T) == (al), "alignof mismatch for " #T); \
    CHECK(sizeof(T), (sz)); \
    CHECK(_Alignof(T), (al)); \
} while (0)

#define CHECK_OFF(T, field, off) do { \
    _Static_assert(offsetof(T, field) == (off), "offsetof mismatch for " #T "." #field); \
    CHECK(offsetof(T, field), (off)); \
} while (0)

#define CHECK_CONST(sym, expected) do { \
    _Static_assert((uint64_t)(sym) == (uint64_t)(expected), "constant mismatch for " #sym); \
    CHECK(sym, expected); \
} while (0)

/* Parse `#define <macro> <integer>` from a live kernel header file. */
static int parse_define_u64(const char *path, const char *macro, uint64_t *out) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        return -1;
    }
    char line[512];
    size_t mlen = strlen(macro);
    int found = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        const char *p = line;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (strncmp(p, "#define", 7) != 0) {
            continue;
        }
        p += 7;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (strncmp(p, macro, mlen) != 0) {
            continue;
        }
        if (p[mlen] != ' ' && p[mlen] != '\t') {
            continue;
        }
        p += mlen;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        char *end = NULL;
        unsigned long long val = strtoull(p, &end, 0);
        if (end != p) {
            *out = (uint64_t)val;
            found = 1;
            break;
        }
    }
    fclose(fp);
    return found ? 0 : -2;
}

static void check_live_kernel_ane_header(void) {
    struct utsname uts;
    if (uname(&uts) != 0) {
        fprintf(stderr, "DIFF: uname() failed\n");
        g_diffs++;
        return;
    }

    char path[512];
    snprintf(path, sizeof(path),
             "/lib/modules/%s/build/include/uapi/drm/ane_accel.h", uts.release);

    const char *header_path = path;
    if (access(header_path, R_OK) != 0) {
        if (getenv("OPEN_H14_REQUIRE_LIVE_KERNEL_HEADER") != NULL) {
            fprintf(stderr, "DIFF: required live kernel header %s is not readable\n", path);
            g_diffs++;
            return;
        }
        if (access("crates/ane-abi/tests/fixture/drm/ane_accel.h", R_OK) == 0) {
            header_path = "crates/ane-abi/tests/fixture/drm/ane_accel.h";
        } else if (access("fixture/drm/ane_accel.h", R_OK) == 0) {
            header_path = "fixture/drm/ane_accel.h";
        } else {
            fprintf(stderr, "ane_layout: live kernel header %s absent; skipping header text scan\n",
                    path);
            return;
        }
        printf("ane_layout: live kernel header %s absent; checking fixture %s\n",
               path, header_path);
    }

    struct {
        const char *macro;
        uint64_t expected;
    } const live_defs[] = {
        { "DRM_ANE_ABI_V1", 1 },
        { "DRM_ANE_ABI_V2", 2 },
        { "DRM_ANE_ABI_V3", 3 },
        { "DRM_ANE_CHIP_H13", 13 },
        { "DRM_ANE_CHIP_H14", 14 },
        { "DRM_ANE_CHIP_H16", 16 },
        { "DRM_ANE_CHIP_H17", 17 },
        { "DRM_ANE_MAX_SECTIONS", 9 },
        { "DRM_ANE_MAX_BINDS", 64 },
        { "DRM_ANE_GET_CAPS", 0x00 },
        { "DRM_ANE_BO_INIT", 0x01 },
        { "DRM_ANE_BO_FREE", 0x02 },
        { "DRM_ANE_SUBMIT", 0x03 },
        { "DRM_ANE_PROG_LOAD", 0x04 },
        { "DRM_ANE_PROC_CREATE", 0x05 },
        { "DRM_ANE_EXEC", 0x06 },
        { "DRM_ANE_H16_LOAD", 0x07 },
        { "DRM_ANE_H16_EXEC", 0x08 },
    };

    for (size_t i = 0; i < sizeof(live_defs) / sizeof(live_defs[0]); i++) {
        uint64_t val = 0;
        int rc = parse_define_u64(header_path, live_defs[i].macro, &val);
        if (rc == 0) {
            check_eq_u64(live_defs[i].macro, val, live_defs[i].expected);
        } else {
            fprintf(stderr, "DIFF: could not read %s from %s (rc=%d)\n",
                    live_defs[i].macro, header_path, rc);
            g_diffs++;
        }
    }
}

int main(void) {
    /* 1. DRM & ANE ABI constants */
    CHECK_CONST(DRM_IOCTL_BASE, 'd');
    CHECK_CONST(DRM_COMMAND_BASE, 0x40);
    CHECK_CONST(DRM_COMMAND_END, 0xa0);

    CHECK_CONST(DRM_ANE_ABI_V1, 1);
    CHECK_CONST(DRM_ANE_ABI_V2, 2);
    CHECK_CONST(DRM_ANE_ABI_V3, 3);

    CHECK_CONST(DRM_ANE_CHIP_H13, 13);
    CHECK_CONST(DRM_ANE_CHIP_H14, 14);
    CHECK_CONST(DRM_ANE_CHIP_H16, 16);
    CHECK_CONST(DRM_ANE_CHIP_H17, 17);

    CHECK_CONST(DRM_ANE_TILE_COUNT, 0x20);
    CHECK_CONST(DRM_ANE_FIFO_NID, 0x40);
    CHECK_CONST(DRM_ANE_CMD_GRAN, 0x10);
    CHECK_CONST(DRM_ANE_MAX_SECTIONS, 9);
    CHECK_CONST(DRM_ANE_MAX_BINDS, 64);

    CHECK_CONST(DRM_ANE_GET_CAPS, 0x00);
    CHECK_CONST(DRM_ANE_BO_INIT, 0x01);
    CHECK_CONST(DRM_ANE_BO_FREE, 0x02);
    CHECK_CONST(DRM_ANE_SUBMIT, 0x03);
    CHECK_CONST(DRM_ANE_PROG_LOAD, 0x04);
    CHECK_CONST(DRM_ANE_PROC_CREATE, 0x05);
    CHECK_CONST(DRM_ANE_EXEC, 0x06);
    CHECK_CONST(DRM_ANE_H16_LOAD, 0x07);
    CHECK_CONST(DRM_ANE_H16_EXEC, 0x08);

    CHECK_CONST(DRM_ANE_H16_SECTION_GENERIC, 1);
    CHECK_CONST(DRM_ANE_H16_SECTION_OPERATION, 2);
    CHECK_CONST(DRM_ANE_H16_SECTION_PROCEDURE, 3);
    CHECK_CONST(DRM_ANE_H16_SECTION_TEXT_PROPERTIES, 4);
    CHECK_CONST(DRM_ANE_H16_SECTIONS, 4);
    CHECK_CONST(DRM_ANE_H16_SECTION_MIN, 0x28);
    CHECK_CONST(DRM_ANE_H16_SECTION_MAX, 0x10000);
    CHECK_CONST(DRM_ANE_H16_RESOURCE_GENERIC, 1002);
    CHECK_CONST(DRM_ANE_H16_RESOURCE_OPERATION, 1003);
    CHECK_CONST(DRM_ANE_H16_RESOURCE_PROCEDURE, 1004);
    CHECK_CONST(DRM_ANE_H16_RESOURCE_TEXT_PROPERTIES, 1005);
    CHECK_CONST(DRM_ANE_H16_RESOURCE_TEXT, 1006);
    CHECK_CONST(DRM_ANE_H16_RESOURCE_KERNEL, 1007);
    CHECK_CONST(DRM_ANE_H16_SURFACES, 4);
    CHECK_CONST(DRM_ANE_H16_EXEC_IN_PLACE, 1U);
    CHECK_CONST(DRM_ANE_H16_MMAP_OFFSET(0), 1ULL << 32);
    CHECK_CONST(DRM_ANE_H16_MMAP_OFFSET(3), 4ULL << 32);

    /* 2. udmabuf & dma-buf constants */
    CHECK_CONST(UDMABUF_FLAGS_CLOEXEC, 0x01);
    CHECK_CONST(DMA_BUF_BASE, 'b');
    CHECK_CONST(DMA_BUF_SYNC_READ, 1);
    CHECK_CONST(DMA_BUF_SYNC_WRITE, 2);
    CHECK_CONST(DMA_BUF_SYNC_RW, 3);
    CHECK_CONST(DMA_BUF_SYNC_START, 0);
    CHECK_CONST(DMA_BUF_SYNC_END, 4);
    CHECK_CONST(DMA_BUF_SYNC_VALID_FLAGS_MASK, 7);

    /* 3. Exact ARM64 ioctl numbers */
    CHECK_CONST(DRM_IOCTL_VERSION, 0xc0406400UL);
    CHECK_CONST(DRM_IOCTL_ANE_GET_CAPS, 0xc0206440UL);
    CHECK_CONST(DRM_IOCTL_ANE_BO_INIT, 0xc0186441UL);
    CHECK_CONST(DRM_IOCTL_ANE_BO_FREE, 0xc0086442UL);
    CHECK_CONST(DRM_IOCTL_ANE_SUBMIT, 0xc0986443UL);
    CHECK_CONST(DRM_IOCTL_ANE_PROG_LOAD, 0xc0206444UL);
    CHECK_CONST(DRM_IOCTL_ANE_PROC_CREATE, 0xc0086445UL);
    CHECK_CONST(DRM_IOCTL_ANE_EXEC, 0xc0206446UL);
    CHECK_CONST(DRM_IOCTL_ANE_H16_LOAD, 0xc0586447UL);
    CHECK_CONST(DRM_IOCTL_ANE_H16_EXEC, 0x40106448UL);
    CHECK_CONST(UDMABUF_CREATE, 0x40187542UL);
    CHECK_CONST(UDMABUF_CREATE_LIST, 0x40087543UL);
    CHECK_CONST(DMA_BUF_IOCTL_SYNC, 0x40086200UL);

    /* 4. Exact struct sizes, alignments & field offsets */
    CHECK_STRUCT(struct drm_version, 64, 8);
    CHECK_OFF(struct drm_version, version_major, 0);
    CHECK_OFF(struct drm_version, version_minor, 4);
    CHECK_OFF(struct drm_version, version_patchlevel, 8);
    CHECK_OFF(struct drm_version, name_len, 16);
    CHECK_OFF(struct drm_version, name, 24);
    CHECK_OFF(struct drm_version, date_len, 32);
    CHECK_OFF(struct drm_version, date, 40);
    CHECK_OFF(struct drm_version, desc_len, 48);
    CHECK_OFF(struct drm_version, desc, 56);

    CHECK_STRUCT(struct drm_ane_get_caps, 32, 4);
    CHECK_OFF(struct drm_ane_get_caps, flags, 0);
    CHECK_OFF(struct drm_ane_get_caps, size, 4);
    CHECK_OFF(struct drm_ane_get_caps, abi_version, 8);
    CHECK_OFF(struct drm_ane_get_caps, chip_family, 12);
    CHECK_OFF(struct drm_ane_get_caps, section_size, 16);
    CHECK_OFF(struct drm_ane_get_caps, bind_size, 20);
    CHECK_OFF(struct drm_ane_get_caps, exec_io_size, 24);
    CHECK_OFF(struct drm_ane_get_caps, pad, 28);

    CHECK_STRUCT(struct drm_ane_bo_init, 24, 8);
    CHECK_OFF(struct drm_ane_bo_init, handle, 0);
    CHECK_OFF(struct drm_ane_bo_init, pad, 4);
    CHECK_OFF(struct drm_ane_bo_init, size, 8);
    CHECK_OFF(struct drm_ane_bo_init, offset, 16);

    CHECK_STRUCT(struct drm_ane_bo_free, 8, 4);
    CHECK_OFF(struct drm_ane_bo_free, handle, 0);
    CHECK_OFF(struct drm_ane_bo_free, pad, 4);

    CHECK_STRUCT(struct drm_ane_submit, 152, 8);
    CHECK_OFF(struct drm_ane_submit, tsk_size, 0);
    CHECK_OFF(struct drm_ane_submit, td_count, 8);
    CHECK_OFF(struct drm_ane_submit, td_size, 12);
    CHECK_OFF(struct drm_ane_submit, handles, 16);
    CHECK_OFF(struct drm_ane_submit, btsp_handle, 144);
    CHECK_OFF(struct drm_ane_submit, pad, 148);

    CHECK_STRUCT(struct drm_ane_section, 24, 8);
    CHECK_OFF(struct drm_ane_section, id, 0);
    CHECK_OFF(struct drm_ane_section, bo_handle, 4);
    CHECK_OFF(struct drm_ane_section, size, 8);
    CHECK_OFF(struct drm_ane_section, offset, 16);

    CHECK_STRUCT(struct drm_ane_generic_bind, 24, 8);
    CHECK_OFF(struct drm_ane_generic_bind, buffer_id, 0);
    CHECK_OFF(struct drm_ane_generic_bind, bo_handle, 4);
    CHECK_OFF(struct drm_ane_generic_bind, type, 8);
    CHECK_OFF(struct drm_ane_generic_bind, pad, 12);
    CHECK_OFF(struct drm_ane_generic_bind, size, 16);

    CHECK_STRUCT(struct drm_ane_prog_load, 32, 8);
    CHECK_OFF(struct drm_ane_prog_load, sections_ptr, 0);
    CHECK_OFF(struct drm_ane_prog_load, generic_ptr, 8);
    CHECK_OFF(struct drm_ane_prog_load, section_count, 16);
    CHECK_OFF(struct drm_ane_prog_load, generic_count, 20);
    CHECK_OFF(struct drm_ane_prog_load, prog_id_out, 24);
    CHECK_OFF(struct drm_ane_prog_load, pad, 28);

    CHECK_STRUCT(struct drm_ane_proc_create, 8, 4);
    CHECK_OFF(struct drm_ane_proc_create, prog_id, 0);
    CHECK_OFF(struct drm_ane_proc_create, proc_id_out, 4);

    CHECK_STRUCT(struct drm_ane_exec_io, 32, 8);
    CHECK_OFF(struct drm_ane_exec_io, buffer_id, 0);
    CHECK_OFF(struct drm_ane_exec_io, bo_handle, 4);
    CHECK_OFF(struct drm_ane_exec_io, type, 8);
    CHECK_OFF(struct drm_ane_exec_io, flags, 12);
    CHECK_OFF(struct drm_ane_exec_io, reserved, 16);
    CHECK_OFF(struct drm_ane_exec_io, size, 24);

    CHECK_STRUCT(struct drm_ane_exec, 32, 8);
    CHECK_OFF(struct drm_ane_exec, prog_id, 0);
    CHECK_OFF(struct drm_ane_exec, proc_id, 4);
    CHECK_OFF(struct drm_ane_exec, priority, 8);
    CHECK_OFF(struct drm_ane_exec, timeout_ms, 12);
    CHECK_OFF(struct drm_ane_exec, count, 16);
    CHECK_OFF(struct drm_ane_exec, pad, 20);
    CHECK_OFF(struct drm_ane_exec, io_ptr, 24);

    CHECK_STRUCT(struct drm_ane_h16_section, 16, 8);
    CHECK_OFF(struct drm_ane_h16_section, kind, 0);
    CHECK_OFF(struct drm_ane_h16_section, size, 4);
    CHECK_OFF(struct drm_ane_h16_section, data_ptr, 8);

    CHECK_STRUCT(struct drm_ane_h16_load, 88, 8);
    CHECK_OFF(struct drm_ane_h16_load, hwx_ptr, 0);
    CHECK_OFF(struct drm_ane_h16_load, hwx_size, 8);
    CHECK_OFF(struct drm_ane_h16_load, sections_ptr, 16);
    CHECK_OFF(struct drm_ane_h16_load, section_count, 24);
    CHECK_OFF(struct drm_ane_h16_load, flags, 28);
    CHECK_OFF(struct drm_ane_h16_load, surface_count, 32);
    CHECK_OFF(struct drm_ane_h16_load, pad, 36);
    CHECK_OFF(struct drm_ane_h16_load, surface_size, 40);
    CHECK_OFF(struct drm_ane_h16_load, surface_direction, 72);

    CHECK_STRUCT(struct drm_ane_h16_buffer, 16, 8);
    CHECK_OFF(struct drm_ane_h16_buffer, ptr, 0);
    CHECK_OFF(struct drm_ane_h16_buffer, size, 8);

    CHECK_STRUCT(struct drm_ane_h16_exec, 16, 8);
    CHECK_OFF(struct drm_ane_h16_exec, buffers_ptr, 0);
    CHECK_OFF(struct drm_ane_h16_exec, count, 8);
    CHECK_OFF(struct drm_ane_h16_exec, flags, 12);

    CHECK_STRUCT(struct udmabuf_create, 24, 8);
    CHECK_OFF(struct udmabuf_create, memfd, 0);
    CHECK_OFF(struct udmabuf_create, flags, 4);
    CHECK_OFF(struct udmabuf_create, offset, 8);
    CHECK_OFF(struct udmabuf_create, size, 16);

    CHECK_STRUCT(struct udmabuf_create_item, 24, 8);
    CHECK_OFF(struct udmabuf_create_item, memfd, 0);
    CHECK_OFF(struct udmabuf_create_item, __pad, 4);
    CHECK_OFF(struct udmabuf_create_item, offset, 8);
    CHECK_OFF(struct udmabuf_create_item, size, 16);

    CHECK_STRUCT(struct udmabuf_create_list, 8, 8);
    CHECK_OFF(struct udmabuf_create_list, flags, 0);
    CHECK_OFF(struct udmabuf_create_list, count, 4);

    CHECK_STRUCT(struct dma_buf_sync, 8, 8);
    CHECK_OFF(struct dma_buf_sync, flags, 0);

    /* 5. Cross-check live /lib/modules/$(uname -r)/build/include/uapi/drm/ane_accel.h */
    check_live_kernel_ane_header();

    printf("ane_layout: %u checks passed, %u diffs\n", g_checks - g_diffs, g_diffs);
    return g_diffs == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
