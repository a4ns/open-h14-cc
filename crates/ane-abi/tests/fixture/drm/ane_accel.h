/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/*
 * Sanitized DRM ANE UAPI fixture mirroring Linux 7.3 ARM64 `uapi/drm/ane_accel.h`
 * for portable offline C/Rust ABI layout parity verification in CI and non-M2 hosts.
 */

#ifndef OPEN_H14_FIXTURE_DRM_ANE_ACCEL_H
#define OPEN_H14_FIXTURE_DRM_ANE_ACCEL_H

#include <stddef.h>
#include <linux/ioctl.h>
#include <linux/types.h>

#if defined(__has_include) && __has_include(<drm/drm.h>)
#  include <drm/drm.h>
#else
#  ifndef DRM_IOCTL_BASE
#    define DRM_IOCTL_BASE 'd'
#  endif
#  ifndef DRM_IO
#    define DRM_IO(nr) _IO(DRM_IOCTL_BASE, nr)
#    define DRM_IOR(nr, type) _IOR(DRM_IOCTL_BASE, nr, type)
#    define DRM_IOW(nr, type) _IOW(DRM_IOCTL_BASE, nr, type)
#    define DRM_IOWR(nr, type) _IOWR(DRM_IOCTL_BASE, nr, type)
#  endif
#  ifndef DRM_COMMAND_BASE
#    define DRM_COMMAND_BASE 0x40
#    define DRM_COMMAND_END 0xa0
#  endif
struct drm_version {
	int version_major;
	int version_minor;
	int version_patchlevel;
	size_t name_len;
	char *name;
	size_t date_len;
	char *date;
	size_t desc_len;
	char *desc;
};
#  ifndef DRM_IOCTL_VERSION
#    define DRM_IOCTL_VERSION DRM_IOWR(0x00, struct drm_version)
#  endif
#endif

#define DRM_ANE_ABI_V1 1
#define DRM_ANE_ABI_V2 2
#define DRM_ANE_ABI_V3 3

#define DRM_ANE_CHIP_H13 13
#define DRM_ANE_CHIP_H14 14
#define DRM_ANE_CHIP_H16 16
#define DRM_ANE_CHIP_H17 17

#define DRM_ANE_TILE_COUNT 0x20
#define DRM_ANE_FIFO_NID 0x40
#define DRM_ANE_CMD_GRAN 0x10
#define DRM_ANE_MAX_SECTIONS 9
#define DRM_ANE_MAX_BINDS 64

#define DRM_ANE_GET_CAPS 0x00
#define DRM_ANE_BO_INIT 0x01
#define DRM_ANE_BO_FREE 0x02
#define DRM_ANE_SUBMIT 0x03
#define DRM_ANE_PROG_LOAD 0x04
#define DRM_ANE_PROC_CREATE 0x05
#define DRM_ANE_EXEC 0x06
#define DRM_ANE_H16_LOAD 0x07
#define DRM_ANE_H16_EXEC 0x08

#define DRM_ANE_H16_SECTION_GENERIC 1
#define DRM_ANE_H16_SECTION_OPERATION 2
#define DRM_ANE_H16_SECTION_PROCEDURE 3
#define DRM_ANE_H16_SECTION_TEXT_PROPERTIES 4
#define DRM_ANE_H16_SECTIONS 4
#define DRM_ANE_H16_SECTION_MIN 0x28
#define DRM_ANE_H16_SECTION_MAX 0x10000

#define DRM_ANE_H16_RESOURCE_GENERIC 1002
#define DRM_ANE_H16_RESOURCE_OPERATION 1003
#define DRM_ANE_H16_RESOURCE_PROCEDURE 1004
#define DRM_ANE_H16_RESOURCE_TEXT_PROPERTIES 1005
#define DRM_ANE_H16_RESOURCE_TEXT 1006
#define DRM_ANE_H16_RESOURCE_KERNEL 1007

#define DRM_ANE_H16_SURFACES 4
#define DRM_ANE_H16_EXEC_IN_PLACE 1U
#define DRM_ANE_H16_MMAP_OFFSET(slot) (((__u64)((slot) + 1)) << 32)

struct drm_ane_get_caps {
	__u32 flags;
	__u32 size;
	__u32 abi_version;
	__u32 chip_family;
	__u32 section_size;
	__u32 bind_size;
	__u32 exec_io_size;
	__u32 pad;
};

struct drm_ane_bo_init {
	__u32 handle;
	__u32 pad;
	__u64 size;
	__u64 offset;
};

struct drm_ane_bo_free {
	__u32 handle;
	__u32 pad;
};

struct drm_ane_submit {
	__u64 tsk_size;
	__u32 td_count;
	__u32 td_size;
	__u32 handles[DRM_ANE_TILE_COUNT];
	__u32 btsp_handle;
	__u32 pad;
};

struct drm_ane_section {
	__u32 id;
	__u32 bo_handle;
	__u64 size;
	__u64 offset;
};

struct drm_ane_generic_bind {
	__u32 buffer_id;
	__u32 bo_handle;
	__u32 type;
	__u32 pad;
	__u64 size;
};

struct drm_ane_prog_load {
	__u64 sections_ptr;
	__u64 generic_ptr;
	__u32 section_count;
	__u32 generic_count;
	__u32 prog_id_out;
	__u32 pad;
};

struct drm_ane_proc_create {
	__u32 prog_id;
	__u32 proc_id_out;
};

struct drm_ane_exec_io {
	__u32 buffer_id;
	__u32 bo_handle;
	__u32 type;
	__u32 flags;
	__u64 reserved;
	__u64 size;
};

struct drm_ane_exec {
	__u32 prog_id;
	__u32 proc_id;
	__u32 priority;
	__u32 timeout_ms;
	__u32 count;
	__u32 pad;
	__u64 io_ptr;
};

struct drm_ane_h16_section {
	__u32 kind;
	__u32 size;
	__u64 data_ptr;
};

struct drm_ane_h16_load {
	__u64 hwx_ptr;
	__u64 hwx_size;
	__u64 sections_ptr;
	__u32 section_count;
	__u32 flags;
	__u32 surface_count;
	__u32 pad;
	__u64 surface_size[DRM_ANE_H16_SURFACES];
	__u32 surface_direction[DRM_ANE_H16_SURFACES];
};

struct drm_ane_h16_buffer {
	__u64 ptr;
	__u64 size;
};

struct drm_ane_h16_exec {
	__u64 buffers_ptr;
	__u32 count;
	__u32 flags;
};

#define DRM_IOCTL_ANE_GET_CAPS \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_GET_CAPS, struct drm_ane_get_caps)
#define DRM_IOCTL_ANE_BO_INIT \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_BO_INIT, struct drm_ane_bo_init)
#define DRM_IOCTL_ANE_BO_FREE \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_BO_FREE, struct drm_ane_bo_free)
#define DRM_IOCTL_ANE_SUBMIT \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_SUBMIT, struct drm_ane_submit)
#define DRM_IOCTL_ANE_PROG_LOAD \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_PROG_LOAD, struct drm_ane_prog_load)
#define DRM_IOCTL_ANE_PROC_CREATE \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_PROC_CREATE, struct drm_ane_proc_create)
#define DRM_IOCTL_ANE_EXEC \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_EXEC, struct drm_ane_exec)
#define DRM_IOCTL_ANE_H16_LOAD \
	DRM_IOWR(DRM_COMMAND_BASE + DRM_ANE_H16_LOAD, struct drm_ane_h16_load)
#define DRM_IOCTL_ANE_H16_EXEC \
	DRM_IOW(DRM_COMMAND_BASE + DRM_ANE_H16_EXEC, struct drm_ane_h16_exec)

#endif /* OPEN_H14_FIXTURE_DRM_ANE_ACCEL_H */
