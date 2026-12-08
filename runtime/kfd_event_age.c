// Loaded (LD_PRELOAD) into ComfyUI on a ROCm build. ROCr's event thread
// waits on AMDKFD_IOC_WAIT_EVENTS with a stale last_event_age: the kernel
// answers at once, every time, and the thread keeps a core at 100% (mostly
// kernel time) with nothing loaded. Each thread remembers the last age
// the kernel gave it for each signal event and sends that instead. A thread
// re-checks its signals after every wake, so it skips no change it has not
// seen; the kernel still wakes it on the next signal.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>

// From <linux/kfd_ioctl.h>, which the build machine may lack.
struct kfd_event_data {
    union {
        uint64_t last_event_age;   // signal events, to and from KFD
        uint8_t exception_data[32];
    };
    uint64_t kfd_event_data_ext;
    uint32_t event_id;
    uint32_t pad;
};
struct kfd_ioctl_wait_events_args {
    uint64_t events_ptr;
    uint32_t num_events;
    uint32_t wait_for_all;
    uint32_t timeout;
    uint32_t wait_result;
};
_Static_assert(sizeof(struct kfd_event_data) == 48, "kfd_event_data layout");
// _IOWR('K', 0x0C, struct kfd_ioctl_wait_events_args)
#define AMDKFD_IOC_WAIT_EVENTS 0xC0184B0CUL
// Signal events have ids below KFD_SIGNAL_EVENT_LIMIT; the others carry
// exception data, not an age.
#define SIGNAL_EVENTS 4096

static int (*real_ioctl)(int, unsigned long, void *);
static __thread uint64_t *seen;

int ioctl(int fd, unsigned long request, ...) {
    va_list ap;
    va_start(ap, request);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl)
        real_ioctl = (int (*)(int, unsigned long, void *))dlsym(RTLD_NEXT, "ioctl");
    if ((uint32_t)request != (uint32_t)AMDKFD_IOC_WAIT_EVENTS || !arg)
        return real_ioctl(fd, request, arg);
    struct kfd_ioctl_wait_events_args *args = arg;
    struct kfd_event_data *events = (struct kfd_event_data *)(uintptr_t)args->events_ptr;
    if (!seen)
        seen = calloc(SIGNAL_EVENTS, sizeof *seen);
    if (seen && events)
        for (uint32_t i = 0; i < args->num_events; i++) {
            uint32_t id = events[i].event_id;
            if (id < SIGNAL_EVENTS && events[i].last_event_age && seen[id] > events[i].last_event_age)
                events[i].last_event_age = seen[id];
        }
    int rc = real_ioctl(fd, request, arg);
    if (seen && events)
        for (uint32_t i = 0; i < args->num_events; i++) {
            uint32_t id = events[i].event_id;
            // The age the kernel returned, lower too: a destroyed event's id
            // comes back with a new event, and an age the kernel never had
            // would wake the thread at once.
            if (id < SIGNAL_EVENTS && events[i].last_event_age)
                seen[id] = events[i].last_event_age;
        }
    return rc;
}
