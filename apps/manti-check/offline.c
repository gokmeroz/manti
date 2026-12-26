/* PSPSDK libc routes generic file descriptors through socket helpers.
 * Fail those unused branches locally so this test imports no network module. */
#include <errno.h>
#include <stddef.h>
#include <sys/types.h>

/* The check uses only sceIo* on local files and never owns a socket. */
int __wrap___socket_close(int fd)
{
    (void)fd;
    errno = ENOSYS;
    return -1;
}

/* Do not inspect either buffer or forward a request to the network stack. */
ssize_t __wrap_recv(int fd, void *data, size_t n, int flags)
{
    (void)data; (void)n; (void)flags;
    return __wrap___socket_close(fd);
}

ssize_t __wrap_send(int fd, const void *data, size_t n, int flags)
{
    (void)data; (void)n; (void)flags;
    return __wrap___socket_close(fd);
}
